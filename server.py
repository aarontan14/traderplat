"""Local web page for the scenario DCF.  Run: python server.py, then open http://localhost:8000

To put it on the internet, see "Putting it online" in README.md."""
import gzip
import importlib
import importlib.util
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
import traceback
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import anthropic
import requests
from google.genai import errors as gemini_errors

from price import fetch_daily, fetch_price, fetch_quote, fetch_weekly_closes
from filing import ask, brief, brief_version, find_10k, latest_10k
from main import analyse, fetch_company, market_inputs, market_wide
from earnings import fetch_calendar, from_calendar, next_report, report_dates, report_url, with_results
from edgar import fetch_submissions
from stock import analyse_stock, series
from screener import PREFERRED, fetch_screen
import overviews
import storage
import watchlist
from access import COOKIE, COOKIE_DAYS, GUEST, LOOPBACK, OWNER, Access, DailyLimit, PerMinute, problem
from recent import Recent
from saved_screen import SavedScreen
from insiders import insider_trades
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).parent
# Gemini's SDK lets timeouts through as its HTTP library's own errors, and uses httpx or its fork httpx2,
# whichever is installed.
AI_CONNECTION_ERRORS = tuple(importlib.import_module(m).HTTPError for m in ("httpx", "httpx2") if importlib.util.find_spec(m))
HOUR, DAY = 3600, 86400
# Sizes keep a small server (512 MB) from filling its memory: one company's facts can take 20 MB.
_cache = Recent(8, 6 * HOUR, stale=DAY)  # ticker -> (name, facts)
_heavy = threading.Semaphore(3)  # large downloads being read at once: a watchlist asks for 50 companies together
_calendar: list = []  # [fetched at, {symbol: entry}, note]: one Finnhub pass for every company, kept 6 hours
_calendar_lock = threading.Lock()  # the page loads companies in parallel; only one request may fetch the calendar
_submissions = Recent(60, HOUR, stale=DAY)  # ticker -> filings
_quotes = Recent(2000, 60, stale=DAY)  # ticker -> (price, as-of), so an old price shown in an outage says how old it is
_screen_quotes = Recent(2000, 900)  # the same with the past year's splits, for the screener
_closes = Recent(200, HOUR, stale=DAY)  # ticker -> weekly closes
_candles = Recent(30, 900, stale=DAY)  # ticker -> daily candles
_screen = SavedScreen()
_markets: dict[str, tuple[float, dict | None]] = Recent(500, DAY)  # ticker -> (fetched at, CAPM inputs or None if unavailable)


_wide: list = []  # [fetched at, the CAPM inputs every stock shares, or None if unavailable]
_wide_lock = threading.Lock()  # a watchlist values its stocks in parallel; only one request may fetch these


def _ticker(query: str) -> str:
    """The ticker in a query, as the SEC and Yahoo write it: "brk.b" becomes BRK-B. Empty if it can't be one: it goes into
    addresses and file names."""
    ticker = parse_qs(query).get("ticker", [""])[0].strip().upper().replace(".", "-")
    return ticker if watchlist.TICKER.fullmatch(ticker) else ""


def _facts(ticker: str, fetch) -> tuple[str, dict]:
    """The company's name and SEC facts."""
    def make():
        with _heavy:
            return fetch(ticker)
    return _cache.fetch(ticker, make)


MARKET_ERRORS = (requests.RequestException, SystemExit, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError)


def _market_wide() -> dict | None:
    """Kept an hour; a failure only a minute, so in an outage a page's stocks don't each wait for their own timeout."""
    with _wide_lock:
        if not _wide or time.monotonic() - _wide[0] > (3600 if _wide[1] else 60):
            try:
                data = market_wide()
            except MARKET_ERRORS:
                data = None
            _wide[:] = [time.monotonic(), data]
        return _wide[1]


def _market(ticker: str) -> dict | None:
    """CAPM inputs for an hour, so slider moves don't refetch. None if the data can't be had: the
    analysis then falls back to a 9% discount rate and says so, rather than failing the whole page. A failure is
    kept only a minute, so a brief outage doesn't leave a stock on 9% for an hour."""
    at, data = _markets.get(ticker, (-1e9, None))
    if time.monotonic() - at > (3600 if data else 60):
        try:
            wide = _market_wide()
            data = market_inputs(ticker, wide) if wide else None
        except MARKET_ERRORS:
            data = None
        _markets[ticker] = (time.monotonic(), data)
    return data


def handle_query(query: str, fetch=fetch_company, quote=fetch_price) -> tuple[int, dict]:
    """Price is optional: without one, the latest market price is fetched."""
    q = {k: v[0] for k, v in parse_qs(query).items() if v[0].strip()}
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": NO_TICKER}
    try:
        nums = {k: float(q[k]) for k in ("price", "growth", "discount", "terminal", "shares") if k in q}
    except ValueError:
        return 400, {"error": "Numbers only, please."}
    if not all(map(math.isfinite, nums.values())) or nums.get("price", 1) <= 0 or nums.get("shares", 1) <= 0:
        return 400, {"error": "Use ordinary numbers; price and share count must be above zero."}
    num = lambda k, default=None: nums.get(k, default)
    try:
        if "price" in nums:
            price, price_note = nums["price"], "entered by you"
        else:
            price, when = _quotes.fetch(ticker, lambda: quote(ticker))
            price_note = f"live, {when}"
        name, facts = _facts(ticker, fetch)
        market = _market(ticker) if "discount" not in nums else None
        result = analyse(name, facts, price, num("growth"), num("discount"), num("terminal", 0.025),
                         num("shares"), market)
        if not all(math.isfinite(s["value"]) for s in result["scenarios"] if s["value"] is not None):
            raise OverflowError
        return 200, result | {"price_note": price_note}
    except requests.RequestException:  # first, because an answer that isn't JSON raises one that's a ValueError too
        return 502, {"error": "Couldn't reach SEC EDGAR or the price feed. Try again in a minute, or type a price."}
    except (OverflowError, ZeroDivisionError):
        return 400, {"error": "Those numbers are too extreme to work with. Try ones closer to normal."}
    except (SystemExit, ValueError) as e:  # edgar/analyse stop with a readable message
        return 400, {"error": str(e)}


NO_TICKER = "Enter a ticker, such as AAPL."
_filings = Recent(8, 12 * HOUR, stale=2 * DAY)  # ticker -> latest 10-K text


MAX_EXCHANGES = 6  # earlier questions sent along with a new one; the page keeps the conversation, the server nothing


def handle_ask(body: bytes, content_type: str, fetch=latest_10k, answer=ask) -> tuple[int, dict]:
    """A question about the ticker's latest 10-K, answered with quotes from it. The posted JSON is {"ticker", "q",
    "history"}, where history is the earlier exchanges on the same filing, oldest first, as {"q", "a"}."""
    status, data = _posted_json(body, content_type)
    if status != 200:
        return status, data
    data = data if isinstance(data, dict) else {}
    text = lambda d, key, most: d[key].strip()[:most] if isinstance(d, dict) and isinstance(d.get(key), str) else ""
    ticker, question = text(data, "ticker", 20).upper().replace(".", "-"), text(data, "q", 2000)
    if not watchlist.TICKER.fullmatch(ticker) or not question:
        return 400, {"error": "Enter a ticker and a question."}
    earlier = data.get("history") if isinstance(data.get("history"), list) else []
    history = [{"q": text(h, "q", 2000), "a": text(h, "a", 6000)} for h in earlier]
    history = [h for h in history if h["q"] and h["a"]][-MAX_EXCHANGES:]  # the APIs refuse an empty turn
    return _with_filing(ticker, fetch, lambda f: answer(f, question, history=history))


def _posted_json(body: bytes, content_type: str) -> tuple[int, object]:
    """(200, the data) or (status, {"error"}). Only application/json is taken: any web page can send a plain-text POST
    to localhost without asking, but for JSON the browser must ask first, and this server never agrees, so other
    sites can't overwrite the watchlists or spend the AI key."""
    if content_type.split(";")[0].strip().lower() != "application/json":
        return 415, {"error": "Send this as application/json."}
    try:
        return 200, json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return 400, {"error": "That isn't valid JSON."}


def _gemini_wait(e) -> int | None:
    """Seconds until Gemini's per-minute limit lets another request in, or None if it's the daily one, or it doesn't
    say. The free tier takes 250,000 tokens a minute, and one filing can be over 100,000."""
    try:
        details = e.details["error"]["details"]
        if any("PerDay" in v["quotaId"] for d in details for v in d.get("violations", [])):
            return None
        wait = next(float(d["retryDelay"].rstrip("s")) for d in details if "retryDelay" in d)
        return math.ceil(wait) + 1 if 0 <= wait <= 90 else None
    except (KeyError, TypeError, ValueError, AttributeError, StopIteration):
        return None


def _with_filing(ticker: str, fetch, work) -> tuple[int, dict]:
    """Run `work` on the ticker's latest 10-K (downloaded once), turning failures into readable errors."""
    try:
        def download():
            with _heavy:
                return fetch(ticker)
        f = _filings.fetch(ticker, download)
        return 200, {"name": f["name"], "filed": f["filed"], "url": f["url"], **work(f)}
    except SystemExit as e:
        return 400, {"error": str(e)}
    except requests.RequestException:
        return 502, {"error": "Couldn't reach SEC EDGAR. Try again in a minute."}
    except (*AI_CONNECTION_ERRORS, json.JSONDecodeError):  # a long Gemini answer can be cut off mid-JSON
        return 502, {"error": "The AI service timed out or sent an unusable answer. Try again in a minute."}
    except (anthropic.AuthenticationError, TypeError) as e:
        if isinstance(e, TypeError) and "authentication" not in str(e):  # the SDK's no-credentials error is a TypeError
            raise
        return 503, {"error": "No AI API key: set GEMINI_API_KEY (free tier) or ANTHROPIC_API_KEY, then restart the app and the server."}
    except anthropic.APIError as e:
        return 502, {"error": f"Claude API error: {e.message}"}
    except gemini_errors.APIError as e:
        if e.code == 429 and (wait := _gemini_wait(e)):
            return 429, {"error": f"Gemini's free tier is full for this minute. Try again in {wait} seconds.", "retry_after": wait}
        if e.code == 429:
            return 429, {"error": "Gemini's free-tier limit is used up for now. Wait a minute (or until tomorrow for the daily cap)."}
        if e.code in (400, 401, 403) and "key" in str(e.message).lower():
            return 503, {"error": "Gemini rejected the API key: check GEMINI_API_KEY, then restart the app and the server."}
        return 502, {"error": f"Gemini API error: {e.message}"}


_briefs = Recent(200, float("inf"))  # ticker -> {"version", "body"}, as in overviews.py
_writing = [threading.Lock() for _ in range(64)]  # one per ticker: two visitors at once shouldn't pay for the same overview twice


def handle_brief(query: str, fetch=latest_10k, write=brief, subs=fetch_submissions, version=brief_version,
                 folder=overviews.FOLDER) -> tuple[int, dict]:
    """Overview, bull case and bear case from the ticker's latest 10-K, with quotes. A brief costs up to ~$0.30, so
    it's saved and written again only for a newer 10-K, or a different model or prompt. If that fails, the saved
    one is shown with a note saying why."""
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": NO_TICKER}
    with _writing[hash(ticker) % len(_writing)]:
        return _brief(ticker, fetch, write, subs, version, folder)


def _brief(ticker: str, fetch, write, subs, version, folder) -> tuple[int, dict]:
    saved, current = _briefs.get(ticker) or overviews.load(ticker, folder), version()
    try:
        url = find_10k(*_recent_filings(ticker, subs))["url"]
    except SystemExit as e:
        status, body = 400, {"error": str(e)}
    except requests.RequestException:
        status, body = 502, {"error": "Couldn't reach SEC EDGAR. Try again in a minute."}
    else:
        if saved and saved["version"] == current and saved["body"]["url"] == url:
            _briefs[ticker] = saved
            return 200, saved["body"]
        if (_filings.get(ticker) or {}).get("url") != url:
            _filings.pop(ticker, None)  # a newer 10-K came out since this one was downloaded
        status, body = _with_filing(ticker, fetch, write)
    if status == 200:
        _briefs[ticker] = {"version": current, "body": body}
        overviews.save(ticker, _briefs[ticker], folder)
    elif saved:
        return 200, {**saved["body"], "note": f"This is a saved overview. An up-to-date one couldn't be written: {body['error']}"}
    return status, body


def handle_stock(query: str, fetch=fetch_company, quote=fetch_price, closes=fetch_weekly_closes) -> tuple[int, dict]:
    """Stock analysis page: ratios, quarterly/TTM/annual series and two years of weekly prices."""
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": NO_TICKER}
    try:
        name, facts = _facts(ticker, fetch)
        price, when = _quotes.fetch(ticker, lambda: quote(ticker))
        try:
            weekly = _closes.fetch(ticker, lambda: closes(ticker))
        except (requests.RequestException, KeyError, TypeError, IndexError):
            weekly = {}  # only the small price charts need these
        return 200, {**analyse_stock(name, facts, price, weekly, bool(PREFERRED.search(ticker))), "price_note": f"live, {when}"}
    except requests.RequestException:
        return 502, {"error": "Couldn't reach SEC EDGAR or the price feed. Try again in a minute."}
    except (SystemExit, ValueError) as e:
        return 400, {"error": str(e)}


def upcoming() -> tuple[dict, str]:
    """Finnhub's calendar for the next 100 days and a note on where dates came from. Without a key, or if
    Finnhub fails, it's empty and the page falls back to estimates from SEC filings."""
    key = os.environ.get("FINNHUB_API_KEY")
    if not key:
        return {}, "no key"
    with _calendar_lock:  # others wait here, then use what the first request fetched
        # Keep a good calendar 6 hours; remember a failure for a minute, so a busy page doesn't retry on every
        # request and dig deeper into the rate limit.
        if not _calendar or time.time() - _calendar[0] > (6 * 3600 if _calendar[2] == "Finnhub" else 60):
            today = date.today()
            try:
                _calendar[:] = [time.time(), fetch_calendar(today.isoformat(), (today + timedelta(days=100)).isoformat(), key), "Finnhub"]
            except requests.RequestException as e:
                status = getattr(e.response, "status_code", None)
                reason = {401: "key rejected", 403: "key rejected", 429: "rate limit reached"}.get(status, "unreachable")
                _calendar[:] = [time.time(), {}, f"Finnhub {reason}"]
        return _calendar[1], _calendar[2]


def _recent_filings(ticker: str, subs) -> tuple[str, int, dict]:
    """Name, CIK and recent-filings table, kept an hour."""
    return _submissions.fetch(ticker, lambda: subs(ticker))


def handle_earnings(query: str, subs=fetch_submissions, fetch=fetch_company, calendar=upcoming) -> tuple[int, dict]:
    """Earnings page: past results releases with what was reported, and the expected next one."""
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": NO_TICKER}
    try:
        name, cik, recent = _recent_filings(ticker, subs)
        reports = with_results(report_dates(recent), series(_facts(ticker, fetch)[1]))
        reports = [r | {"url": report_url(cik, recent, r["quarter_end"])} if "eps_year_earlier" in r else r for r in reports]
        entries, note = calendar()
        return 200, {"name": name, "ticker": ticker, "reports": reports[:8], "calendar_note": note,
                     "next": from_calendar(entries.get(ticker) or entries.get(ticker.replace("-", ".")), reports, next_report(reports))}
    except requests.RequestException:
        return 502, {"error": "Couldn't reach SEC EDGAR. Try again in a minute."}
    except (SystemExit, ValueError) as e:
        return 400, {"error": str(e)}


def handle_insiders(query: str, subs=fetch_submissions) -> tuple[int, dict]:
    """Insiders' purchases and sales over the last 180 days."""
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": NO_TICKER}
    try:
        name, cik, recent = _recent_filings(ticker, subs)
        return 200, {"name": name, "ticker": ticker, **insider_trades(cik, recent, date.today())}
    except SystemExit as e:
        return 400, {"error": str(e)}
    except requests.RequestException:
        return 502, {"error": "Couldn't reach SEC EDGAR. Try again in a minute."}


def handle_screen(fetch=fetch_screen, saved=_screen) -> tuple[int, dict]:
    try:
        return 200, saved.get(fetch)
    except requests.RequestException:
        return 502, {"error": "Couldn't reach SEC EDGAR. Try again in a minute."}


def handle_prices(query: str, quote=fetch_quote) -> tuple[int, dict]:
    """Prices for the screen's top results, and any split since each share count. Capped at 50: Yahoo is unofficial, so the app asks for little."""
    tickers = [t.strip().upper().replace(".", "-") for t in parse_qs(query).get("tickers", [""])[0].split(",") if t.strip()]
    if len(tickers) > 50:
        return 400, {"error": "At most 50 tickers."}

    def one(t):
        if not watchlist.TICKER.fullmatch(t):
            return None
        try:
            price, _, splits = _screen_quotes.fetch(t, lambda: quote(t))
        except (SystemExit, requests.RequestException, KeyError, TypeError, ValueError):
            return None
        return {"price": price, "splits": splits}
    with ThreadPoolExecutor(8) as pool:
        return 200, dict(zip(tickers, pool.map(one, tickers)))


def handle_candles(query: str, daily=fetch_daily) -> tuple[int, dict]:
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": NO_TICKER}
    try:
        candles = _candles.fetch(ticker, lambda: daily(ticker))
    except SystemExit as e:
        return 400, {"error": str(e)}
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return 502, {"error": "Couldn't reach the price feed."}
    return 200, {"ticker": ticker, "candles": candles}


def handle_watchlists(path=watchlist.PATH) -> tuple[int, dict]:
    try:
        return 200, watchlist.load(path)
    except ValueError as e:
        return 500, {"error": str(e)}


def handle_save_watchlists(body: bytes, content_type: str, path=watchlist.PATH) -> tuple[int, dict]:
    """Replace all watchlists with the posted JSON."""
    status, data = _posted_json(body, content_type)
    if status != 200:
        return status, data
    try:
        return 200, watchlist.save(data, path)
    except ValueError as e:
        return 400, {"error": str(e)}


PAGES = {"/": "index.html", "/insights": "insights.html", "/screener": "screener.html", "/earnings": "earnings.html",
         "/stock": "stock.html", "/compare": "compare.html"}
READS = {"/api/dcf": lambda q, role: handle_query(q),
         "/api/brief": lambda q, role: handle_brief(q, write=lambda f: counted(brief, role)(f)),
         "/api/stock": lambda q, role: handle_stock(q),
         "/api/earnings": lambda q, role: handle_earnings(q),
         "/api/insiders": lambda q, role: handle_insiders(q),
         "/api/candles": lambda q, role: handle_candles(q),
         "/api/screen": lambda q, role: handle_screen(),
         "/api/watchlists": lambda q, role: handle_watchlists() if role == OWNER else (200, {}),
         "/api/prices": lambda q, role: handle_prices(q)}
SENT_HEADERS = {
    "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "X-Robots-Tag": "noindex",
    # The pages use inline scripts. Even so, a script that got in couldn't load anything from, or send anything to, another site.
    "Content-Security-Policy": "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                               "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"}


def _whole_number(name: str, default: int) -> int:
    text = os.environ.get(name, "").strip()
    if text and not text.isdecimal():
        raise SystemExit(f"{name} must be a whole number, not {text!r}.")
    return int(text or default)


ACCESS = Access(os.environ.get("ACCESS_KEY", ""))
AI_LIMIT = DailyLimit(_whole_number("AI_DAILY_LIMIT", 200), _whole_number("GUEST_AI_DAILY_LIMIT", 50))
GUEST_REQUESTS = PerMinute(600)  # a watchlist or theme of 50 companies is about 100


def counted(work, role: str):
    """An AI call that counts towards the day's limit. On your own computer there's no limit but the AI service's."""
    def call(*args, **kwargs):
        if ACCESS.locked:
            AI_LIMIT.spend(role)
        return work(*args, **kwargs)
    return call


def handle_open(body: bytes, content_type: str) -> tuple[int, dict]:
    """The owner's key or a guest link's code -> {"role"}; the handler adds the cookie."""
    status, data = _posted_json(body, content_type)
    if status != 200:
        return status, data
    role = ACCESS.enter(data.get("code") if isinstance(data, dict) else None)
    return (200, {"role": role}) if role else (401, {"error": "That key or link isn't right."})


def handle_share(body: bytes, content_type: str) -> tuple[int, dict]:
    """The guest link's code, after making a new one if asked."""
    status, data = _posted_json(body, content_type)
    if status != 200:
        return status, data
    if not ACCESS.locked:
        return 400, {"error": "Only this computer can reach the app, so there's no link to share."}
    try:
        replace = isinstance(data, dict) and data.get("replace") is True
        return 200, {"code": ACCESS.replace_link() if replace else ACCESS.guest_code()}
    except OSError:
        return 500, {"error": "The new link couldn't be saved, so the old one still works."}


def to_json(body) -> bytes:
    """Python writes NaN and infinity, which aren't JSON: a browser would refuse the whole answer over one bad figure."""
    try:
        return json.dumps(body, allow_nan=False).encode()
    except ValueError:
        def plain(x):
            if isinstance(x, dict):
                return {k: plain(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [plain(v) for v in x]
            return None if isinstance(x, float) and not math.isfinite(x) else x
        return json.dumps(plain(body), allow_nan=False).encode()


class Handler(BaseHTTPRequestHandler):
    timeout = 60  # seconds a connection may stall while sending or receiving, so idle ones can't pile up

    def do_GET(self):
        self._safely(self._get)

    do_HEAD = do_GET

    def do_POST(self):
        self._safely(self._post)

    def _safely(self, work):
        """A fault nobody foresaw still gets an answer the page can show; without one it only sees a dropped connection."""
        try:
            work()
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # the browser left
        except (Exception, SystemExit):
            traceback.print_exc()
            self._json(500, {"error": "Something went wrong on the server. Try again, or try another company."})

    def _get(self):
        url = urlparse(self.path)
        if url.path == "/healthz":  # for the host's checks, which have no cookie
            return self._send(200, "text/plain", b"ok")
        if url.path == "/robots.txt":
            return self._send(200, "text/plain", b"User-agent: *\nDisallow: /\n")
        role = ACCESS.role(self.headers.get("Cookie"))
        if url.path == "/open":
            return self._page("open.html", role)
        if role is None:
            if url.path in PAGES:
                return self._page("open.html", role, 401)
            return self._json(401, {"error": "Open your link to the app again to go on."})
        if url.path in READS:
            if role == GUEST and not GUEST_REQUESTS.allow():
                return self._json(429, {"error": "The app is busy. Try again in a minute."})
            self._json(*READS[url.path](url.query, role))
        elif url.path in PAGES:
            self._page(PAGES[url.path], role)
        elif url.path == "/share" and ACCESS.locked and role == OWNER:
            self._page("share.html", role)
        elif url.path == "/static/lightweight-charts.js":
            self._send(200, "text/javascript", (HERE / "static" / "lightweight-charts.js").read_bytes(), {"Cache-Control": "private, max-age=86400"})
        elif url.path == "/themes.json":
            self._send(200, "application/json", (HERE / "themes.json").read_bytes())
        else:
            self._send(404, "text/plain", b"Not found")

    def _post(self):
        path, content_type = urlparse(self.path).path, self.headers.get("Content-Type", "")
        if path not in ("/api/open", "/api/share", "/api/watchlists", "/api/ask"):
            return self._send(404, "text/plain", b"Not found")
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 <= length <= 64_000:  # 20 lists of 50 tickers, or 7 questions with their answers, is under this
            return self._json(413, {"error": "Too large."})
        role = ACCESS.role(self.headers.get("Cookie"))
        body = self.rfile.read(length)
        if path == "/api/open":
            status, answer = handle_open(body, content_type)
            return self._json(status, answer, {"Set-Cookie": self._cookie(answer["role"])} if status == 200 else {})
        if role is None:
            return self._json(401, {"error": "Open your link to the app again to go on."})
        if path == "/api/ask":
            if role == GUEST and not GUEST_REQUESTS.allow():
                return self._json(429, {"error": "The app is busy. Try again in a minute."})
            return self._json(*handle_ask(body, content_type, answer=counted(ask, role)))
        if role != OWNER:
            return self._json(403, {"error": "Only the owner can change this."})
        self._json(*(handle_share if path == "/api/share" else handle_save_watchlists)(body, content_type))

    def _cookie(self, role: str) -> str:
        # Hosts handle HTTPS themselves and say so in this header. Over plain HTTP a Secure cookie would be dropped.
        secure = "; Secure" if self.headers.get("X-Forwarded-Proto", "").split(",")[0].strip() == "https" else ""
        return f"{COOKIE}={ACCESS.cookie_value(role)}; Path=/; Max-Age={COOKIE_DAYS * 86400}; HttpOnly; SameSite=Lax{secure}"

    def _page(self, name: str, role: str | None, status: int = 200):
        """A page, marked with the visitor's role: what a guest can't use is hidden. The checks above are what enforce it."""
        html = (HERE / name).read_bytes().replace(b"<html", f'<html data-role="{role if ACCESS.locked else "local"}"'.encode(), 1)
        if ACCESS.locked and role == OWNER and name in PAGES.values():
            html = html.replace(b"</main>", b'<p style="font-size:13px"><a href="/share">Share this app</a></p></main>', 1)
        self._send(status, "text/html; charset=utf-8", html)

    def _json(self, status: int, body, headers: dict = {}):
        self._send(status, "application/json", to_json(body), headers)

    def _send(self, status, content_type, body, headers={}):
        if len(body) > 1000 and "gzip" in self.headers.get("Accept-Encoding", ""):
            body, headers = gzip.compress(body, 5), {**headers, "Content-Encoding": "gzip"}
        try:
            self.send_response(status)
            for name, value in {"Content-Type": content_type, "Content-Length": len(body), "Vary": "Accept-Encoding, Cookie",
                                "Cache-Control": "private, no-cache", **SENT_HEADERS, **headers}.items():
                self.send_header(name, str(value))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # the browser left the page before the answer was ready


class Server(ThreadingHTTPServer):
    request_queue_size = 128  # a page asks for many companies at once; the usual 5 turns some away


def main():
    host, port = os.environ.get("BIND_HOST", "").strip() or "127.0.0.1", _whole_number("PORT", 8000)
    if why := problem(host, ACCESS.key):
        raise SystemExit(why)
    try:
        storage.FOLDER.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=storage.FOLDER):
            pass
    except OSError as e:
        raise SystemExit(f"Can't save files in {storage.FOLDER}: {e}")
    try:
        server = Server((host, port), Handler)
    except OSError as e:
        raise SystemExit(f"Can't use port {port} ({e.strerror}). Is the app already running? Set PORT to use another.")
    if host not in LOOPBACK:
        if "SEC_USER_AGENT" not in os.environ:
            print("Set SEC_USER_AGENT to \"your-app your@email\": the SEC may block clients that don't identify themselves.", flush=True)
        # Built before anyone asks for it, so the first visitor to the Screener doesn't wait half a minute.
        threading.Thread(target=handle_screen, daemon=True).start()
    print(f"Stock research on {'http://localhost' if host in LOOPBACK else host}:{port}", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # how hosts stop a server
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
