"""Local web page for the scenario DCF.  Run: python server.py, then open http://localhost:8000"""
import importlib
import importlib.util
import json
import math
import os
import threading
import time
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
import watchlist
from saved_screen import SavedScreen
from insiders import insider_trades
from concurrent.futures import ThreadPoolExecutor

PAGE = Path(__file__).with_name("index.html")
# Gemini's SDK lets timeouts through as its HTTP library's own errors, and uses httpx or its fork httpx2,
# whichever is installed.
AI_CONNECTION_ERRORS = tuple(importlib.import_module(m).HTTPError for m in ("httpx", "httpx2") if importlib.util.find_spec(m))
_cache: dict[str, tuple[str, dict]] = {}  # ticker -> (name, facts); EDGAR data changes quarterly
_calendar: list = []  # [fetched at, {symbol: entry}, note]: one Finnhub pass for every company, kept 6 hours
_calendar_lock = threading.Lock()  # the page loads companies in parallel; only one request may fetch the calendar
_submissions: dict[str, tuple[float, tuple]] = {}  # ticker -> (fetched at, filings); an hour, to catch new releases
_quotes: dict[str, tuple[float, float, str]] = {}  # ticker -> (fetched at, price, as-of); slider moves reuse it
_screen_quotes: dict[str, tuple[float, float, str, list]] = {}  # the same with the past year's splits, for the screener
_candles: dict[str, tuple[float, list]] = {}  # ticker -> (fetched at, daily candles); 15 minutes
_screen = SavedScreen()
_markets: dict[str, tuple[float, dict | None]] = {}  # ticker -> (fetched at, CAPM inputs or None if unavailable)


_wide: list = []  # [fetched at, the CAPM inputs every stock shares, or None if unavailable]
_wide_lock = threading.Lock()  # a watchlist values its stocks in parallel; only one request may fetch these


def _ticker(query: str) -> str:
    """The ticker in a query, as the SEC and Yahoo write it: "brk.b" becomes BRK-B."""
    return parse_qs(query).get("ticker", [""])[0].strip().upper().replace(".", "-")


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
    if "ticker" not in q:
        return 400, {"error": "Enter a ticker."}
    try:
        nums = {k: float(q[k]) for k in ("price", "growth", "discount", "terminal", "shares") if k in q}
    except ValueError:
        return 400, {"error": "Numbers only, please."}
    if not all(map(math.isfinite, nums.values())) or nums.get("price", 1) <= 0 or nums.get("shares", 1) <= 0:
        return 400, {"error": "Use ordinary numbers; price and share count must be above zero."}
    ticker = _ticker(query)
    num = lambda k, default=None: nums.get(k, default)
    try:
        if "price" in nums:
            price, price_note = nums["price"], "entered by you"
        else:
            if time.monotonic() - _quotes.get(ticker, (-1e9,))[0] > 60:
                _quotes[ticker] = (time.monotonic(), *quote(ticker))
            _, price, when = _quotes[ticker]
            price_note = f"live, {when}"
        if ticker not in _cache:
            _cache[ticker] = fetch(ticker)
        name, facts = _cache[ticker]
        market = _market(ticker) if "discount" not in nums else None
        result = analyse(name, facts, price, num("growth"), num("discount"), num("terminal", 0.025),
                         num("shares"), market)
        return 200, result | {"price_note": price_note}
    except (SystemExit, ValueError) as e:  # edgar/analyse stop with a readable message
        return 400, {"error": str(e)}
    except requests.RequestException:
        return 502, {"error": "Couldn't reach SEC EDGAR or the price feed. Check your connection, or type a price."}


_filings: dict[str, dict] = {}  # ticker -> latest 10-K text; refetched only on server restart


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
    if not ticker or not question:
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
        if ticker not in _filings:
            _filings[ticker] = fetch(ticker)
        f = _filings[ticker]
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


_briefs: dict[str, dict] = {}  # ticker -> {"version", "body"}, as in overviews.py


def handle_brief(query: str, fetch=latest_10k, write=brief, subs=fetch_submissions, version=brief_version,
                 folder=overviews.FOLDER) -> tuple[int, dict]:
    """Overview, bull case and bear case from the ticker's latest 10-K, with quotes. A brief costs up to ~$0.30, so
    it's saved and written again only for a newer 10-K, or a different model or prompt. If that fails, the saved
    one is shown with a note saying why."""
    ticker = _ticker(query)
    if not watchlist.TICKER.fullmatch(ticker):  # it becomes part of a file name
        return 400, {"error": "Enter a ticker."}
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
        if _filings.get(ticker, {}).get("url") != url:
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
        return 400, {"error": "Enter a ticker."}
    try:
        if ticker not in _cache:
            _cache[ticker] = fetch(ticker)
        name, facts = _cache[ticker]
        price, when = quote(ticker)
        return 200, {**analyse_stock(name, facts, price, closes(ticker), bool(PREFERRED.search(ticker))), "price_note": f"live, {when}"}
    except (SystemExit, ValueError) as e:
        return 400, {"error": str(e)}
    except requests.RequestException:
        return 502, {"error": "Couldn't reach SEC EDGAR or the price feed. Try again in a minute."}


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
    if ticker not in _submissions or time.time() - _submissions[ticker][0] > 3600:
        _submissions[ticker] = (time.time(), subs(ticker))
    return _submissions[ticker][1]


def handle_earnings(query: str, subs=fetch_submissions, fetch=fetch_company, calendar=upcoming) -> tuple[int, dict]:
    """Earnings page: past results releases with what was reported, and the expected next one."""
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": "Enter a ticker."}
    try:
        name, cik, recent = _recent_filings(ticker, subs)
        if ticker not in _cache:
            _cache[ticker] = fetch(ticker)
        reports = with_results(report_dates(recent), series(_cache[ticker][1]))
        reports = [r | {"url": report_url(cik, recent, r["quarter_end"])} if "eps_year_earlier" in r else r for r in reports]
        entries, note = calendar()
        return 200, {"name": name, "ticker": ticker, "reports": reports[:8], "calendar_note": note,
                     "next": from_calendar(entries.get(ticker) or entries.get(ticker.replace("-", ".")), reports, next_report(reports))}
    except (SystemExit, ValueError) as e:
        return 400, {"error": str(e)}
    except requests.RequestException:
        return 502, {"error": "Couldn't reach SEC EDGAR. Try again in a minute."}


def handle_insiders(query: str, subs=fetch_submissions) -> tuple[int, dict]:
    """Insiders' purchases and sales over the last 180 days."""
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": "Enter a ticker."}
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
        if time.monotonic() - _screen_quotes.get(t, (-1e9,))[0] > 900:
            try:
                _screen_quotes[t] = (time.monotonic(), *quote(t))
            except (SystemExit, requests.RequestException, KeyError, TypeError, ValueError):
                return None
        _, price, _, splits = _screen_quotes[t]
        return {"price": price, "splits": splits}
    with ThreadPoolExecutor(8) as pool:
        return 200, dict(zip(tickers, pool.map(one, tickers)))


def handle_candles(query: str, daily=fetch_daily) -> tuple[int, dict]:
    ticker = _ticker(query)
    if not ticker:
        return 400, {"error": "Enter a ticker."}
    try:
        if time.monotonic() - _candles.get(ticker, (-1e9,))[0] > 900:
            _candles[ticker] = (time.monotonic(), daily(ticker))
    except SystemExit as e:
        return 400, {"error": str(e)}
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return 502, {"error": "Couldn't reach the price feed."}
    return 200, {"ticker": ticker, "candles": _candles[ticker][1]}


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


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        handlers = {"/api/watchlists": handle_save_watchlists, "/api/ask": handle_ask}
        handle = handlers.get(urlparse(self.path).path)
        if not handle:
            return self._send(404, "text/plain", b"Not found")
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 <= length <= 64_000:  # 20 lists of 50 tickers, or 7 questions with their answers, is under this
            return self._send(413, "application/json", json.dumps({"error": "Too large."}).encode())
        status, body = handle(self.rfile.read(length), self.headers.get("Content-Type", ""))
        self._send(status, "application/json", json.dumps(body).encode())

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/dcf":
            status, body = handle_query(url.query)
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/api/brief":
            status, body = handle_brief(url.query)
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/api/stock":
            status, body = handle_stock(url.query)
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/api/earnings":
            status, body = handle_earnings(url.query)
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/api/insiders":
            status, body = handle_insiders(url.query)
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/api/candles":
            status, body = handle_candles(url.query)
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/static/lightweight-charts.js":
            self._send(200, "text/javascript", (PAGE.parent / "static" / "lightweight-charts.js").read_bytes())
        elif url.path == "/api/screen":
            status, body = handle_screen()
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/api/watchlists":
            status, body = handle_watchlists()
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/api/prices":
            status, body = handle_prices(url.query)
            self._send(status, "application/json", json.dumps(body).encode())
        elif url.path == "/screener":
            self._send(200, "text/html; charset=utf-8", (PAGE.parent / "screener.html").read_bytes())
        elif url.path == "/earnings":
            self._send(200, "text/html; charset=utf-8", (PAGE.parent / "earnings.html").read_bytes())
        elif url.path == "/themes.json":
            self._send(200, "application/json", (PAGE.parent / "themes.json").read_bytes())
        elif url.path == "/insights":
            self._send(200, "text/html; charset=utf-8", (PAGE.parent / "insights.html").read_bytes())
        elif url.path == "/compare":
            self._send(200, "text/html; charset=utf-8", (PAGE.parent / "compare.html").read_bytes())
        elif url.path == "/stock":
            self._send(200, "text/html; charset=utf-8", (PAGE.parent / "stock.html").read_bytes())
        elif url.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
        else:
            self._send(404, "text/plain", b"Not found")

    def _send(self, status, content_type, body):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionError):
            pass  # the browser left the page before the answer was ready


if __name__ == "__main__":
    print("Scenario DCF on http://localhost:8000")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
