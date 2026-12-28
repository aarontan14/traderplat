"""Market data: share prices from Yahoo Finance's chart endpoint, the 10-year yield from the US Treasury."""
import csv
import io
import os
from datetime import datetime, timezone
from fractions import Fraction

import requests

# shortcut: Yahoo's chart endpoint is unofficial and keyless; it can change or disappear without notice.
# If it breaks, move to a keyed provider (e.g. Financial Modeling Prep); typing a price still works meanwhile.
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?range=1d&interval=1d"


FINNHUB_QUOTE = "https://finnhub.io/api/v1/quote"


def _yahoo(ticker: str, query: str = "range=1d&interval=1d") -> dict:
    """Yahoo's answer. It writes share classes with a dash: BRK.B -> BRK-B. An unknown ticker's 404 still has an answer in
    it, which the parsers explain; a refusal (429) or a fault there is an error."""
    url = URL.replace("range=1d&interval=1d", query).format(ticker.upper().replace(".", "-"))
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    if r.status_code in (401, 403, 429) or r.status_code >= 500:
        r.raise_for_status()
    return r.json()


def fetch_price(ticker: str) -> tuple[float, str]:
    """(price, 'as of' time in UTC), from Finnhub if Yahoo can't be reached and there's a Finnhub key: Yahoo turns some
    hosting companies' servers away."""
    try:
        return parse_quote(_yahoo(ticker))
    except requests.RequestException:
        key = os.environ.get("FINNHUB_API_KEY")
        if not key:
            raise
        r = requests.get(FINNHUB_QUOTE, params={"symbol": ticker.upper().replace("-", ".")}, headers={"X-Finnhub-Token": key}, timeout=10)
        r.raise_for_status()
        quote = parse_finnhub_quote(r.json())
        if not quote:
            raise
        return quote


def parse_finnhub_quote(body: dict) -> tuple[float, str] | None:
    """(price, when), or None: for a ticker it doesn't know, Finnhub answers with zeros."""
    price, at = body.get("c"), body.get("t")
    return (price, datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")) if price and at else None


def fetch_quote(ticker: str) -> tuple[float, str, list[tuple[str, float]]]:
    """fetch_price, with the past year's splits from the same request."""
    body = _yahoo(ticker, "range=1y&interval=1mo&events=split")
    return *parse_quote(body), parse_splits(body)[0]


def fetch_splits(ticker: str) -> tuple[list[tuple[str, float]], list[str]]:
    """Every stock split, and the dates of spin-offs, oldest first."""
    return parse_splits(_yahoo(ticker, "range=max&interval=3mo&events=split"))


def parse_splits(body: dict) -> tuple[list[tuple[str, float]], list[str]]:
    """([(date, new shares per old one)], [spin-off dates]). Yahoo lists both together. A spin-off has an odd ratio (1281
    for 1000, when GE spun off its health business): it changes the price, but not the number of shares."""
    result = (body.get("chart") or {}).get("result")
    events = (result[0].get("events") or {}).get("splits", {}).values() if result else []
    splits, spin_offs = [], []
    for e in sorted(events, key=lambda e: e["date"]):
        if not (e["numerator"] and e["denominator"]):
            continue
        ratio = Fraction(e["numerator"]).limit_denominator(1000) / Fraction(e["denominator"]).limit_denominator(1000)
        day = datetime.fromtimestamp(e["date"], timezone.utc).strftime("%Y-%m-%d")
        if min(ratio.numerator, ratio.denominator) <= 4:
            splits.append((day, float(ratio)))
        else:
            spin_offs.append(day)
    return splits, spin_offs


def parse_quote(body: dict) -> tuple[float, str]:
    result = (body.get("chart") or {}).get("result")
    if not result:
        raise SystemExit("No live price for that ticker; type the price in instead.")
    meta = result[0]["meta"]
    if meta.get("currency") != "USD":  # SEC figures are in dollars, so the price must be too
        raise SystemExit(f"Live price is in {meta.get('currency')}, not USD; type a USD price in instead.")
    when = datetime.fromtimestamp(meta["regularMarketTime"], timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return meta["regularMarketPrice"], when


def fetch_weekly_closes(ticker: str) -> dict[str, float]:
    """Two years of weekly closes adjusted for dividends and splits, keyed by date (for beta)."""
    result = _yahoo(ticker, "range=2y&interval=1wk")["chart"]["result"][0]
    closes = result["indicators"]["adjclose"][0]["adjclose"]
    return {datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d"): c
            for t, c in zip(result["timestamp"], closes) if c is not None}


def fetch_daily(ticker: str) -> list[dict]:
    """Five years of daily candles. Yahoo adjusts these for splits but not dividends, as charts usually show."""
    return parse_daily(_yahoo(ticker, "range=5y&interval=1d"))


def parse_daily(body: dict) -> list[dict]:
    """Days with a missing field (halts, half-built current bars) are dropped rather than drawn as zero."""
    result = (body.get("chart") or {}).get("result")
    if not result or "timestamp" not in result[0]:
        raise SystemExit("No price history for that ticker.")
    q = result[0]["indicators"]["quote"][0]
    keys = ("open", "high", "low", "close", "volume")
    return [{"time": datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d"), **dict(zip(keys, row))}
            for t, *row in zip(result[0]["timestamp"], *(q[k] for k in keys)) if None not in row]


TREASURY = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
            "{0}/all?type=daily_treasury_yield_curve&field_tdr_date_value={0}&page&_format=csv")


def fetch_risk_free(year: int) -> tuple[float, str]:
    """(10-year Treasury yield as a decimal, its date). Early in January the new year's file can be empty."""
    for y in (year, year - 1):
        found = parse_treasury_csv(requests.get(TREASURY.format(y), timeout=10).text)
        if found:
            return found
    raise SystemExit("No Treasury yield available.")


def parse_treasury_csv(text: str) -> tuple[float, str] | None:
    """Latest 10-year yield from the Treasury's daily yield-curve CSV (newest row first)."""
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows or not rows[0].get("10 Yr"):
        return None
    month, day, year = rows[0]["Date"].split("/")
    return float(rows[0]["10 Yr"]) / 100, f"{year}-{month}-{day}"
