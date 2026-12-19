"""Market data: share prices from Yahoo Finance's chart endpoint, the 10-year yield from the US Treasury."""
import csv
import io
from datetime import datetime, timezone

import requests

# shortcut: Yahoo's chart endpoint is unofficial and keyless; it can change or disappear without notice.
# If it breaks, move to a keyed provider (e.g. Financial Modeling Prep); typing a price still works meanwhile.
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?range=1d&interval=1d"


def fetch_price(ticker: str) -> tuple[float, str]:
    """(price, 'as of' time in UTC). Yahoo writes share classes with a dash: BRK.B -> BRK-B."""
    r = requests.get(URL.format(ticker.upper().replace(".", "-")), headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
    return parse_quote(r.json())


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
    url = URL.replace("range=1d&interval=1d", "range=2y&interval=1wk").format(ticker.upper().replace(".", "-"))
    result = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10).json()["chart"]["result"][0]
    closes = result["indicators"]["adjclose"][0]["adjclose"]
    return {datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d"): c
            for t, c in zip(result["timestamp"], closes) if c is not None}


def fetch_daily(ticker: str) -> list[dict]:
    """Five years of daily candles. Yahoo adjusts these for splits but not dividends, as charts usually show."""
    url = URL.replace("range=1d", "range=5y").format(ticker.upper().replace(".", "-"))
    return parse_daily(requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10).json())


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
