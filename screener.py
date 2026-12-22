"""Whole-market screen from SEC "frames": one figure for every filer in one request.

A frame holds each company's value for one calendar period (CY2025 for a full year, CY2026Q3I for a balance
on a quarter-end date). About 40 requests give revenue, profit, cash flow and balance sheet for ~5,000
companies; the page filters them in the browser.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import requests

from edgar import _get

FRAME = "https://data.sec.gov/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json"
ANNUAL = {  # metric -> alternative tags; where a company reports several, the largest wins
    "revenue": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenuesNetOfInterestExpense",
                "SalesRevenueNet"),
    "net_income": ("NetIncomeLoss",),
    "ocf": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsToAcquireOtherPropertyPlantAndEquipment"),
}
BALANCE = {  # a shorter version of edgar.balance_at, which the stock page uses
    "cash": ("us-gaap", ("CashAndCashEquivalentsAtCarryingValue",), "USD"),
    "investments": ("us-gaap", ("MarketableSecuritiesCurrent", "ShortTermInvestments",
                                "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecurities"), "USD"),
    "long_investments": ("us-gaap", ("MarketableSecuritiesNoncurrent",), "USD"),
    "debt": ("us-gaap", ("LongTermDebt", "LongTermDebtNoncurrent"), "USD"),
    "commercial_paper": ("us-gaap", ("CommercialPaper",), "USD"),
    "shares": ("dei", ("EntityCommonStockSharesOutstanding",), "shares"),
}
QUARTER = {  # figures for the quarter's three months, not a balance on its last day
    # Fallback share count. Companies with several share classes (Alphabet, Meta) give the cover-page count per
    # class, and frames leave out per-class figures; their diluted average is reported whole.
    "diluted_shares": ("us-gaap", ("WeightedAverageNumberOfDilutedSharesOutstanding",), "shares"),
}


def merge_max(frames: list[dict]) -> dict[int, tuple[str, float]]:
    """cik -> (name, value), keeping the largest value where a company appears in several frames."""
    out: dict[int, tuple[str, float]] = {}
    for f in frames:
        for row in f["data"]:
            if row["cik"] not in out or row["val"] > out[row["cik"]][1]:
                out[row["cik"]] = (row["entityName"], row["val"])
    return out


def _as_frame(merged: dict[int, tuple[str, float]]) -> dict:
    return {"data": [{"cik": c, "entityName": n, "val": v} for c, (n, v) in merged.items()]}


def screen_rows(frames: dict, tickers: dict[int, str], years: tuple[int, ...]) -> list[dict]:
    """One row per company with a ticker and positive revenue in one of the recent years (all of `years`
    but the oldest, which is there only for growth). frames: (metric, year) for annual figures, (metric, None)
    for balances."""
    vals = {key: {r["cik"]: r["val"] for r in f["data"]} for key, f in frames.items()}
    names = {r["cik"]: r["entityName"] for f in frames.values() for r in f["data"]}
    get = lambda metric, year, cik: vals.get((metric, year), {}).get(cik)
    rows = []
    for cik, ticker in tickers.items():
        year = next((y for y in years[:-1] if (get("revenue", y, cik) or 0) > 0), None)
        if year is None:
            continue
        revenue, prior = get("revenue", year, cik), get("revenue", year - 1, cik)
        net_income, ocf = get("net_income", year, cik), get("ocf", year, cik)
        fcf = ocf - (get("capex", year, cik) or 0) if ocf is not None else None
        cash = get("cash", None, cik)
        extra = lambda m: get(m, None, cik) or 0
        net_cash = (cash + extra("investments") + extra("long_investments") - extra("debt") - extra("commercial_paper")
                    if cash is not None else None)
        ratio = lambda x: x / revenue if x is not None else None
        rows.append({
            "ticker": ticker, "name": names[cik], "year": year, "revenue": revenue,
            "revenue_growth": revenue / prior - 1 if prior and prior > 0 else None,
            "net_income": net_income, "net_margin": ratio(net_income), "fcf": fcf, "fcf_margin": ratio(fcf),
            "net_cash": net_cash, "shares": get("shares", None, cik) or get("diluted_shares", None, cik),
        })
    return rows


def _frame(taxonomy: str, tag: str, unit: str, period: str) -> dict:
    try:
        return _get(FRAME.format(taxonomy=taxonomy, tag=tag, unit=unit, period=period))
    except requests.HTTPError as e:  # a tag nobody used in that period has no frame
        if e.response is not None and e.response.status_code == 404:
            return {"data": []}
        raise


def _quarters(today: date) -> list[str]:
    """The two latest quarter-end dates whose 10-Qs are mostly filed (45+ days ago), older first."""
    ends = [date(y, m, 1) - timedelta(days=1) for y in (today.year - 1, today.year) for m in (1, 4, 7, 10)]
    ends = [d for d in ends if (today - d).days >= 45][-2:]
    return [f"CY{d.year}Q{(d.month - 1) // 3 + 1}I" for d in ends]


def fetch_screen(today: date | None = None) -> dict:
    today = today or date.today()
    years = (today.year, today.year - 1, today.year - 2, today.year - 3)
    jobs = {}  # (metric, year or quarter) -> frames to merge
    for metric, tags in ANNUAL.items():
        for y in years:
            jobs[(metric, y)] = [("us-gaap", t, "USD", f"CY{y}") for t in tags]
    for metric, (taxonomy, tags, unit) in (BALANCE | QUARTER).items():
        for q in _quarters(today):  # CY2026Q3I is the balance on the quarter's last day, CY2026Q3 the quarter
            jobs[(metric, q)] = [(taxonomy, t, unit, q if metric in BALANCE else q.removesuffix("I")) for t in tags]
    calls = sorted({c for cs in jobs.values() for c in cs})
    with ThreadPoolExecutor(6) as pool:  # SEC allows 10 requests a second
        got = dict(zip(calls, pool.map(lambda c: _frame(*c), calls)))
    frames = {}
    for (metric, period), cs in jobs.items():
        merged = merge_max([got[c] for c in cs])
        if metric in ANNUAL:
            frames[(metric, period)] = _as_frame(merged)
        else:  # the later quarter wins; the earlier one fills in companies that haven't filed it yet
            earlier = frames.get((metric, None), {"data": []})
            frames[(metric, None)] = _as_frame({**{r["cik"]: (r["entityName"], r["val"]) for r in earlier["data"]},
                                                **merged})
    tickers = {}
    for c in _get("https://www.sec.gov/files/company_tickers.json").values():  # largest companies first
        tickers.setdefault(c["cik_str"], c["ticker"])
    rows = screen_rows(frames, tickers, years)
    return {"rows": rows, "as_of": today.isoformat(), "balance_date": _quarters(today)[-1]}
