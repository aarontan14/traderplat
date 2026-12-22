"""Whole-market screen from SEC "frames": one figure for every filer in one request.

A frame holds each company's value for one calendar period (CY2025 for a full year, CY2026Q3I for a balance
on a quarter-end date). About 132 requests give revenue, profit, cash flow and balance sheet for ~5,000
companies; the page filters them in the browser.
"""
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import requests

from edgar import (CAPEX_FALLBACKS, CAPEX_TAGS, CASH_TAGS, CLAIM_TAGS, DEBT_TAGS, INTEREST_TAGS, OTHER_BALANCE_TAGS, SHORT_TERM_TAGS, _get, cash_and_debt,
                   holds_customers_money)

FRAME = "https://data.sec.gov/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json"
ANNUAL = {  # metric -> alternative tags; where a company reports several, the largest wins
    "revenue": ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenuesNetOfInterestExpense"),
    # Valero and TJX file only this one. Constellation files both, and its includes the tax on beer it passes on.
    "revenue_fallback": ("RevenueFromContractWithCustomerIncludingAssessedTax",),
    "net_income": ("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"),
    "ocf": ("NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
    "capex": CAPEX_TAGS,
    "capex_fallback": CAPEX_FALLBACKS,  # used only where a company files none of the tags above
}
BALANCE_TAGS = (*CASH_TAGS, *DEBT_TAGS, *SHORT_TERM_TAGS, *OTHER_BALANCE_TAGS, *CLAIM_TAGS, "Deposits", "Assets")
FIRST = {"ocf", "capex_fallback"}  # the first tag wins: ProfitLoss, say, includes other owners' share
PREFERRED = re.compile(r"-P[A-Z]?$")  # ATH-PA
SHARES = ("dei", "EntityCommonStockSharesOutstanding", "shares")
QUARTER = {  # figures for the quarter's three months, not a balance on its last day
    # Fallback share count. Companies with several share classes (Alphabet, Meta) give the cover-page count per
    # class, and frames leave out per-class figures; their diluted average is reported whole.
    "diluted_shares": ("us-gaap", ("WeightedAverageNumberOfDilutedSharesOutstanding",), "shares"),
}


def merge_max(frames: list[dict]) -> dict[int, tuple[str, float]]:
    """cik -> (name, value), keeping the largest value where a company appears in several frames. Exactly a thousand
    times larger is a mistake in the filing (Tigo's revenue, once), so then the smaller."""
    out: dict[int, tuple[str, float]] = {}
    for f in frames:
        for row in f["data"]:
            name, had = out.get(row["cik"], (row["entityName"], row["val"]))
            low, high = sorted((had, row["val"]))
            out[row["cik"]] = (name, low if low > 0 and abs(high / low / 1000 - 1) < 0.001 else high)
    return out


def merge_first(frames: list[dict]) -> dict[int, tuple[str, float]]:
    """cik -> (name, value), from the first frame that has the company."""
    out: dict[int, tuple[str, float]] = {}
    for f in frames:
        for row in f["data"]:
            out.setdefault(row["cik"], (row["entityName"], row["val"]))
    return out


def merge_profit(frames: list[dict], others: list[dict]) -> dict[int, tuple[str, float]]:
    """merge_first for net income, preferring a figure from the annual report. A frame gives the latest filing's figure,
    which for net income is often the proxy statement's, and many of those have it a thousand or a million times out,
    or with the wrong sign (FedEx, The RealReal). Proxies hold no revenue or cash flow, so `others`, the frames for
    those, show which filing is the annual report. A figure found only in a proxy is used if it's believable."""
    report, scale = {}, {}
    for f in others:
        for row in f["data"]:
            report.setdefault(row["cik"], set()).add(row.get("accn"))
            scale[row["cik"]] = max(scale.get(row["cik"], 0), abs(row["val"]))
    checked = merge_first([{"data": [r for r in f["data"] if r.get("accn") in report.get(r["cik"], ())]} for f in frames])
    size = lambda cik, v: abs(v) / scale[cik] if scale.get(cik) else 1
    out = {c: x for c, x in merge_first(frames).items() if 1e-5 < size(c, x[1]) < 10}
    # Close to the annual report's: the same profit, before preferred dividends (JPMorgan), so the preferred tag stands.
    return out | {c: x for c, x in checked.items() if c not in out or abs(out[c][1] - x[1]) > 0.1 * abs(x[1])}


def net_cash_frame(quarters: list[dict[str, dict]], interest: dict[int, float] | None = None) -> dict:
    """Net cash for every filer, by the stock page's own rule. quarters: {tag: frame}, newest first; each company's
    whole balance sheet comes from the newest one that has its cash. `interest`: what each company lately paid.
    Companies with unknown debt, banks and insurers are left out, so the filter can't list them as rich in cash."""
    out: dict[int, tuple[str, float]] = {}
    for frames in quarters:
        vals = {tag: {r["cik"]: r["val"] for r in f["data"]} for tag, f in frames.items()}
        for cik, (name, _) in merge_first([frames[t] for t in CASH_TAGS]).items():
            if cik not in out:
                at = lambda tag: vals[tag].get(cik)
                cash, debt = cash_and_debt(at, (interest or {}).get(cik, 0))
                out[cik] = (name, None if debt is None or holds_customers_money(at) else cash - debt)
    return _as_frame(out)


def _as_frame(merged: dict[int, tuple[str, float]]) -> dict:
    return {"data": [{"cik": c, "entityName": n, "val": v} for c, (n, v) in merged.items()]}


def screen_rows(frames: dict, tickers: dict[int, str], years: tuple[int, ...]) -> list[dict]:
    """One row per company with a ticker and positive revenue in one of the recent years (all of `years`
    but the oldest, which is there only for growth). frames: (metric, year) for annual figures, (metric, None)
    for balances."""
    vals = {key: {r["cik"]: r["val"] for r in f["data"]} for key, f in frames.items()}
    names = {r["cik"]: r["entityName"] for f in frames.values() for r in f["data"]}
    get = lambda metric, year, cik: vals.get((metric, year), {}).get(cik)
    revenue_in = lambda year, cik: get("revenue", year, cik) or get("revenue_fallback", year, cik)
    rows = []
    for cik, ticker in tickers.items():
        year = next((y for y in years[:-1] if (revenue_in(y, cik) or 0) > 0), None)
        if year is None:
            continue
        revenue, prior = revenue_in(year, cik), revenue_in(year - 1, cik)
        if prior and prior > 1e7 and revenue > 300 * prior:  # a units mistake with nothing to correct it by
            continue
        net_income, ocf = get("net_income", year, cik), get("ocf", year, cik)
        capex = get("capex", year, cik)
        if capex is None:
            capex = get("capex_fallback", year, cik)
        fcf = ocf - capex if None not in (ocf, capex) else None  # unknown spending isn't zero: ConocoPhillips
        ratio = lambda x: x / revenue if x is not None else None
        rows.append({
            "ticker": ticker, "name": names[cik], "year": year, "revenue": revenue,
            "revenue_growth": revenue / prior - 1 if prior and prior > 0 else None,
            "net_income": net_income, "net_margin": ratio(net_income), "fcf": fcf, "fcf_margin": ratio(fcf),
            "net_cash": get("net_cash", None, cik),
            # a company known only by its preferred shares has no price to multiply the count by
            "shares": None if PREFERRED.search(ticker) else get("shares", None, cik) or get("diluted_shares", None, cik),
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
        for y in years if metric.startswith("revenue") else years[:-1]:  # the oldest year is only for revenue growth
            jobs[(metric, y)] = [("us-gaap", t, "USD", f"CY{y}") for t in tags]
    quarters = _quarters(today)  # CY2026Q3I is the balance on the quarter's last day, CY2026Q3 the quarter
    for q in quarters:
        jobs[("shares", q)] = [(*SHARES, q)]
        for metric, (taxonomy, tags, unit) in QUARTER.items():
            jobs[(metric, q)] = [(taxonomy, t, unit, q.removesuffix("I")) for t in tags]
    balances = {("us-gaap", t, "USD", q) for t in BALANCE_TAGS for q in quarters}
    interest_calls = {("us-gaap", t, "USD", f"CY{today.year - 1}") for t in INTEREST_TAGS} | \
        {("us-gaap", t, "USD", q.removesuffix("I")) for t in INTEREST_TAGS for q in quarters}
    calls = sorted({c for cs in jobs.values() for c in cs} | balances | interest_calls)
    with ThreadPoolExecutor(4) as pool:  # SEC allows 10 requests a second; 6 workers went over it
        got = dict(zip(calls, pool.map(lambda c: _frame(*c), calls)))
    interest = {cik: v for cik, (_, v) in merge_max([got[c] for c in interest_calls]).items() if v > 0}
    frames = {("net_cash", None): net_cash_frame([{t: got[("us-gaap", t, "USD", q)] for t in BALANCE_TAGS}
                                                  for q in reversed(quarters)], interest)}
    for (metric, period), cs in jobs.items():
        found = [got[c] for c in cs]
        if metric == "net_income":
            merged = merge_profit(found, [got[c] for m in ("revenue", "revenue_fallback", "ocf") for c in jobs[(m, period)]])
        else:
            merged = (merge_first if metric in FIRST else merge_max)(found)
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
    return {"rows": rows, "as_of": today.isoformat(), "balance_date": quarters[-1]}
