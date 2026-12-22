"""Whole-market screen from SEC "frames": one figure for every filer in one request.

A frame holds each company's value for one calendar period (CY2025 for a full year, CY2026Q3I for a balance
on a quarter-end date). About 260 requests give revenue, profit, cash flow and balance sheet for ~5,000
companies; the page filters them in the browser.
"""
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import requests

from edgar import (ANNUAL_FORMS, BANK_REVENUE, CAPEX_FALLBACKS, CAPEX_TAGS, CASH_TAGS, CLAIM_TAGS, DEBT_TAGS, INTEREST_TAGS, OTHER_BALANCE_TAGS,
                   REVENUE_FALLBACK, REVENUE_TAGS, SHORT_TERM_TAGS, _get, cash_and_debt, holds_customers_money, main_figure)

FRAME = "https://data.sec.gov/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json"
CONCEPT = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{tag}.json"
ANNUAL = {  # metric -> alternative tags; where a company reports several, the largest wins unless noted
    "revenue": REVENUE_TAGS[1:],  # preferred ones last; the first is long out of use
    "revenue_fallback": (REVENUE_FALLBACK,),
    "bank_interest": BANK_REVENUE[:1],
    "bank_fees": BANK_REVENUE[1:],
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


def merge_revenue(frames: list[dict]) -> dict[int, tuple[str, float]]:
    """cik -> (name, value) from several tags' frames, preferred ones last, by the stock page's own rule."""
    out: dict[int, tuple[str, float]] = {}
    for f in frames:
        for row in f["data"]:
            had = out.get(row["cik"])
            out[row["cik"]] = (row["entityName"], main_figure(had[1], row["val"]) if had else row["val"])
    return out


def merge_max(frames: list[dict]) -> dict[int, tuple[str, float]]:
    """cik -> (name, value), keeping the largest value where a company appears in several frames."""
    out: dict[int, tuple[str, float]] = {}
    for f in frames:
        for row in f["data"]:
            if row["cik"] not in out or row["val"] > out[row["cik"]][1]:
                out[row["cik"]] = (row["entityName"], row["val"])
    return out


def merge_first(frames: list[dict]) -> dict[int, tuple[str, float]]:
    """cik -> (name, value), from the first frame that has the company."""
    out: dict[int, tuple[str, float]] = {}
    for f in frames:
        for row in f["data"]:
            out.setdefault(row["cik"], (row["entityName"], row["val"]))
    return out


def doubtful_profits(profits: list[dict], others: list[dict], eps: list[dict], shares: list[dict]) -> list[dict]:
    """The rows of the NetIncomeLoss frame that came from a proxy statement and are far from earnings per share times
    shares. In 2025 that was about a tenth of the proxies' figures. Which side is wrong varies, so the 10-K decides.
    Where the annual report has one of the other two profit tags, merge_profit can already tell."""
    report = {(r["cik"], r.get("accn")) for f in others for r in f["data"]}
    settled = {r["cik"] for f in profits[1:] for r in f["data"] if (r["cik"], r.get("accn")) in report}
    filers = {cik for cik, _ in report} - settled
    per_share, count = ({cik: v for cik, (_, v) in merge_first(f).items()} for f in (eps, shares))
    out = []
    for r in profits[0]["data"]:
        implied = per_share.get(r["cik"], 0) * count.get(r["cik"], 0)
        if r["cik"] in filers and (r["cik"], r.get("accn")) not in report and implied and not 0.2 < r["val"] / implied < 5:
            out.append(r)
    return out


def annual_profit(row: dict) -> dict:
    """That row with the figure from the company's own annual report for the same year, if it has one."""
    try:
        facts = _get(CONCEPT.format(cik=row["cik"], tag="NetIncomeLoss"))
    except requests.HTTPError:
        return row
    found = [f for f in facts["units"].get("USD", []) if f["form"].startswith(ANNUAL_FORMS)
             and (f.get("start"), f["end"]) == (row.get("start"), row["end"])]
    return {**row, "val": found[-1]["val"], "accn": found[-1]["accn"], "checked": True} if found else row


def merge_profit(frames: list[dict], others: list[dict]) -> dict[int, tuple[str, float]]:
    """cik -> (name, net income) from the frames for NetIncomeLoss, the same for common shares only, and ProfitLoss, which
    includes other owners' share. A frame gives the latest filing's figure, which for net income is often the proxy
    statement's, and many of those have it a thousand or a million times out, or with the wrong sign (FedEx, The RealReal).
    Proxies hold no revenue or cash flow, so `others`, the frames for those, show which filing is the annual report."""
    report, scale, names = {}, {}, {}
    for f in others:
        for row in f["data"]:
            report.setdefault(row["cik"], set()).add(row.get("accn"))
            scale[row["cik"]] = max(scale.get(row["cik"], 0), abs(row["val"]))
    given, checked = [], []  # for each tag, {cik: value}: from any filing, and from the annual report
    for f in frames:
        names |= {r["cik"]: r["entityName"] for r in f["data"]}
        given.append({r["cik"]: r["val"] for r in f["data"]})
        checked.append({r["cik"]: r["val"] for r in f["data"] if r.get("checked") or r.get("accn") in report.get(r["cik"], ())})
    out = {}
    for cik, name in names.items():
        value = _profit(*(d.get(cik) for d in (*given, *checked)), scale.get(cik))
        if value is not None:
            out[cik] = (name, value)
    return out


def _profit(net, common, total, report_net, report_common, report_total, scale: float | None) -> float | None:
    """merge_profit for one company: the figure for NetIncomeLoss, unless the annual report's others show it's wrong."""
    close = lambda a, b: a is not None and b is not None and abs(a - b) <= 0.1 * abs(b)
    if report_net is not None:
        return report_net
    if net is None and (report_common, report_total) != (None, None):
        return report_common if report_common is not None else report_total
    if net is None:
        found = common if common is not None else total
    elif report_common is not None:
        wrong = close(-net, report_common) or not 0.01 * abs(report_common) <= abs(net) <= 100 * abs(report_common) \
            or close(net, report_total) or close(report_common, report_total)  # it's the total; or they agree against it
        return report_common if wrong and not close(net, report_common) else net
    elif report_total is not None:
        return net if net * report_total > 0 and 0.05 < net / report_total < 1.1 else report_total
    else:
        found = net
    if found is None or scale and not 1e-5 < abs(found) / scale < 10:
        return None  # only a proxy has it, and it's not believable (OPKO: a loss of $226 billion)
    return found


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
    def revenue_in(year, cik):
        revenue = get("revenue", year, cik) or get("revenue_fallback", year, cik)
        interest, fees = get("bank_interest", year, cik), get("bank_fees", year, cik)
        return revenue if None in (interest, fees) else main_figure(interest + fees, revenue or 0)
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
        fcf = ocf - abs(capex) if None not in (ocf, capex) else None  # unknown spending isn't zero: ConocoPhillips
        ratio = lambda x: x / revenue if x is not None else None
        average = get("diluted_shares", None, cik)
        if average and average > 5e10:  # more than any US company has: Repay files its count a thousand times too high
            average = None
        rows.append({
            "ticker": ticker, "name": names[cik], "year": year, "revenue": revenue,
            "revenue_growth": revenue / prior - 1 if prior and prior > 0 else None,
            "net_income": net_income, "net_margin": ratio(net_income), "fcf": fcf, "fcf_margin": ratio(fcf),
            "shares_date": get("shares_date", None, cik),
            "net_cash": get("net_cash", None, cik),
            # a company known only by its preferred shares has no price to multiply the count by
            "shares": None if PREFERRED.search(ticker) else get("shares", None, cik) or average,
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
        for y in years if metric.startswith(("revenue", "bank")) else years[:-1]:  # the oldest year is only for revenue growth
            jobs[(metric, y)] = [("us-gaap", t, "USD", f"CY{y}") for t in tags]
    quarters = _quarters(today)  # CY2026Q3I is the balance on the quarter's last day, CY2026Q3 the quarter
    for q in quarters:
        jobs[("shares", q)] = [(*SHARES, q)]
        for metric, (taxonomy, tags, unit) in QUARTER.items():
            jobs[(metric, q)] = [(taxonomy, t, unit, q.removesuffix("I")) for t in tags]
    balances = {("us-gaap", t, "USD", q) for t in BALANCE_TAGS for q in quarters}
    interest_calls = {("us-gaap", t, "USD", f"CY{today.year - 1}") for t in INTEREST_TAGS} | \
        {("us-gaap", t, "USD", q.removesuffix("I")) for t in INTEREST_TAGS for q in quarters}
    per_share = {y: [[("us-gaap", t, unit, f"CY{y}") for t in tags] for tags, unit in (
        (("EarningsPerShareDiluted", "EarningsPerShareBasic"), "USD-per-shares"),
        (("WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"), "shares"))]
        for y in years[:-1]}
    calls = sorted({c for cs in jobs.values() for c in cs} | balances | interest_calls
                   | {c for pair in per_share.values() for cs in pair for c in cs})
    with ThreadPoolExecutor(4) as pool:  # SEC allows 10 requests a second; 6 workers went over it
        got = dict(zip(calls, pool.map(lambda c: _frame(*c), calls)))
        in_report = {y: [got[c] for m in ("revenue", "revenue_fallback", "ocf") for c in jobs[(m, y)]] for y in per_share}
        shown = set()  # companies with a later year on file, whose older years the screener doesn't show
        for y, pair in per_share.items():
            call = jobs[("net_income", y)][0]
            doubtful = doubtful_profits([got[c] for c in jobs[("net_income", y)]], in_report[y], *([got[c] for c in cs] for cs in pair))
            fixed = {r["cik"]: r for r in pool.map(annual_profit, [r for r in doubtful if r["cik"] not in shown])}
            shown |= {r["cik"] for c in jobs[("revenue", y)] for r in got[c]["data"]}
            got[call] = {"data": [fixed.get(r["cik"], r) for r in got[call]["data"]]}
    interest = {cik: v for cik, (_, v) in merge_max([got[c] for c in interest_calls]).items() if v > 0}
    frames = {("net_cash", None): net_cash_frame([{t: got[("us-gaap", t, "USD", q)] for t in BALANCE_TAGS}
                                                  for q in reversed(quarters)], interest)}
    for (metric, period), cs in jobs.items():
        found = [got[c] for c in cs]
        if metric == "net_income":
            merged = merge_profit(found, in_report[period])
        else:
            merged = (merge_revenue if metric == "revenue" else merge_first if metric in FIRST else merge_max)(found)
        if metric in ANNUAL:
            frames[(metric, period)] = _as_frame(merged)
        else:  # the later quarter wins; the earlier one fills in companies that haven't filed it yet
            earlier = frames.get((metric, None), {"data": []})
            frames[(metric, None)] = _as_frame({**{r["cik"]: (r["entityName"], r["val"]) for r in earlier["data"]},
                                                **merged})
    # When each share count was current. An average is dated by its quarter's end, but its filing, some 40 days later,
    # already restates it for any split in between.
    dates = {r["cik"]: (r["entityName"], (date.fromisoformat(r["end"]) + timedelta(days=wait)).isoformat())
             for metric, wait in (("diluted_shares", 40), ("shares", 0)) for q in quarters
             for c in jobs[(metric, q)] for r in got[c]["data"] if r.get("end")}
    frames[("shares_date", None)] = _as_frame(dates)
    tickers = {}
    for c in _get("https://www.sec.gov/files/company_tickers.json").values():  # largest companies first
        tickers.setdefault(c["cik_str"], c["ticker"])
    rows = screen_rows(frames, tickers, years)
    return {"rows": rows, "as_of": today.isoformat(), "balance_date": quarters[-1]}
