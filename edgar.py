"""Fetch a company's reported financials from SEC EDGAR and turn them into DCF inputs."""
import math
import os
import sys
import threading
import time
from datetime import date, timedelta

import requests

from dcf import Inputs
from recent import Recent

# SEC asks every client to identify itself; set SEC_USER_AGENT to "your-app your@email".
HEADERS = {"User-Agent": os.environ.get("SEC_USER_AGENT", "dcf-prototype contact@example.com")}


_pace = threading.Lock()
_next_request = 0.0
_tickers = Recent(1, 86400, stale=7 * 86400)


def sec_get(url: str, timeout: float = 20) -> requests.Response:
    """Every request to the SEC goes through here, at most eight a second: it blocks clients that make over ten, and
    several people can be using the app at once."""
    global _next_request
    with _pace:
        start = max(time.monotonic(), _next_request)
        _next_request = start + 0.125
    time.sleep(max(0.0, start - time.monotonic()))
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r


def _company(ticker: str) -> dict:
    ticker = ticker.upper().replace(".", "-")  # the SEC writes share classes with a dash: BRK.B is BRK-B
    tickers = _tickers.fetch("all", lambda: _get("https://www.sec.gov/files/company_tickers.json"))
    match = next((c for c in tickers.values() if c["ticker"] == ticker), None)
    if match is None:
        raise SystemExit(f"Unknown ticker: {ticker}")
    return match


def fetch_facts(ticker: str) -> tuple[str, dict]:
    match = _company(ticker)
    try:
        facts = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{match['cik_str']:010d}.json")["facts"]
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:  # a fund, or a company that has only just listed
            raise SystemExit(f"{match['title']} has no financial data at the SEC.") from e
        raise
    return match["title"], slim(facts)


def slim(facts: dict) -> dict:
    """Only what the app reads. The rest is most of a large company's data, and a small server holds several companies."""
    return {part: {tag: {"units": {unit: [{k: sys.intern(v) if isinstance(v, str) else v for k, v in f.items() if k in KEPT}
                                          for f in rows] for unit, rows in x["units"].items()}}
                   for tag, x in facts[part].items()} for part in ("us-gaap", "dei") if part in facts}


KEPT = ("start", "end", "val", "form", "filed")


def fetch_submissions(ticker: str) -> tuple[str, int, dict]:
    """Name, CIK and the recent-filings table (parallel lists: form, filingDate, items, ...; newest first)."""
    match = _company(ticker)
    return match["title"], match["cik_str"], _get(f"https://data.sec.gov/submissions/CIK{match['cik_str']:010d}.json")["filings"]["recent"]


def _get(url: str) -> dict:
    return sec_get(url).json()


def _annual(gaap: dict, tag: str, unit: str = "USD") -> dict[str, float]:
    """Full-year values from annual reports, keyed by period end date. Later filings (restatements) win."""
    out = {}
    for f in gaap.get(tag, {}).get("units", {}).get(unit, []):
        if f["form"].startswith(ANNUAL_FORMS) and f.get("start") and \
                (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days > 350:
            out[f["end"]] = f["val"]
    return out


ANNUAL_FORMS = ("10-K", "20-F", "40-F")  # US companies, then foreign ones: Magna files a 40-F, in US-GAAP
CAPEX_TAGS = ("PaymentsToAcquireOtherPropertyPlantAndEquipment",  # Eli Lilly's main capex line
              "PaymentsToAcquireProductiveAssets", "PaymentsToAcquirePropertyPlantAndEquipment")  # the largest wins
CAPEX_FALLBACKS = ("PaymentsToAcquireOtherProductiveAssets",  # Verizon; first one found wins
                   "PaymentsForConstructionInProcess", "PaymentsForCapitalImprovements", "PaymentsToAcquireMachineryAndEquipment",
                   "PaymentsToAcquireOilAndGasPropertyAndEquipment", "PaymentsToExploreAndDevelopOilAndGasProperties",
                   "PaymentsToAcquireOilAndGasProperty")


def capex_tags(gaap: dict) -> tuple[str, ...]:
    """The tags holding a company's capital spending, the largest winning. A fallback counts only if none of the usual
    tags is still in use: for a company that files both, the fallback is a small part of the total."""
    ocf = {**_annual(gaap, "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
           **_annual(gaap, "NetCashProvidedByUsedInOperatingActivities")}
    if not ocf or any(max(ocf) in _annual(gaap, t) for t in CAPEX_TAGS):
        return CAPEX_TAGS
    return (*(t for t in CAPEX_FALLBACKS if max(ocf) in _annual(gaap, t)), "")[:1] + CAPEX_TAGS


def split_adjusted(facts: dict, splits: list[tuple[str, float]]) -> dict:
    """The facts with share counts and per-share figures restated for `splits`, [(date, new shares per old one)].
    Filings restate only the periods they compare with, so after Booking's 25-for-1 split a trailing year mixed old and
    new earnings per share, and after SanDisk's the share count was too low until its next filing."""
    def adjust(unit, fs):
        if unit not in ("shares", "USD/shares"):
            return fs
        out = []
        for f in fs:
            k = math.prod(factor for when, factor in splits if f.get("filed", "9999") < when)
            out.append({**f, "val": f["val"] * k if unit == "shares" else f["val"] / k} if k != 1 else f)
        return out
    if not splits:
        return facts
    return {**facts, **{part: {tag: {**x, "units": {u: adjust(u, fs) for u, fs in x["units"].items()}}
                               for tag, x in facts[part].items()} for part in ("us-gaap", "dei") if part in facts}}


def share_units_fixed(facts: dict) -> dict:
    """The facts with any average share count that's a thousand times too high or low put right, going by the same
    period's profit and earnings per share (Repay files 83.5 billion shares for 83.5 million)."""
    gaap = facts.get("us-gaap", {})
    rows = lambda tag, unit: gaap.get(tag, {}).get("units", {}).get(unit, [])
    profit = {(f.get("start"), f["end"]): f["val"] for f in rows("NetIncomeLoss", "USD") if f.get("form", "").startswith(("10-", "20-F", "40-F"))}
    out = dict(gaap)
    for kind, tag in (("Diluted", "WeightedAverageNumberOfDilutedSharesOutstanding"), ("Basic", "WeightedAverageNumberOfSharesOutstandingBasic")):
        eps = {(f.get("start"), f["end"]): f["val"] for f in rows(f"EarningsPerShare{kind}", "USD/shares")}
        fixed, changed = [], False
        for f in rows(tag, "shares"):
            key = (f.get("start"), f["end"])
            implied = profit[key] / eps[key] if profit.get(key) and eps.get(key) else 0
            factor = next((k for k in (1e3, 1e-3) if implied and 0.8 < abs(f["val"] / implied) / k < 1.25), None)
            changed |= bool(factor)
            fixed.append({**f, "val": f["val"] / factor} if factor else f)
        if changed:
            out[tag] = {**gaap[tag], "units": {**gaap[tag]["units"], "shares": fixed}}
    return {**facts, "us-gaap": out} if gaap else facts


def spun_off_since(facts: dict, on: str) -> str | None:
    """The date of a spin-off after `on`, the latest balance sheet's date, or None. The price then no longer includes a
    business that the figures still do (Corteva's seeds)."""
    return next((day for day in facts.get("spin_offs", ()) if day > on), None)


def files_20f(gaap: dict) -> bool:
    """True for foreign companies on form 20-F. Their US-listed shares often stand for several ordinary ones (eight,
    for Alibaba), a ratio that isn't in SEC data, so a share count or per-share figure can't be set against the price."""
    facts = [f for t in ("NetIncomeLoss", "ProfitLoss") for f in gaap.get(t, {}).get("units", {}).get("USD", []) if f.get("form")]
    return bool(facts) and max(facts, key=lambda f: f["end"])["form"].startswith("20-F")


def _at(gaap: dict, tag: str, end: str) -> float:
    """A balance-sheet value at exactly `end`; 0 if the tag has none on that date. Later filings win."""
    vals = [f["val"] for f in gaap.get(tag, {}).get("units", {}).get("USD", []) if f["end"] == end]
    return vals[-1] if vals else 0.0


def _latest(gaap: dict, tag: str, unit: str = "USD", since: str = "") -> tuple[str, float] | None:
    """(date, value) of the most recent fact dated on or after `since`; None if there is none (a dropped tag)."""
    facts = [f for f in gaap.get(tag, {}).get("units", {}).get(unit, []) if f["end"] >= since]
    return (lambda f: (f["end"], f["val"]))(max(facts, key=lambda f: f["end"])) if facts else None


REVENUE_TAGS = ("SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenuesNetOfInterestExpense",
                "RegulatedAndUnregulatedOperatingRevenue", "Revenues")  # the fourth is Xcel Energy's
BANK_REVENUE = ("InterestIncomeExpenseNet", "NoninterestIncome")  # small banks tag no total, only fees as contract revenue
REVENUE_FALLBACK = "RevenueFromContractWithCustomerIncludingAssessedTax"  # Valero's only one; Constellation's includes beer tax


def main_figure(a: float, b: float) -> float:
    """A company's revenue where two tags give different figures, `b` the preferred one. That one stands unless the other
    is over 5% larger, when it's only a part: General Mills once put a joint venture's sales under "Revenues", and NetApp
    one of its segments'. A thousand times apart is a mistake in the filing's units (Tigo's). Checked against profit plus
    costs for the 12 cases of 2024 and 2025 that could be: wrong only for Williams and BRC, whose contract sales include gas it resells at cost."""
    if min(a, b) > 0 and abs(max(a, b) / min(a, b) / 1000 - 1) < 0.001:
        return min(a, b)
    return a if a > 1.05 * b else b


def by_main_figure(a: dict, b: dict) -> dict:
    return a | {k: main_figure(a[k], v) if k in a else v for k, v in b.items()}


def by_largest(a: dict, b: dict) -> dict:
    """Capital spending: SkyWest gives aircraft under one tag and everything else, 5% of the total, under another."""
    return a | {k: max(a.get(k, v), v) for k, v in b.items()}


def annual_revenue(facts: dict) -> dict[str, float]:
    """Full-year revenue by period end."""
    out = {}
    for tag in REVENUE_TAGS:
        out = by_main_figure(out, _annual(facts["us-gaap"], tag))
    return _annual(facts["us-gaap"], REVENUE_FALLBACK) | out


TAX_RATE = 0.21  # shortcut: US federal rate for the interest add-back; use each company's effective rate if it matters.


def extract_inputs(facts: dict, shares: float | None = None) -> tuple[Inputs, dict[str, float], dict]:
    """Returns DCF inputs, the free cash flow history ({period end: FCF}) and notes on how each input was set.
    `shares` overrides the share count, for companies (e.g. Visa) that only file custom share tags."""
    # shortcut: covers the US-GAAP tags used by the large caps tested so far; a company using other tags
    # stops with an error below. Add fallback tags as you meet them.
    gaap = facts.get("us-gaap")
    if not gaap:
        raise SystemExit("No US-GAAP financials in EDGAR; foreign companies usually file under IFRS.")
    ocf = _annual(gaap, "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations") | \
        _annual(gaap, "NetCashProvidedByUsedInOperatingActivities")
    capex = {}
    for tag in capex_tags(gaap):
        capex = by_largest(capex, {end: abs(v) for end, v in _annual(gaap, tag).items()})  # Sonic Automotive's are negative
    sbc = _annual(gaap, "ShareBasedCompensation")
    interest = _annual(gaap, "InterestPaid") | _annual(gaap, "InterestPaidNet")

    # Free cash flow to the firm, to match discounting at WACC and subtracting debt afterwards:
    # operating cash flow already has interest taken off, so add it back after tax. Stock compensation is
    # added back in operating cash flow but is a real cost (paid in dilution), so take it off again.
    history = {end: ocf[end] - capex[end] - sbc.get(end, 0) + interest.get(end, 0) * (1 - TAX_RATE)
               for end in sorted(ocf) if end in capex}
    if not history or max(history) != max(ocf):
        raise SystemExit("No free cash flow found for the latest 10-K year.")
    fy = max(history)

    # Normalized FCF: average FCF margin over the last 3 fiscal years x latest revenue. This smooths a one-off
    # year without penalising growth. If margins fell every year it's a trend (e.g. a capex build-out), not a
    # one-off, so averaging would flatter it: use the latest year instead.
    revenue = annual_revenue(facts)
    margins = [history[e] / revenue[e] for e in sorted(history) if int(e[:4]) >= int(fy[:4]) - 2 and revenue.get(e)]
    if len(margins) == 3 and margins[0] > margins[1] > margins[2]:
        fcf, method = history[fy], "latest year: margins fell 3 years running"
    elif margins and revenue.get(fy):
        fcf, method = sum(margins) / len(margins) * revenue[fy], f"{len(margins)}-yr average margin"
    else:
        fcf, method = history[fy], "latest year"

    # Read the whole balance sheet at one date: the latest cash figure on or after the fiscal year end.
    on = max((found[0] for t in CASH_TAGS if (found := _latest(gaap, t, since=fy))), default=fy)
    if day := spun_off_since(facts, on):
        raise SystemExit(f"This company spun off a business on {day}, after its latest figures, so a DCF on them can't be "
                         "set against today's price.")
    if holds_customers_money(_on(gaap, on)):
        raise SystemExit("This company holds customers' money (deposits or insurance claims), so its cash isn't its own to value; "
                         "a DCF on it isn't meaningful.")
    cash, debt = balance_at(gaap, on)
    if debt is None and balance_at(gaap, fy)[1] is not None:  # the 10-K gives more detail than the 10-Qs
        on = fy
        cash, debt = balance_at(gaap, on)
    if debt is None:
        raise SystemExit("No total debt figure in SEC data for this company, so a value per share can't be worked out.")
    cash_missing = cash is None
    cash = cash or 0.0

    # Shares: period-end count from the filing's cover page, plus dilution (diluted minus basic, latest year).
    diluted = _annual(gaap, "WeightedAverageNumberOfDilutedSharesOutstanding", "shares")
    basic = _annual(gaap, "WeightedAverageNumberOfSharesOutstandingBasic", "shares")
    both = sorted(set(diluted) & set(basic))
    dilution = diluted[both[-1]] - basic[both[-1]] if both else 0.0
    cover = _latest(facts.get("dei", {}), "EntityCommonStockSharesOutstanding", "shares", since=fy)
    if shares:
        shares_note = "entered by you"
    elif files_20f(gaap):
        raise SystemExit("This foreign company's US-listed shares may each stand for several ordinary shares: enter the "
                         "number of US-listed shares under Diluted shares (--shares on the command line).")
    elif cover and cover[1]:  # CHS, a cooperative, reports zero
        shares, shares_note = cover[1] + dilution, f"{cover[0]} count + dilution"
    elif diluted:
        shares, shares_note = diluted[max(diluted)], f"FY{max(diluted)[:4]} diluted average"
    else:
        raise SystemExit("No current share count in SEC data for this company: enter one under Diluted shares "
                         "(--shares on the command line).")

    notes = {"fcf_year": fy, "fcf_method": method, "margins": margins, "balance_date": on,
             "shares_note": shares_note, "sbc": sbc.get(fy, 0),
             "interest_added": fy in interest, "cash_missing": cash_missing}
    return Inputs(fcf=fcf, cash=cash, debt=debt, shares=shares), history, notes


CASH_TAGS = ("CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsAndShortTermInvestments",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsIncludingDisposalGroupAndDiscontinuedOperations", "Cash")
DEBT_TAGS = ("LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermDebtCurrent",
             "LongTermDebtAndCapitalLeaseObligationsCurrent", "DebtCurrent", "CommercialPaper", "ShortTermBorrowings",
             "DebtInstrumentCarryingAmount")
LONG_DEBT_TAGS = (*DEBT_TAGS[:5], "DebtInstrumentCarryingAmount")
INTEREST_TAGS = ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestPaidNet", "InterestPaid")
SHORT_TERM_TAGS = ("MarketableSecuritiesCurrent", "ShortTermInvestments", "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
                   "AvailableForSaleSecuritiesDebtSecurities")
CLAIM_TAGS = ("LiabilityForClaimsAndClaimsAdjustmentExpense", "LiabilityForFuturePolicyBenefits", "PolicyholderContractDeposits")
OTHER_BALANCE_TAGS = ("MarketableSecuritiesNoncurrent", "EquityMethodInvestments", "MinorityInterest",
                      "FinanceLeaseLiabilityNoncurrent", "FinanceLeaseLiabilityCurrent", "NotesPayable")


def cash_and_debt(at, interest: float) -> tuple[float | None, float | None]:
    """(cash, debt) on one balance-sheet date, both broadly defined; None where the figure is unknown.
    `at(tag)` gives a tag's value, or None. With no long-term debt figure on this date, the `interest` paid
    in the past year tells a debt-free company from one whose debt isn't in the data (Ford, Oracle): at 5%, would the
    borrowing behind it matter next to the cash? Then debt is unknown, not zero. The stock page, the DCF and the screener all use this one rule."""
    val = lambda tag: at(tag) or 0.0
    first = lambda tags: next((v for v in map(val, tags) if v), 0.0)

    # Tags overlap (Amazon's available-for-sale total includes some of its cash), so take the first, never the largest.
    cash_tag = next((t for t in CASH_TAGS if at(t) is not None), None)
    cash = None
    if cash_tag:
        cash = val(cash_tag) + val("MarketableSecuritiesNoncurrent") + val("EquityMethodInvestments")
        if cash_tag != "CashCashEquivalentsAndShortTermInvestments":  # that one includes them (Target)
            cash += first(SHORT_TERM_TAGS)

    if all(at(t) is None for t in LONG_DEBT_TAGS):
        notes = val("NotesPayable")  # PulteGroup's whole debt, but others' may be a small loan: is it enough for the interest?
        if notes and notes >= interest / 0.12:
            return cash, notes + val("MinorityInterest")
    if all(at(t) is None for t in LONG_DEBT_TAGS) and interest / 0.05 > 0.1 * (cash or 0):
        return cash, None
    total, noncurrent = val("LongTermDebt"), first(DEBT_TAGS[1:3])
    current = first(DEBT_TAGS[3:5])
    borrowed = max(val("CommercialPaper"), val("ShortTermBorrowings"))  # the second usually includes the first
    if total:
        debt = total + borrowed
    else:  # DebtCurrent, where filed, covers both the part of long-term debt due this year and short-term borrowing
        debt = noncurrent + max(val("DebtCurrent"), current + borrowed) or val("DebtInstrumentCarryingAmount")
    if total or val("LongTermDebtNoncurrent") or not noncurrent:  # the capital-lease tag already includes these
        debt += val("FinanceLeaseLiabilityNoncurrent") + val("FinanceLeaseLiabilityCurrent")
    return cash, debt + val("MinorityInterest")


def _on(gaap: dict, on: str):
    """at(tag) for cash_and_debt: the tag's value on one date, or None. Later filings win."""
    def at(tag):
        vals = [f["val"] for f in gaap.get(tag, {}).get("units", {}).get("USD", []) if f["end"] == on]
        return vals[-1] if vals else None
    return at


def balance_at(gaap: dict, on: str) -> tuple[float | None, float | None]:
    """(cash, debt) on one date."""
    since = (date.fromisoformat(on) - timedelta(days=400)).isoformat()
    past_year = lambda tags: [f["val"] for t in tags for f in gaap.get(t, {}).get("units", {}).get("USD", [])
                              if since <= f["end"] <= on and f["val"] > 0]
    # Long-term debt in the past year, but none on this date: also unknown. Chevron gives it only once a year.
    filed = [(f["end"], f["val"]) for t in LONG_DEBT_TAGS for f in gaap.get(t, {}).get("units", {}).get("USD", []) if since <= f["end"] <= on]
    if filed and not any(v for end, v in filed if end == max(filed)[0]):
        interest = 0  # its latest figure is zero: paid off (SanDisk)
    elif filed and (_on(gaap, on)("NotesPayable") or 0) > 0.5 * max(filed)[1]:
        interest = 0  # the same loans under another tag between annual reports (LGI Homes), so they're the debt
    else:
        interest = float("inf") if past_year(LONG_DEBT_TAGS) else max(past_year(INTEREST_TAGS), default=0)
    return cash_and_debt(_on(gaap, on), interest)


def holds_customers_money(at) -> bool:
    """True for banks, card companies and insurers. Their cash and bonds are matched by customers' deposits or claims,
    which aren't debt, so net cash and a cash flow valuation would both mislead. Other companies' deposits (on orders,
    say) are far smaller, and so are the claims of UnitedHealth, which is as much a services company."""
    assets = at("Assets") or float("inf")
    claims, benefits, contracts = (at(t) or 0 for t in CLAIM_TAGS)
    return (at("Deposits") or 0) > 0.1 * assets or claims + contracts > 0.2 * assets \
        or claims + contracts + benefits > 0.4 * assets  # GE still owes 28% of its assets on insurance it no longer sells
