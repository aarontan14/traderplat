"""Fetch a company's reported financials from SEC EDGAR and turn them into DCF inputs."""
import os
from datetime import date, timedelta

import requests

from dcf import Inputs

# SEC asks every client to identify itself; set SEC_USER_AGENT to "your-app your@email".
HEADERS = {"User-Agent": os.environ.get("SEC_USER_AGENT", "dcf-prototype contact@example.com")}


def _company(ticker: str) -> dict:
    ticker = ticker.upper().replace(".", "-")  # the SEC writes share classes with a dash: BRK.B is BRK-B
    tickers = _get("https://www.sec.gov/files/company_tickers.json")
    match = next((c for c in tickers.values() if c["ticker"] == ticker), None)
    if match is None:
        raise SystemExit(f"Unknown ticker: {ticker}")
    return match


def fetch_facts(ticker: str) -> tuple[str, dict]:
    match = _company(ticker)
    return match["title"], _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{match['cik_str']:010d}.json")["facts"]


def fetch_submissions(ticker: str) -> tuple[str, int, dict]:
    """Name, CIK and the recent-filings table (parallel lists: form, filingDate, items, ...; newest first)."""
    match = _company(ticker)
    return match["title"], match["cik_str"], _get(f"https://data.sec.gov/submissions/CIK{match['cik_str']:010d}.json")["filings"]["recent"]


def _get(url: str) -> dict:
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.json()


def _annual(gaap: dict, tag: str, unit: str = "USD") -> dict[str, float]:
    """Full-year values from 10-K filings, keyed by period end date. Later filings (restatements) win."""
    out = {}
    for f in gaap.get(tag, {}).get("units", {}).get(unit, []):
        if f["form"] == "10-K" and f.get("start") and \
                (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days > 350:
            out[f["end"]] = f["val"]
    return out


CAPEX_TAGS = ("PaymentsToAcquireOtherPropertyPlantAndEquipment",  # Eli Lilly's main capex line
              "PaymentsToAcquireProductiveAssets", "PaymentsToAcquirePropertyPlantAndEquipment")  # later ones win
CAPEX_FALLBACKS = ("PaymentsToAcquireOtherProductiveAssets",  # Verizon; first one found wins
                   "PaymentsForConstructionInProcess", "PaymentsForCapitalImprovements", "PaymentsToAcquireMachineryAndEquipment",
                   "PaymentsToAcquireOilAndGasPropertyAndEquipment", "PaymentsToExploreAndDevelopOilAndGasProperties",
                   "PaymentsToAcquireOilAndGasProperty")


def capex_tags(gaap: dict) -> tuple[str, ...]:
    """The tags holding a company's capital spending, later ones winning. A fallback counts only if none of the usual
    tags is still in use: for a company that files both, the fallback is a small part of the total."""
    def newest(tag):
        return max((f["end"] for f in gaap.get(tag, {}).get("units", {}).get("USD", [])), default="")
    ocf = max(map(newest, ("NetCashProvidedByUsedInOperatingActivities",
                           "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations")))
    if not ocf:
        return CAPEX_TAGS
    recent = (date.fromisoformat(ocf) - timedelta(days=400)).isoformat()
    if any(newest(t) >= recent for t in CAPEX_TAGS):
        return CAPEX_TAGS
    return (*(t for t in CAPEX_FALLBACKS if newest(t) >= recent), "")[:1] + CAPEX_TAGS


def _at(gaap: dict, tag: str, end: str) -> float:
    """A balance-sheet value at exactly `end`; 0 if the tag has none on that date. Later filings win."""
    vals = [f["val"] for f in gaap.get(tag, {}).get("units", {}).get("USD", []) if f["end"] == end]
    return vals[-1] if vals else 0.0


def _latest(gaap: dict, tag: str, unit: str = "USD", since: str = "") -> tuple[str, float] | None:
    """(date, value) of the most recent fact dated on or after `since`; None if there is none (a dropped tag)."""
    facts = [f for f in gaap.get(tag, {}).get("units", {}).get(unit, []) if f["end"] >= since]
    return (lambda f: (f["end"], f["val"]))(max(facts, key=lambda f: f["end"])) if facts else None


def annual_revenue(facts: dict) -> dict[str, float]:
    """Full-year revenue by period end. Companies switch tags over the years; later tags win on overlap."""
    gaap = facts["us-gaap"]
    return _annual(gaap, "SalesRevenueNet") | \
        _annual(gaap, "RevenueFromContractWithCustomerExcludingAssessedTax") | \
        _annual(gaap, "RevenuesNetOfInterestExpense") | _annual(gaap, "Revenues")  # contract revenue leaves out interest (Amex)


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
        capex |= _annual(gaap, tag)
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
    if takes_deposits(_on(gaap, on)):
        raise SystemExit("This company takes deposits, so its cash isn't its own to value; a DCF on it isn't meaningful.")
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
    elif cover:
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
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents")
DEBT_TAGS = ("LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations", "LongTermDebtCurrent",
             "LongTermDebtAndCapitalLeaseObligationsCurrent", "DebtCurrent", "CommercialPaper", "ShortTermBorrowings",
             "DebtInstrumentCarryingAmount")
LONG_DEBT_TAGS = (*DEBT_TAGS[:5], "DebtInstrumentCarryingAmount")
INTEREST_TAGS = ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestPaidNet", "InterestPaid")
SHORT_TERM_TAGS = ("MarketableSecuritiesCurrent", "ShortTermInvestments", "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
                   "AvailableForSaleSecuritiesDebtSecurities")
OTHER_BALANCE_TAGS = ("MarketableSecuritiesNoncurrent", "EquityMethodInvestments", "MinorityInterest",
                      "FinanceLeaseLiabilityNoncurrent", "FinanceLeaseLiabilityCurrent")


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
    interest = float("inf") if past_year(LONG_DEBT_TAGS) else max(past_year(INTEREST_TAGS), default=0)
    return cash_and_debt(_on(gaap, on), interest)


def takes_deposits(at) -> bool:
    """True for banks and card companies. Their cash is matched by customers' deposits, which aren't debt, so net
    cash and a cash flow valuation would both mislead. Other companies' deposits (on orders, say) are far smaller."""
    return (at("Deposits") or 0) > 0.1 * (at("Assets") or float("inf"))
