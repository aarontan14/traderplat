"""Fetch a company's reported financials from SEC EDGAR and turn them into DCF inputs."""
import os
from datetime import date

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
        _annual(gaap, "RevenueFromContractWithCustomerExcludingAssessedTax") | _annual(gaap, "Revenues")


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
    # Some companies (e.g. Nvidia since 2020) report capex under ProductiveAssets instead.
    capex = _annual(gaap, "PaymentsToAcquireProductiveAssets") | \
        _annual(gaap, "PaymentsToAcquirePropertyPlantAndEquipment")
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
    cash_fact = _latest(gaap, "CashAndCashEquivalentsAtCarryingValue", since=fy)
    on = cash_fact[0] if cash_fact else fy
    cash, debt = balance_at(gaap, on)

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
             "interest_added": fy in interest}
    return Inputs(fcf=fcf, cash=cash, debt=debt, shares=shares), history, notes


def balance_at(gaap: dict, on: str) -> tuple[float, float]:
    """(cash, debt) on one balance-sheet date, both broadly defined."""
    at = lambda tag: _at(gaap, tag, on)

    # Companies file debt under one of these sets of tags; use the first set with a value on that date.
    debt_sets = [("LongTermDebt",), ("LongTermDebtNoncurrent", "LongTermDebtCurrent"),
                 ("LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligationsCurrent")]
    chosen = next((tags for tags in debt_sets if any(at(t) for t in tags)), ())
    debt = sum(at(t) for t in chosen) + at("CommercialPaper") + at("MinorityInterest")
    if chosen != debt_sets[2]:  # that set already includes finance leases
        debt += at("FinanceLeaseLiabilityNoncurrent") + at("FinanceLeaseLiabilityCurrent")

    # Short-term investments go by several names; take the first one present so nothing is counted twice.
    short_term = next((v for v in map(at, ("MarketableSecuritiesCurrent", "ShortTermInvestments",
                                            "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
                                            "AvailableForSaleSecuritiesDebtSecurities")) if v), 0.0)
    cash = at("CashAndCashEquivalentsAtCarryingValue") + short_term + at("MarketableSecuritiesNoncurrent") \
        + at("EquityMethodInvestments")

    return cash, debt
