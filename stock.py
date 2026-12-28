"""Stock analysis page data: quarterly, trailing-twelve-month and annual series from SEC filings, plus key ratios."""
from datetime import date, timedelta
from functools import reduce

from edgar import (ANNUAL_FORMS, BANK_REVENUE, CAPEX_TAGS, REVENUE_FALLBACK, REVENUE_TAGS, _at, _latest, _on, balance_at, capex_tags, files_20f, holds_customers_money, main_figure,
                   by_largest, by_main_figure, spun_off_since)

# metric: (US-GAAP tags, later ones win where they overlap; unit; is it an average rather than a total?)
METRICS = {
    "revenue": ((REVENUE_FALLBACK, *REVENUE_TAGS), "USD", False),
    "operating_income": (("OperatingIncomeLoss",), "USD", False),
    "net_income": (("ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "NetIncomeLoss"), "USD", False),
    "ocf": (("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
             "NetCashProvidedByUsedInOperatingActivities"), "USD", False),
    "capex": (CAPEX_TAGS, "USD", False),  # or a fallback: see edgar.capex_tags
    "sbc": (("ShareBasedCompensation",), "USD", False),
    "d_and_a": (("Depreciation", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization",
                 "DepreciationDepletionAndAmortization"), "USD", False),
    "dividends_paid": (("PaymentsOfOrdinaryDividends", "PaymentsOfDividendsCommonStock", "PaymentsOfDividends"), "USD", False),
    "buybacks": (("PaymentsForRepurchaseOfCommonStock",), "USD", False),
    "eps": (("NetIncomeLossNetOfTaxPerOutstandingLimitedPartnershipUnitDiluted", "EarningsPerShareDiluted"), "USD/shares", False),
    "dps": (("CommonStockDividendsPerShareCashPaid", "CommonStockDividendsPerShareDeclared"), "USD/shares", False),
    "income_tax": (("IncomeTaxExpenseBenefit",), "USD", False),
    "interest": (("InterestAndDebtExpense", "InterestExpenseDebt", "InterestExpenseNonoperating", "InterestExpense"), "USD", False),
    "shares": (("WeightedAverageNumberOfDilutedSharesOutstanding",), "shares", True),
}
OUTFLOWS = {"capex", "dividends_paid", "buybacks"}  # tagged as amounts paid, so a minus sign is a slip (Sonic Automotive)
KEEP = {"quarterly": 20, "ttm": 20, "annual": 10}  # how many periods each chart shows
QUARTER = range(80, 121)  # days; 120 not 100 because 52/53-week years (Costco, PepsiCo) have a 16- or 17-week quarter


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def periods(facts: list[dict], average: bool = False) -> dict[str, dict[str, float]]:
    """Quarterly, TTM and annual values keyed by period end, from one tag's duration facts.
    Filings give some figures only year-to-date (cash flows: 3, 6, 9 months, then the full year in the 10-K,
    which has no fourth-quarter figure at all), so a missing quarter is the difference between consecutive
    year-to-date figures. For an average, such as share count, differences mean nothing: the full-year
    figure stands in for the fourth quarter."""
    quarters, years, to_date = {}, {}, {}
    for f in facts:  # filing order, so restated figures overwrite earlier ones
        if f.get("start") and f["form"].startswith((*ANNUAL_FORMS, "10-Q")):
            n = _days(f["start"], f["end"])
            if n < 350 or f["form"].startswith(ANNUAL_FORMS):  # Pilgrim's Pride's 10-Q gave a quarter the whole year's dates
                to_date.setdefault(f["start"], {})[f["end"]] = f["val"]
            if n in QUARTER:
                quarters[f["end"]] = f["val"]
            elif 350 <= n <= 380 and f["form"].startswith(ANNUAL_FORMS):  # Amazon's 10-Qs give trailing years too
                years[f["end"]] = f["val"]
    for start, by_end in to_date.items():
        ends = sorted(by_end)
        for prev, end in zip(ends, ends[1:]):
            if not average and end not in quarters and _days(prev, end) in QUARTER and _days(start, end) <= 380:
                quarters[end] = by_end[end] - by_end[prev]
    if average:
        quarters = {e: v for e, v in years.items() if e not in quarters} | quarters

    q = dict(sorted(quarters.items()))
    ends = list(q)
    ttm = {}
    for i in range(3, len(ends)):
        # Four back-to-back quarters: no gap longer than a quarter. (A fixed span between first and last end
        # fails 52/53-week years, where it's 252 or 280 days depending on where the 16-week quarter falls.)
        if all(_days(a, b) in QUARTER for a, b in zip(ends[i - 3:i], ends[i - 2:i + 1])):
            ttm[ends[i]] = q[ends[i]] if average else sum(q[e] for e in ends[i - 3:i + 1])
    # A quarter missing from SEC's data (Cardinal Health's March 2026) breaks that chain for a year. The last full year,
    # plus this year to date, less the same months a year earlier, needs only figures the filings do give.
    if not average:
        for year_end, full in years.items():
            ttm.setdefault(year_end, full)
            for start, by_end in to_date.items():
                if not 0 <= _days(year_end, start) <= 7:
                    continue
                for before, earlier in to_date.items():
                    if abs(_days(before, start) - 365) > 8:
                        continue
                    for end, val in by_end.items():
                        prior = [v for e, v in earlier.items() if abs(_days(e, end) - 365) <= 8]
                        if _days(start, end) < 350 and prior:
                            ttm.setdefault(end, full + val - prior[0])
        ttm = dict(sorted(ttm.items()))
    return {"quarterly": q, "ttm": ttm, "annual": dict(sorted(years.items()))}


def agreeing(filed: list[list[dict]]) -> list[dict]:
    """Recent facts from every tag that could be the same figure under another name, preferred tags last. AT&T's 2025
    cash flow is under one tag and 2026's under another, so a trailing year has to be pieced together. A tag that ever
    gives a different figure for the same dates (contract revenue against all revenue) is left out."""
    newest = max((f["end"] for facts in filed for f in facts), default="")
    out, seen = [], {}
    for facts in reversed(filed):
        recent = [f for f in facts if f.get("start") and f["form"].startswith((*ANNUAL_FORMS, "10-Q")) and _days(f["end"], newest) <= 900]
        if all(abs(f["val"] - v) <= 0.01 * abs(v) for f in recent if (v := seen.get((f["start"], f["end"]))) is not None):
            out = recent + out
            seen |= {(f["start"], f["end"]): f["val"] for f in recent if (f["start"], f["end"]) not in seen}
    return out


def series(facts: dict) -> dict[str, dict[str, dict[str, float]]]:
    """{metric: {"quarterly"|"ttm"|"annual": {period end: value}}}, including derived metrics."""
    gaap = facts.get("us-gaap")
    if not gaap:
        raise SystemExit("No US-GAAP financials in EDGAR; foreign companies usually file under IFRS.")
    out = {}
    for name, (tags, unit, average) in METRICS.items():
        merged = {"quarterly": {}, "ttm": {}, "annual": {}}
        filed = [gaap.get(tag, {}).get("units", {}).get(unit, []) for tag in (capex_tags(gaap) if name == "capex" else tags)]
        if name in OUTFLOWS:
            filed = [[{**f, "val": abs(f["val"])} for f in fs] for fs in filed]
        own = [periods(f, average) for f in filed]
        if name == "revenue":  # the usual tags count as one, whose figure is chosen by edgar.main_figure
            own = [own[0], {k: reduce(by_main_figure, (p[k] for p in own[1:])) for k in merged}]
            interest, fees = (periods(gaap.get(t, {}).get("units", {}).get("USD", [])) for t in BANK_REVENUE)
            own.append({k: {e: main_figure(v + fees[k][e], own[1][k].get(e, 0)) for e, v in interest[k].items() if e in fees[k]} for k in merged})
        if name == "capex":
            own = [{k: reduce(by_largest, (p[k] for p in own)) for k in merged}]
        for found in (periods(agreeing(filed), average), *own):  # each tag's own figures win; the combination fills gaps
            for kind, vals in found.items():
                merged[kind] |= vals
        out[name] = {k: dict(sorted(v.items())) for k, v in merged.items()}

    def combine(fn, *names):
        return {k: {e: fn(*(out[n][k][e] for n in names)) for e in out[names[0]][k]
                    if all(e in out[n][k] for n in names)} for k in KEEP}
    out["fcf"] = combine(lambda o, c: o - c, "ocf", "capex")
    out["fcf_after_sbc"] = combine(lambda o, c, s: o - c - s, "ocf", "capex", "sbc")
    # AMD splits its depreciation and amortization in two, and has no total.
    split = [periods(gaap.get(t, {}).get("units", {}).get("USD", [])) for t in ("OtherDepreciationAndAmortization", "AmortizationOfIntangibleAssets")]
    for k in KEEP:
        both = {e: v + split[1][k][e] for e, v in split[0][k].items() if e in split[1][k]}
        out["d_and_a"][k] = dict(sorted((both | out["d_and_a"][k]).items()))
    out["ebitda"] = combine(lambda o, d: o + d, "operating_income", "d_and_a")
    newest = max(out["net_income"]["quarterly"], default="")
    if newest and _days(max(out["operating_income"]["quarterly"], default="1900-01-01"), newest) > 400 \
            and not holds_customers_money(_on(gaap, newest)):
        # Operating income not reported, or not since 2015 (Johnson & Johnson): work back up from net income instead.
        out["ebitda"] = combine(lambda *parts: sum(parts), "net_income", "income_tax", "interest", "d_and_a")
    out["operating_margin"] = combine(lambda o, r: o / r if r else None, "operating_income", "revenue")
    # Profit before interest and tax, for companies that don't report operating income. It isn't the same thing: gains on
    # investments count here (Alphabet's would be 62%, not 33%), so it always goes by its own name.
    out["ebit"] = combine(lambda *parts: sum(parts), "net_income", "income_tax", "interest")
    out["ebit_margin"] = combine(lambda n, r: n / r if r else None, "ebit", "revenue")
    out["net_margin"] = combine(lambda n, r: n / r if r else None, "net_income", "revenue")

    # Cash and debt at each period end: balance-sheet figures, the same in the quarterly and TTM views.
    # Dates follow net income, which every company reports.
    q_ends = list(out["net_income"]["quarterly"])[-KEEP["quarterly"]:]
    y_ends = list(out["net_income"]["annual"])[-KEEP["annual"]:]
    balances = {e: balance_at(gaap, e) for e in sorted(set(q_ends + y_ends))}
    balances = {e: b for e, b in balances.items() if b[0] is not None or b[1]}  # no cash, no debt: no balance sheet
    for i, name in enumerate(("cash", "debt")):
        pick = lambda ends: {e: balances[e][i] for e in ends if e in balances and balances[e][i] is not None}
        out[name] = {"quarterly": pick(q_ends), "ttm": pick(q_ends), "annual": pick(y_ends)}
    return {m: {k: dict(list(v.items())[-KEEP[k]:]) for k, v in kinds.items()} for m, kinds in out.items()}


def _yoy(quarterly: dict[str, float]) -> float | None:
    """Latest quarter against the same quarter a year earlier."""
    if not quarterly:
        return None
    last = max(quarterly)
    prior = [e for e in quarterly if 350 <= _days(e, last) <= 380]
    if not prior or quarterly[prior[-1]] <= 0:
        return None  # growth from a loss isn't meaningful
    return quarterly[last] / quarterly[prior[-1]] - 1


def summary(price: float, shares: float | None, ttm: dict, cash: float | None, debt: float | None, equity: float,
            growth: dict) -> dict:
    """Valuation, cash-flow, margin, balance-sheet and dividend ratios. None where an input is missing."""
    div = lambda a, b: a / b if a is not None and b else None
    mcap = price * shares if shares else None  # without a share count, every ratio built on market value is blank
    ebitda, fcf, sbc = ttm.get("ebitda"), ttm.get("fcf"), ttm.get("sbc")
    earnings, eps, dividends, dps = (ttm.get(k) for k in ("net_income", "eps", "dividends_paid", "dps"))
    # Per share or in total, a ratio is the same, so either will do when a company's filings lack the other.
    if eps is not None and earnings is not None and (eps > 0) != (earnings > 0):
        eps = None  # one is distorted: Comscore's loss was a profit per share, after a one-off gain on its preferred stock
    pe = div(price, eps) if eps is not None else div(mcap, earnings) if mcap else None
    payout = div(dividends, earnings) if dividends is not None else div(dps, eps)
    return {
        "market_cap": mcap,
        "pe": pe if (pe or 0) > 0 else None,
        "ps": div(mcap, ttm.get("revenue")),
        "ev_ebitda": div(mcap + debt - cash, ebitda) if mcap and None not in (cash, debt) and (ebitda or 0) > 0 else None,
        "pb": div(mcap, equity) if equity > 0 else None,
        "fcf_yield": div(fcf, mcap),
        "fcf_after_sbc_yield": div(fcf - sbc, mcap) if fcf is not None and sbc is not None else None,
        "sbc_share_of_fcf": div(sbc, fcf) if (fcf or 0) > 0 else None,
        "operating_margin": div(ttm.get("operating_income"), ttm.get("revenue")),
        "ebit_margin": div(ttm.get("ebit"), ttm.get("revenue")) if ttm.get("operating_income") is None else None,
        "net_margin": div(ttm.get("net_income"), ttm.get("revenue")),
        "revenue_growth": growth.get("revenue"),
        "earnings_growth": growth.get("net_income"),
        "cash": cash, "debt": debt, "net_cash": cash - debt if None not in (cash, debt) else None,
        "dividend_yield": div(dps, price) if dps is not None else div(dividends, mcap),
        "payout": payout if (earnings if earnings is not None else eps or 0) > 0 else None,
    }


def analyse_stock(name: str, facts: dict, price: float, closes: dict[str, float], preferred: bool = False) -> dict:
    """Everything the stock page shows. `preferred`: the price is for a preferred share, not the company's own stock."""
    s = series(facts)
    gaap = facts["us-gaap"]
    # Every figure must be for the same twelve months. Companies drop tags: Cardinal Health's P/E once used 2016
    # earnings, the last under a tag it had stopped using.
    asof = max((max(s[m]["ttm"]) for m in ("revenue", "net_income") if s[m]["ttm"]), default=None)
    current = lambda ends: bool(ends) and asof is not None and abs(_days(max(ends), asof)) <= 20
    latest_ttm = {m: v["ttm"][max(v["ttm"])] for m, v in s.items() if current(v["ttm"])}
    on = max((e for m in ("cash", "debt") for k in ("quarterly", "annual") for e in s[m][k]), default=None)
    latest = max((e for m in ("revenue", "net_income") for k in ("quarterly", "annual") for e in s[m][k]), default=None)
    if on and latest and _days(on, latest) > 100:  # the last balance sheet with cash on it is old (PACCAR's is from 2018)
        on = latest
    cash, debt = balance_at(gaap, on) if on else (None, None)
    equity = (_at(gaap, "StockholdersEquity", on) or  # some file only the total with other owners' share (AT&T)
              _at(gaap, "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", on)
              - _at(gaap, "MinorityInterest", on)) if on else 0.0
    # Only a recent cover-page count: Visa's last undivided one is from 2010 (it now reports per share class).
    ref = on or max((e for v in s.values() for e in v["annual"]), default=None)
    since = (date.fromisoformat(ref) - timedelta(days=400)).isoformat() if ref else ""
    cover = _latest(facts.get("dei", {}), "EntityCommonStockSharesOutstanding", "shares", since=since)
    annual_shares, quarterly = s["shares"]["annual"], s["shares"]["quarterly"]
    recent_shares = quarterly[max(quarterly)] if current(quarterly) else None  # Carvana's chain of quarters has a gap
    foreign = files_20f(gaap)
    if foreign or preferred:  # per-share figures are for ordinary shares, and the price isn't
        latest_ttm.pop("eps", None), latest_ttm.pop("dps", None)
    shares = None if foreign or preferred else cover[1] if cover and cover[1] else (latest_ttm.get("shares") or recent_shares) or (annual_shares[max(annual_shares)] if annual_shares else None)
    # Visa reports shares only per class, and its classes convert to Class A at different rates, so no count can
    # be summed from them. The page still shows everything that doesn't need one.
    note = None if shares else ("This is a preferred share, so its price says nothing about the company's market value; that "
                                "and the ratios built on it are blank.") if preferred else ("This foreign company's US-listed shares may each stand for several ordinary shares, so "
                                "market value and the ratios built on it are blank.") if foreign else ("No share count in SEC data for this company (it reports shares per class), "
                                "so market value and the ratios built on it are blank.")
    newest = max((max(s[m]["quarterly"]) for m in ("revenue", "net_income") if s[m]["quarterly"]), default=None)
    if newest and _days(newest, date.today().isoformat()) > 200:
        note = f"{note + ' ' if note else ''}SEC data has nothing newer than {newest}, so these figures are old."
    if on and (day := spun_off_since(facts, on)):
        note = f"{note + ' ' if note else ''}It spun off a business on {day}, after these figures, which still include it; the price doesn't."
    growth = {m: _yoy(s[m]["quarterly"]) if s[m]["quarterly"] and _days(max(s[m]["quarterly"]), newest) <= 20 else None for m in ("revenue", "net_income")}
    ratios = summary(price, shares, latest_ttm, cash, debt, equity, growth)
    if on and holds_customers_money(_on(gaap, on)):
        ratios["net_cash"] = ratios["ev_ebitda"] = ratios["ebit_margin"] = None  # interest is a bank's cost of doing business
    return {"name": name, "price": price, "shares": shares, "shares_note": note, "balance_date": on,
            "summary": ratios,
            "series": s, "closes": closes}
