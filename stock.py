"""Stock analysis page data: quarterly, trailing-twelve-month and annual series from SEC filings, plus key ratios."""
from datetime import date, timedelta

from edgar import CAPEX_TAGS, _at, _latest, _on, balance_at, capex_tags, takes_deposits

# metric: (US-GAAP tags, later ones win where they overlap; unit; is it an average rather than a total?)
METRICS = {
    "revenue": (("SalesRevenueNet", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenuesNetOfInterestExpense", "Revenues"), "USD", False),
    "operating_income": (("OperatingIncomeLoss",), "USD", False),
    "net_income": (("ProfitLoss", "NetIncomeLoss"), "USD", False),
    "ocf": (("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
             "NetCashProvidedByUsedInOperatingActivities"), "USD", False),
    "capex": (CAPEX_TAGS, "USD", False),  # or a fallback: see edgar.capex_tags
    "sbc": (("ShareBasedCompensation",), "USD", False),
    "d_and_a": (("Depreciation", "DepreciationAmortizationAndAccretionNet", "DepreciationAndAmortization",
                 "DepreciationDepletionAndAmortization"), "USD", False),
    "dividends_paid": (("PaymentsOfDividendsCommonStock", "PaymentsOfDividends"), "USD", False),
    "buybacks": (("PaymentsForRepurchaseOfCommonStock",), "USD", False),
    "eps": (("EarningsPerShareDiluted",), "USD/shares", False),
    "dps": (("CommonStockDividendsPerShareCashPaid", "CommonStockDividendsPerShareDeclared"), "USD/shares", False),
    "shares": (("WeightedAverageNumberOfDilutedSharesOutstanding",), "shares", True),
}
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
        if f.get("start") and f["form"].startswith(("10-K", "10-Q")):
            n = _days(f["start"], f["end"])
            to_date.setdefault(f["start"], {})[f["end"]] = f["val"]
            if n in QUARTER:
                quarters[f["end"]] = f["val"]
            elif 350 <= n <= 380 and f["form"].startswith("10-K"):  # Amazon's 10-Qs give trailing years too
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


def series(facts: dict) -> dict[str, dict[str, dict[str, float]]]:
    """{metric: {"quarterly"|"ttm"|"annual": {period end: value}}}, including derived metrics."""
    gaap = facts.get("us-gaap")
    if not gaap:
        raise SystemExit("No US-GAAP financials in EDGAR; foreign companies usually file under IFRS.")
    out = {}
    for name, (tags, unit, average) in METRICS.items():
        merged = {"quarterly": {}, "ttm": {}, "annual": {}}
        for tag in capex_tags(gaap) if name == "capex" else tags:
            for kind, vals in periods(gaap.get(tag, {}).get("units", {}).get(unit, []), average).items():
                merged[kind] |= vals
        out[name] = {k: dict(sorted(v.items())) for k, v in merged.items()}

    def combine(fn, *names):
        return {k: {e: fn(*(out[n][k][e] for n in names)) for e in out[names[0]][k]
                    if all(e in out[n][k] for n in names)} for k in KEEP}
    out["fcf"] = combine(lambda o, c: o - c, "ocf", "capex")
    out["fcf_after_sbc"] = combine(lambda o, c, s: o - c - s, "ocf", "capex", "sbc")
    out["ebitda"] = combine(lambda o, d: o + d, "operating_income", "d_and_a")
    out["operating_margin"] = combine(lambda o, r: o / r if r else None, "operating_income", "revenue")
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
    ebitda = ttm["operating_income"] + ttm["d_and_a"] if "operating_income" in ttm and "d_and_a" in ttm else None
    fcf, sbc = ttm.get("fcf"), ttm.get("sbc")
    return {
        "market_cap": mcap,
        "pe": div(price, ttm.get("eps")) if (ttm.get("eps") or 0) > 0 else None,
        "ps": div(mcap, ttm.get("revenue")),
        "ev_ebitda": div(mcap + debt - cash, ebitda) if mcap and None not in (cash, debt) and (ebitda or 0) > 0 else None,
        "pb": div(mcap, equity) if equity > 0 else None,
        "fcf_yield": div(fcf, mcap),
        "fcf_after_sbc_yield": div(fcf - sbc, mcap) if fcf is not None and sbc is not None else None,
        "sbc_share_of_fcf": div(sbc, fcf) if (fcf or 0) > 0 else None,
        "operating_margin": div(ttm.get("operating_income"), ttm.get("revenue")),
        "net_margin": div(ttm.get("net_income"), ttm.get("revenue")),
        "revenue_growth": growth.get("revenue"),
        "earnings_growth": growth.get("net_income"),
        "cash": cash, "debt": debt, "net_cash": cash - debt if None not in (cash, debt) else None,
        "dividend_yield": div(ttm.get("dps"), price),
        "payout": div(ttm.get("dividends_paid"), ttm.get("net_income")) if (ttm.get("net_income") or 0) > 0 else None,
    }


def analyse_stock(name: str, facts: dict, price: float, closes: dict[str, float]) -> dict:
    """Everything the stock page shows."""
    s = series(facts)
    gaap = facts["us-gaap"]
    # Every figure must be for the same twelve months. Companies drop tags: Cardinal Health's P/E once used 2016
    # earnings, the last under a tag it had stopped using.
    asof = max((max(s[m]["ttm"]) for m in ("revenue", "net_income") if s[m]["ttm"]), default=None)
    current = lambda ends: bool(ends) and asof is not None and abs(_days(max(ends), asof)) <= 20
    latest_ttm = {m: v["ttm"][max(v["ttm"])] for m, v in s.items() if current(v["ttm"])}
    on = max([*s["cash"]["quarterly"], *s["debt"]["quarterly"]], default=None)
    cash, debt = balance_at(gaap, on) if on else (None, None)
    equity = _at(gaap, "StockholdersEquity", on) if on else 0.0
    # Only a recent cover-page count: Visa's last undivided one is from 2010 (it now reports per share class).
    ref = on or max((e for v in s.values() for e in v["annual"]), default=None)
    since = (date.fromisoformat(ref) - timedelta(days=400)).isoformat() if ref else ""
    cover = _latest(facts.get("dei", {}), "EntityCommonStockSharesOutstanding", "shares", since=since)
    annual_shares = s["shares"]["annual"]
    shares = cover[1] if cover else latest_ttm.get("shares") or (annual_shares[max(annual_shares)] if annual_shares else None)
    # Visa reports shares only per class, and its classes convert to Class A at different rates, so no count can
    # be summed from them. The page still shows everything that doesn't need one.
    note = None if shares else ("No share count in SEC data for this company (it reports shares per class), "
                                "so market value and the ratios built on it are blank.")
    newest = max((max(s[m]["quarterly"]) for m in ("revenue", "net_income") if s[m]["quarterly"]), default=None)
    if newest and _days(newest, date.today().isoformat()) > 200:
        note = f"{note + ' ' if note else ''}SEC data has nothing newer than {newest}, so these figures are old."
    growth = {m: _yoy(s[m]["quarterly"]) if s[m]["quarterly"] and _days(max(s[m]["quarterly"]), newest) <= 20 else None for m in ("revenue", "net_income")}
    ratios = summary(price, shares, latest_ttm, cash, debt, equity, growth)
    if on and takes_deposits(_on(gaap, on)):
        ratios["net_cash"] = ratios["ev_ebitda"] = None
    return {"name": name, "price": price, "shares": shares, "shares_note": note, "balance_date": on,
            "summary": ratios,
            "series": s, "closes": closes}
