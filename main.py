"""Scenario DCF for a US-listed stock.  Usage: python main.py AAPL [--price 250]"""
import argparse

import requests

from dcf import (DISCOUNT_STEPS, TERMINAL_STEPS, Scenario, implied_growth, present_values, sensitivity,
                 value_per_share)
from edgar import annual_revenue, extract_inputs, fetch_facts, share_units_fixed, split_adjusted
from price import fetch_price, fetch_risk_free, fetch_splits, fetch_weekly_closes
from wacc import beta, wacc


def historical_growth(history: dict[str, float]) -> tuple[float, str]:
    """Lower of the 3- and 5-year growth rates (CAGR), clipped to -10%..20%, and a note saying how it was set.
    The lower of the two keeps a recent slowdown from being hidden by an older boom."""
    def cagr(span):
        if not history:
            return None
        last = max(history)
        window = [k for k in sorted(history) if int(k[:4]) >= int(last[:4]) - span]
        first, years = window[0], int(last[:4]) - int(window[0][:4])
        if years < 1 or history[first] <= 0 or history[last] <= 0:
            return None
        return (history[last] / history[first]) ** (1 / years) - 1

    rates = [r for r in (cagr(3), cagr(5)) if r is not None]
    if not rates:
        return 0.05, "default 5%: not enough revenue history"
    g = min(rates)
    clipped = min(max(g, -0.10), 0.20)
    note = "lower of 3- and 5-yr revenue growth"
    if clipped != g:
        note += f", {'capped' if g > clipped else 'floored'} from {g:.1%}"
    return clipped, note


def fetch_company(ticker: str) -> tuple[str, dict]:
    """A company's name and SEC facts, restated for stock splits, with the dates of any spin-offs. If the splits can't be had, neither usually can a
    price, so the facts are still returned."""
    name, facts = fetch_facts(ticker)
    facts = share_units_fixed(facts)
    try:
        splits, spin_offs = fetch_splits(ticker)
        return name, {**split_adjusted(facts, splits), "spin_offs": spin_offs}
    except (requests.RequestException, KeyError, TypeError, ValueError):
        return name, facts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ticker")
    p.add_argument("--price", type=float, help="share price (default: latest market price)")
    p.add_argument("--growth", type=float, help="base-case FCF growth, e.g. 0.08 (default: from revenue history)")
    p.add_argument("--discount", type=float, help="WACC (default: estimated with CAPM from market data)")
    p.add_argument("--terminal", type=float, default=0.025)
    p.add_argument("--shares", type=float, help="diluted share count, if EDGAR lacks one")
    a = p.parse_args()

    if a.price is None:
        a.price, when = fetch_price(a.ticker)
        print(f"Live price ${a.price:,.2f} as of {when}")
    name, facts = fetch_company(a.ticker)
    market = market_inputs(a.ticker) if a.discount is None else None
    r = analyse(name, facts, a.price, a.growth, a.discount, a.terminal, a.shares, market)
    a.discount = r["scenarios"][1]["discount"]

    print(f"\n{name}  ({a.ticker.upper()})  price ${a.price:,.2f}")
    n = r["notes"]
    print(f"FCF ${r['fcf']/1e9:,.1f}B ({n['fcf_method']}; latest FY{n['fcf_year'][:4]} ${r['fcf_latest']/1e9:,.1f}B)")
    print(f"Balance sheet {n['balance_date']}: cash ${r['cash']/1e9:,.1f}B   debt ${r['debt']/1e9:,.1f}B"
          f"   shares {r['shares']/1e9:,.2f}B ({n['shares_note']})")
    w = r["wacc_parts"]
    if w:
        print(f"WACC {a.discount:.1%} ({r['discount_note']}): equity {w['equity_weight']:.0%} at {w['cost_of_equity']:.1%}"
              f" = {w['risk_free']:.2%} Treasury + beta {w['beta']:.2f} x 5% premium;"
              f" debt {1 - w['equity_weight']:.0%} at {w['cost_of_debt']:.1%} before tax")
    print(f"Growth: {r['growth_note']}.  Terminal value is {r['terminal_share']:.0%} of the base-case value.")
    print("FCF history: " + "  ".join(f"{k[:4]} {v/1e9:,.1f}B" for k, v in list(r["history"].items())[-6:]))

    print(f"\n{'':6}{'growth':>8}{'WACC':>10}{'terminal':>10}{'value':>11}{'vs price':>10}")
    for s in r["scenarios"]:
        v = f"{s['value']:>11,.0f}{s['value'] / a.price - 1:>+10.0%}" if s["value"] is not None else f"{'n/a':>11}"
        print(f"{s['label']:6}{s['growth']:>8.1%}{s['discount']:>10.1%}{s['terminal']:>10.1%}{v}")

    sens = r["sensitivity"]
    print(f"\nBase-case value per share  (rows: WACC, columns: terminal growth)")
    print(f"{'':8}" + "".join(f"{c:>10.1%}" for c in sens["terminals"]))
    for d, row in zip(sens["discounts"], sens["values"]):
        print(f"{d:>8.1%}" + "".join(f"{v:>10,.0f}" if v is not None else f"{'-':>10}" for v in row))

    ig = r["implied_growth"]
    implied = f"{ig:.1%}" if ig is not None else "a rate outside -50%..100%"
    print(f"\nReverse DCF: starting from FCF ${r['fcf']/1e9:,.1f}B, ${a.price:,.2f} prices in {implied} growth a year"
          f" for 5 years, fading to {a.terminal:.1%} by year 10 ({a.discount:.1%} WACC).\n")


def market_wide() -> dict:
    """The CAPM inputs every stock shares, so a page valuing many stocks can fetch them once."""
    from datetime import date
    risk_free, rf_date = fetch_risk_free(date.today().year)
    return {"risk_free": risk_free, "rf_date": rf_date, "index": fetch_weekly_closes("^GSPC")}


def market_inputs(ticker: str, wide: dict | None = None) -> dict:
    """10-year Treasury yield and the stock's beta against the S&P 500 (2 years of weekly returns)."""
    wide = wide or market_wide()
    return {"risk_free": wide["risk_free"], "rf_date": wide["rf_date"],
            "beta": beta(fetch_weekly_closes(ticker), wide["index"])}


def analyse(name: str, facts: dict, price: float, growth: float | None = None, discount: float | None = None,
            terminal: float = 0.025, shares: float | None = None, market: dict | None = None) -> dict:
    """Everything the CLI and the web page show, as plain numbers.
    With no discount rate given, WACC comes from `market` (see market_inputs), or 9% if that is missing."""
    inp, history, notes = extract_inputs(facts, shares)
    if inp.fcf <= 0:
        raise SystemExit(f"{name}'s free cash flow after stock compensation is negative ({notes['fcf_method']}); "
                         "a DCF on it isn't meaningful.")
    wacc_parts = None
    if discount is not None:
        discount_note = "set by you"
    elif market:
        discount, wacc_parts = wacc(market["risk_free"], market["beta"], price * inp.shares, inp.debt)
        wacc_parts["rf_date"] = market["rf_date"]
        discount_note = "auto: CAPM"
    else:
        discount, discount_note = 0.09, "default 9%: market data unavailable"
    if discount <= terminal:
        raise SystemExit("The discount rate (WACC) must be above terminal growth.")
    if growth is None:
        g, growth_note = historical_growth(annual_revenue(facts))  # revenue: steadier than FCF
    else:
        g, growth_note = growth, "set by you"

    # Bear/bull move only the business assumptions; WACC stays put (the grid shows its effect).
    scenarios = {
        "Bear": Scenario(g - 0.05, discount, terminal - 0.005),
        "Base": Scenario(g, discount, terminal),
        "Bull": Scenario(g + 0.05, discount, terminal + 0.005),
    }
    base = scenarios["Base"]
    pv_fcf, pv_tv = present_values(inp, base)
    return {
        "name": name, "price": price,
        "fcf": inp.fcf, "fcf_latest": history[max(history)],
        "cash": inp.cash, "debt": inp.debt, "shares": inp.shares, "history": history,
        "notes": notes, "growth_note": growth_note, "discount_note": discount_note, "wacc_parts": wacc_parts, "terminal_share": pv_tv / (pv_fcf + pv_tv),
        "scenarios": [{"label": label, "growth": s.growth, "discount": s.discount, "terminal": s.terminal_growth,
                       "value": value_per_share(inp, s) if s.discount > s.terminal_growth else None}
                      for label, s in scenarios.items()],
        "sensitivity": {
            "discounts": [base.discount + d for d in DISCOUNT_STEPS],
            "terminals": [base.terminal_growth + d for d in TERMINAL_STEPS],
            "values": sensitivity(inp, base),
        },
        "implied_growth": implied_growth(inp, price, discount, terminal),
    }


if __name__ == "__main__":
    main()
