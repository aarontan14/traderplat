"""Discount rate from market data: CAPM cost of equity blended with an after-tax cost of debt (WACC)."""
from edgar import TAX_RATE

# shortcut: fixed market assumptions. 5% equity risk premium sits in the usual 4-6% range (Damodaran
# publishes a monthly estimate); 1.5% over Treasuries is a typical investment-grade spread. A company's
# real borrowing cost (interest expense / debt, or its credit rating) would be more precise.
EQUITY_RISK_PREMIUM = 0.05
DEBT_SPREAD = 0.015


def beta(stock: dict, market: dict) -> float:
    """Slope of the stock's period returns on the market's, over the dates both have a price,
    then Blume-adjusted (0.67 x raw + 0.33): raw betas drift toward 1 over time, so this forecasts better."""
    dates = sorted(set(stock) & set(market))
    rs = [stock[b] / stock[a] - 1 for a, b in zip(dates, dates[1:])]
    rm = [market[b] / market[a] - 1 for a, b in zip(dates, dates[1:])]
    mean_s, mean_m = sum(rs) / len(rs), sum(rm) / len(rm)
    cov = sum((s - mean_s) * (m - mean_m) for s, m in zip(rs, rm))
    var = sum((m - mean_m) ** 2 for m in rm)
    return 0.67 * (cov / var) + 0.33


def wacc(risk_free: float, beta: float, equity_value: float, debt: float) -> tuple[float, dict]:
    """(WACC, its parts). Equity weighted at market value, debt at book value."""
    cost_of_equity = risk_free + beta * EQUITY_RISK_PREMIUM
    cost_of_debt = risk_free + DEBT_SPREAD
    e = equity_value / (equity_value + debt)
    rate = e * cost_of_equity + (1 - e) * cost_of_debt * (1 - TAX_RATE)
    return rate, {"risk_free": risk_free, "beta": beta, "cost_of_equity": cost_of_equity,
                  "cost_of_debt": cost_of_debt, "equity_weight": e}
