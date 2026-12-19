"""Discounted cash flow maths: scenario values, sensitivity grid, reverse DCF."""
from dataclasses import dataclass


DISCOUNT_STEPS = (-0.02, -0.01, 0, 0.01, 0.02)     # sensitivity grid rows
TERMINAL_STEPS = (-0.01, -0.005, 0, 0.005, 0.01)   # sensitivity grid columns


@dataclass(frozen=True)
class Inputs:
    fcf: float     # latest annual free cash flow
    cash: float
    debt: float
    shares: float


@dataclass(frozen=True)
class Scenario:
    growth: float           # FCF growth for the first half of the projection, then fading
    discount: float         # required return
    terminal_growth: float  # growth forever after the projection


def growth_rates(s: Scenario, years: int = 10) -> list[float]:
    """Full growth for the first half, then equal steps down to terminal growth in the final year."""
    high = years // 2
    return [s.growth + (s.terminal_growth - s.growth) * max(0, t - high) / (years - high)
            for t in range(1, years + 1)]


def present_values(inp: Inputs, s: Scenario, years: int = 10) -> tuple[float, float]:
    """(PV of the projected cash flows, PV of the terminal value). End-of-year discounting."""
    if s.discount <= s.terminal_growth:
        raise ValueError("discount rate must exceed terminal growth")
    fcf, pv = inp.fcf, 0.0
    for t, g in enumerate(growth_rates(s, years), start=1):
        fcf *= 1 + g
        pv += fcf / (1 + s.discount) ** t
    terminal = fcf * (1 + s.terminal_growth) / (s.discount - s.terminal_growth)
    return pv, terminal / (1 + s.discount) ** years


def value_per_share(inp: Inputs, s: Scenario, years: int = 10) -> float:
    return (sum(present_values(inp, s, years)) + inp.cash - inp.debt) / inp.shares


def sensitivity(inp: Inputs, s: Scenario, years: int = 10) -> list[list[float | None]]:
    """Rows: discount -2..+2 pp. Columns: terminal growth -1..+1 pp. None where discount <= terminal."""
    return [
        [value_per_share(inp, Scenario(s.growth, s.discount + dr, s.terminal_growth + dg), years)
         if s.discount + dr > s.terminal_growth + dg else None
         for dg in TERMINAL_STEPS]
        for dr in DISCOUNT_STEPS
    ]


def implied_growth(inp: Inputs, price: float, discount: float, terminal_growth: float,
                   years: int = 10) -> float | None:
    """Reverse DCF: the FCF growth rate at which the DCF value equals today's price.
    None if that rate is outside -50%..+100%, so a search limit is never reported as an answer."""
    value = lambda g: value_per_share(inp, Scenario(g, discount, terminal_growth), years)
    lo, hi = -0.5, 1.0  # value rises with growth when FCF > 0, so bisection works
    if not value(lo) <= price <= value(hi):
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        if value(mid) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
