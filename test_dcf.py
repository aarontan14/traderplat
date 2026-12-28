import pytest
import requests


@pytest.fixture(autouse=True)
def no_ai_keys(monkeypatch):
    """Tests use fakes; the developer's real keys must not change which provider or data source they exercise."""
    for k in ("LLM_PROVIDER", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "FINNHUB_API_KEY"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(autouse=True)
def offline_market_data(monkeypatch):
    """Tests never reach Yahoo or the Treasury: market data looks unavailable unless a test says otherwise."""
    import server
    for cache in (server._cache, server._filings, server._submissions, server._quotes, server._screen_quotes, server._closes, server._candles,
                  server._markets, server._wide):
        cache.clear()

    def offline(*args):
        raise requests.ConnectionError("offline in tests")
    monkeypatch.setattr(server, "market_wide", offline)
    monkeypatch.setattr(server, "market_inputs", offline)

from dcf import Inputs, Scenario, growth_rates, implied_growth, present_values, sensitivity, value_per_share
from edgar import extract_inputs
from main import historical_growth


def test_historical_growth_uses_real_years_and_skips_old_gaps():
    # 2012 is outside the 5-year window; 2021 -> 2026 doubles = ~14.9% a year.
    # The 3-year window holds only 2026, so the 5-year rate is used.
    history = {"2012-01-29": 1, "2021-01-31": 50, "2026-01-25": 100}
    assert historical_growth(history)[0] == pytest.approx(2 ** (1 / 5) - 1)
    assert historical_growth({})[0] == 0.05  # company files no revenue


def test_historical_growth_takes_the_lower_of_3_and_5_years():
    # Tesla-like: big 5-year growth, slightly shrinking over the last 2 years.
    history = {"2020-12-31": 31.5, "2023-12-31": 96.8, "2024-12-31": 97.7, "2025-12-31": 94.8}
    g, note = historical_growth(history)
    assert g == pytest.approx((94.8 / 96.8) ** 0.5 - 1)
    assert note == "lower of 3- and 5-yr revenue growth"
    assert historical_growth({"2020-12-31": 1, "2025-12-31": 10})[1].endswith("capped from 58.5%")

# Hand-checked case: FCF 100, 10% growth, 10% discount, 0% terminal growth, 2 years.
# Year 1 grows at the full 10%; year 2 (the last) has faded all the way to terminal growth, 0%.
# FCF1=110 (PV 100), FCF2=110 (PV 90.91), TV=110/0.10=1100 (PV 909.09) -> EV 1100.
# Equity = 1100 + cash 50 - debt 250 = 900; 10 shares -> 90/share.
INPUTS = Inputs(fcf=100, cash=50, debt=250, shares=10)
SCENARIO = Scenario(growth=0.10, discount=0.10, terminal_growth=0.0)


def test_value_per_share_matches_hand_calculation():
    assert value_per_share(INPUTS, SCENARIO, years=2) == pytest.approx(90.0)


def test_growth_fades_to_terminal_rate_by_final_year():
    # 20% for years 1-5, then equal steps of 3.6pp down to the 2% terminal rate in year 10.
    assert growth_rates(Scenario(0.20, 0.09, 0.02)) == pytest.approx(
        [0.20] * 5 + [0.164, 0.128, 0.092, 0.056, 0.02])


def test_terminal_share_comes_from_present_values():
    pv_fcf, pv_tv = present_values(INPUTS, SCENARIO, years=2)
    assert (pv_fcf, pv_tv) == (pytest.approx(190.909, abs=1e-3), pytest.approx(909.091, abs=1e-3))


def test_discount_must_exceed_terminal_growth():
    with pytest.raises(ValueError):
        value_per_share(INPUTS, Scenario(0.05, 0.03, 0.03))


def test_implied_growth_round_trips():
    price = value_per_share(INPUTS, SCENARIO, years=2)
    assert implied_growth(INPUTS, price, 0.10, 0.0, years=2) == pytest.approx(0.10, abs=1e-6)


def test_sensitivity_centre_equals_base_value():
    grid = sensitivity(INPUTS, SCENARIO, years=2)
    assert grid[2][2] == pytest.approx(value_per_share(INPUTS, SCENARIO, years=2))


def test_sensitivity_blanks_cells_where_discount_does_not_exceed_terminal():
    # Base 5.5% discount, 2.5% terminal: the corner (3.5% discount, 3.5% terminal) is impossible.
    grid = sensitivity(INPUTS, Scenario(0.05, 0.055, 0.025))
    assert grid[0][4] is None and grid[2][2] is not None


def test_implied_growth_outside_search_range_is_none():
    assert implied_growth(INPUTS, 1e9, 0.10, 0.0) is None    # needs more than 100% growth
    no_debt = Inputs(fcf=100, cash=0, debt=0, shares=10)
    assert implied_growth(no_debt, 0.01, 0.10, 0.0) is None  # below what -50% growth gives


def _fact(val, end, start=None, form="10-K"):
    return {"val": val, "end": end, "start": start, "form": form}


def test_extract_inputs_uses_latest_annual_10k_values():
    facts = {
        "us-gaap": {
            "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
                _fact(80, "2024-12-31", "2024-01-01"),
                _fact(30, "2025-03-31", "2025-01-01", form="10-Q"),  # quarterly: ignored
                _fact(120, "2025-12-31", "2025-01-01"),
            ]}},
            "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": [
                _fact(20, "2025-12-31", "2025-01-01"),
            ]}},
            "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [_fact(40, "2025-12-31")]}},
            "LongTermDebt": {"units": {"USD": [_fact(70, "2025-12-31")]}},
        },
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_fact(10, "2026-01-31")]}}},
    }
    inputs, history, _ = extract_inputs(facts)
    assert inputs == Inputs(fcf=100, cash=40, debt=70, shares=10)
    assert history == {"2025-12-31": 100}  # 2024 has no capex fact, so no FCF for it


def test_extract_inputs_falls_back_to_productive_assets_and_ignores_stale_tags():
    facts = {
        "us-gaap": {
            "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
                _fact(120, "2025-12-31", "2025-01-01")]}},
            "PaymentsToAcquireProductiveAssets": {"units": {"USD": [
                _fact(20, "2025-12-31", "2025-01-01")]}},
            "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [_fact(40, "2026-03-31", form="10-Q")]}},
            "LongTermDebt": {"units": {"USD": [_fact(70, "2026-03-31", form="10-Q")]}},
            "CommercialPaper": {"units": {"USD": [_fact(999, "2015-12-31")]}},  # tag dropped years ago
        },
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_fact(10, "2026-01-31")]}}},
    }
    inputs, _, _ = extract_inputs(facts)
    assert inputs == Inputs(fcf=100, cash=40, debt=70, shares=10)


def _usd(val, end="2025-12-31", start=None):
    return {"units": {"USD": [_fact(val, end, start)]}}


def _fy_shares(val):
    """A full-year weighted-average share count, as filed in a 10-K."""
    return {"units": {"shares": [_fact(val, "2025-12-31", "2025-01-01")]}}


BASE_GAAP = {
    "NetCashProvidedByUsedInOperatingActivities": _usd(120, start="2025-01-01"),
    "PaymentsToAcquirePropertyPlantAndEquipment": _usd(20, start="2025-01-01"),
    "CashAndCashEquivalentsAtCarryingValue": _usd(40),
}


def test_cash_includes_short_and_long_term_marketable_securities():
    gaap = BASE_GAAP | {"ShortTermInvestments": _usd(25), "MarketableSecuritiesNoncurrent": _usd(15)}
    facts = {"us-gaap": gaap, "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_fact(10, "2026-01-31")]}}}}
    assert extract_inputs(facts)[0].cash == 80


def test_debt_falls_back_to_lease_inclusive_tags_and_shares_prefer_diluted():
    # Coca-Cola style debt tags; Alphabet style shares (no dei cover-page count, diluted count in us-gaap).
    gaap = BASE_GAAP | {
        "LongTermDebtAndCapitalLeaseObligations": _usd(60),
        "LongTermDebtAndCapitalLeaseObligationsCurrent": _usd(5),
        "WeightedAverageNumberOfDilutedSharesOutstanding": _fy_shares(12),
    }
    inputs = extract_inputs({"us-gaap": gaap, "dei": {}})[0]
    assert (inputs.debt, inputs.shares) == (65, 12)


def _annual_usd(values):
    return {"units": {"USD": [_fact(v, f"{y}-12-31", f"{y}-01-01") for y, v in values.items()]}}


def _normalized_fcf(revenue, ocf, revenue_tag="Revenues"):
    gaap = {
        "NetCashProvidedByUsedInOperatingActivities": _annual_usd(ocf),
        "PaymentsToAcquirePropertyPlantAndEquipment": _annual_usd({y: 0 for y in ocf}),
        revenue_tag: _annual_usd(revenue),
    }
    shares = {"WeightedAverageNumberOfDilutedSharesOutstanding": _fy_shares(10)}
    return extract_inputs({"us-gaap": gaap | shares, "dei": {}})[0].fcf


def test_one_off_bad_year_is_smoothed_by_average_margin():
    # Margins 20%, 5%, 20% -> average 15% of latest revenue 100.
    assert _normalized_fcf({2023: 100, 2024: 100, 2025: 100}, {2023: 20, 2024: 5, 2025: 20}) == pytest.approx(15)


def test_growth_is_not_penalised_by_normalising():
    # Steady 20% margin on doubling revenue: normalized FCF equals the latest year, not the 3-year average.
    assert _normalized_fcf({2023: 50, 2024: 100, 2025: 200}, {2023: 10, 2024: 20, 2025: 40},
                           "RevenueFromContractWithCustomerExcludingAssessedTax") == pytest.approx(40)


def test_margins_falling_three_years_running_use_latest_year_not_average():
    # 30%, 25%, 20%: a trend (e.g. a capex build-out), not a one-off, so averaging would flatter it.
    assert _normalized_fcf({2023: 100, 2024: 100, 2025: 100}, {2023: 30, 2024: 25, 2025: 20}) == pytest.approx(20)


def _facts(extra_gaap=None, dei=None):
    gaap = BASE_GAAP | {"WeightedAverageNumberOfDilutedSharesOutstanding": _fy_shares(10)} | (extra_gaap or {})
    return {"us-gaap": gaap, "dei": dei or {}}


def test_fcf_deducts_stock_comp_and_adds_back_after_tax_interest():
    # OCF 120 - capex 20 - SBC 10 + interest 10 x (1 - 21% tax) = 97.9
    extra = {"ShareBasedCompensation": _usd(10, start="2025-01-01"), "InterestPaidNet": _usd(10, start="2025-01-01"),
             "LongTermDebt": _usd(200)}
    assert extract_inputs(_facts(extra))[0].fcf == pytest.approx(97.9)


def test_balance_sheet_is_read_at_one_date_using_the_newest_debt_tags():
    # Alphabet-like: LongTermDebt last filed at year end; later 10-Qs use noncurrent + current instead.
    q3 = "2026-09-30"
    extra = {
        "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [_fact(40, "2025-12-31"), _fact(55, q3)]}},
        "LongTermDebt": _usd(49),
        "LongTermDebtNoncurrent": _usd(125, q3),
        "LongTermDebtCurrent": _usd(1, q3),
    }
    inputs, _, notes = extract_inputs(_facts(extra))
    assert (inputs.cash, inputs.debt, notes["balance_date"]) == (55, 126, q3)


def test_bridge_includes_leases_minority_interest_and_equity_stakes():
    extra = {"LongTermDebt": _usd(50), "FinanceLeaseLiabilityNoncurrent": _usd(5), "MinorityInterest": _usd(3),
             "EquityMethodInvestments": _usd(20)}
    inputs = extract_inputs(_facts(extra))[0]
    assert (inputs.cash, inputs.debt) == (60, 58)


def test_shares_are_period_end_count_plus_dilution():
    extra = {"WeightedAverageNumberOfDilutedSharesOutstanding": _fy_shares(12),
             "WeightedAverageNumberOfSharesOutstandingBasic": _fy_shares(11)}
    dei = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [_fact(10, "2026-01-31")]}}}
    assert extract_inputs(_facts(extra, dei))[0].shares == 11


def test_foreign_filer_without_us_gaap_gets_a_readable_error():
    with pytest.raises(SystemExit, match="IFRS"):
        extract_inputs({"ifrs-full": {}, "dei": {}})


def test_api_returns_scenarios_and_readable_errors():
    from server import handle_query
    gaap = BASE_GAAP | {"WeightedAverageNumberOfDilutedSharesOutstanding": _fy_shares(10)}
    fake_fetch = lambda t: ("Test Co", {"us-gaap": gaap, "dei": {}})

    status, body = handle_query("ticker=tst&price=50&growth=0.05&discount=", fake_fetch)
    assert status == 200 and [s["label"] for s in body["scenarios"]] == ["Bear", "Base", "Bull"]
    assert body["scenarios"][1]["discount"] == 0.09  # blank field falls back to the default

    assert handle_query("price=50", fake_fetch) == (400, {"error": "Enter a ticker, such as AAPL."})
    status, body = handle_query("ticker=tst&price=50&discount=0.02", fake_fetch)  # discount below terminal
    assert status == 400 and "discount" in body["error"]


@pytest.mark.parametrize("query", ["price=0", "price=-5", "price=nan", "price=inf", "price=50&growth=nan",
                                   "price=50&shares=0", "price=50&shares=-1", "price=abc"])
def test_api_rejects_impossible_numbers(query):
    from server import handle_query
    status, body = handle_query("ticker=tst&" + query, lambda t: ("Test Co", _facts()))
    assert status == 400 and body["error"]


def test_api_reports_sec_outage_as_502():
    import requests
    from server import _cache, handle_query
    _cache.clear()

    def down(ticker):
        raise requests.ConnectionError("boom")
    assert handle_query("ticker=new&price=50", down)[0] == 502


def test_api_uses_live_price_when_none_is_typed():
    from server import handle_query
    live = lambda t: (123.0, "2026-12-17 21:00 UTC")
    status, body = handle_query("ticker=tst", lambda t: ("Test Co", _facts()), live)
    assert status == 200 and body["price"] == 123.0 and body["price_note"] == "live, 2026-12-17 21:00 UTC"
    status, body = handle_query("ticker=tst&price=50", lambda t: ("Test Co", _facts()), live)
    assert body["price"] == 50 and body["price_note"] == "entered by you"


def _quote(price=328.73, currency="USD"):
    return {"chart": {"result": [{"meta": {"currency": currency, "regularMarketPrice": price,
                                           "regularMarketTime": 1797541201}}]}}


def test_parse_quote_reads_price_and_time():
    from price import parse_quote
    assert parse_quote(_quote()) == (328.73, "2026-12-17 21:00 UTC")


@pytest.mark.parametrize("body", [{"chart": {"result": None, "error": {"code": "Not Found"}}}, _quote(currency="EUR")])
def test_parse_quote_rejects_unknown_ticker_and_non_usd(body):
    from price import parse_quote
    with pytest.raises(SystemExit, match="type"):
        parse_quote(body)


def test_missing_share_count_stops_with_a_clear_error():
    with pytest.raises(SystemExit, match="--shares"):
        extract_inputs({"us-gaap": BASE_GAAP, "dei": {}})


def _prices_from_returns(returns, start=100.0):
    prices, p = {0: start}, start
    for t, r in enumerate(returns, start=1):
        p *= 1 + r
        prices[t] = p
    return prices


def test_beta_is_slope_of_stock_returns_on_market_returns_then_blume_adjusted():
    from wacc import beta
    market_r = [0.01, -0.02, 0.03, 0.005, -0.01, 0.02]
    market = _prices_from_returns(market_r)
    double = _prices_from_returns([2 * r for r in market_r])
    assert beta(market, market) == pytest.approx(1.0)
    assert beta(double, market) == pytest.approx(0.67 * 2 + 0.33)  # raw 2.0, pulled toward 1
    # Only weeks present in both series count.
    assert beta(double | {99: 1.0}, market) == pytest.approx(0.67 * 2 + 0.33)


def test_wacc_blends_cost_of_equity_and_after_tax_cost_of_debt():
    from wacc import wacc
    # rf 4%, beta 1 -> equity 4% + 5% = 9%; debt 4% + 1.5% = 5.5% pre-tax, 4.345% after 21% tax.
    rate, parts = wacc(risk_free=0.04, beta=1.0, equity_value=900, debt=100)
    assert rate == pytest.approx(0.9 * 0.09 + 0.1 * 0.04345)
    assert parts["cost_of_equity"] == pytest.approx(0.09) and parts["equity_weight"] == pytest.approx(0.9)


def test_parse_treasury_csv_takes_newest_10_year_yield():
    from price import parse_treasury_csv
    text = 'Date,"1 Mo","10 Yr","30 Yr"\n12/17/2026,4.31,4.99,5.38\n12/16/2026,4.30,4.90,5.30\n'
    assert parse_treasury_csv(text) == (pytest.approx(0.0499), "2026-12-17")
    assert parse_treasury_csv('Date,"10 Yr"\n') is None  # empty file in early January


def test_api_estimates_wacc_from_market_data_unless_discount_is_given(monkeypatch):
    import server
    monkeypatch.setattr(server, "market_wide", lambda: {"risk_free": 0.04, "rf_date": "2026-12-17"})
    monkeypatch.setattr(server, "market_inputs", lambda t, wide: {**wide, "beta": 1.2})
    fetch = lambda t: ("Test Co", _facts())
    # No debt in _facts(), so WACC = cost of equity = 4% + 1.2 x 5% = 10%.
    status, body = server.handle_query("ticker=tst&price=50", fetch)
    assert body["scenarios"][1]["discount"] == pytest.approx(0.10) and body["discount_note"] == "auto: CAPM"
    status, body = server.handle_query("ticker=tst&price=50&discount=0.07", fetch)
    assert body["scenarios"][1]["discount"] == 0.07 and body["discount_note"] == "set by you"


def test_api_falls_back_to_9_percent_when_market_data_is_unavailable():
    from server import handle_query
    status, body = handle_query("ticker=tst&price=50", lambda t: ("Test Co", _facts()))
    assert body["scenarios"][1]["discount"] == 0.09 and "unavailable" in body["discount_note"]


def test_html_to_text_skips_hidden_xbrl_and_keeps_table_cells_apart():
    from filing import html_to_text
    html = ('<html><body><div style="display:none"><ix:header><ix:hidden>9999 secret fact</ix:hidden></ix:header></div>'
            '<p>Risk&#160;Factors</p><table><tr><td>Net sales</td><td></td><td>$</td><td>478,834</td></tr></table>'
            '<p>Next   paragraph</p></body></html>')
    text = html_to_text(html)
    assert "secret" not in text
    assert "Risk Factors" in text and "Net sales | $ | 478,834" in text and "Next paragraph" in text


def test_ask_sends_cached_cited_filing_and_returns_quotes():
    from types import SimpleNamespace as NS
    from filing import ask
    sent = {}

    class FakeMessages:
        def create(self, **kw):
            sent.update(kw)
            cite = NS(cited_text=" Total net sales | $ | 478,834 ")
            return NS(stop_reason="end_turn",
                      content=[NS(type="thinking"), NS(type="text", text="Net sales were $478.8B.", citations=[cite]),
                               NS(type="text", text=" Up 15%.", citations=None)],
                      usage=NS(input_tokens=20, cache_read_input_tokens=60000, cache_creation_input_tokens=None))

    client = NS(beta=NS(messages=FakeMessages()))
    result = ask({"name": "APPLE INC", "filed": "2026-11-03", "text": "filing text"}, "Revenue?", client)
    doc, question = sent["messages"][0]["content"]
    assert doc["citations"] == {"enabled": True} and doc["cache_control"] == {"type": "ephemeral"}
    assert doc["source"]["data"] == "filing text" and question["text"] == "Revenue?"
    assert result["parts"] == [{"text": "Net sales were $478.8B.", "quotes": ["Total net sales | $ | 478,834"]},
                               {"text": " Up 15%.", "quotes": []}]
    assert result["usage"] == {"input": 20, "cache_read": 60000, "cache_write": 0}


def _ask_api(ticker, q, fetch, answer, **more):
    import json, server
    return server.handle_ask(json.dumps({"ticker": ticker, "q": q, **more}).encode(), "application/json", fetch, answer)


def test_api_ask_passes_on_the_usable_part_of_the_conversation():
    import server
    server._filings.clear()
    fetch = lambda t: {"name": "Test Co", "filed": "2026-11-03", "url": "u", "text": "t"}
    got = []
    answer = lambda f, q, history: got.append(history) or {"parts": []}
    turns = [{"q": f"q{i}", "a": f"a{i}"} for i in range(9)]
    assert _ask_api("brk.b", "x", fetch, answer, history=[*turns, {"q": "blank", "a": " "}, "junk", {"q": 5}])[0] == 200
    assert got == [turns[-6:]] and list(server._filings) == ["BRK-B"]
    assert _ask_api("tst", "x", fetch, answer, history="junk")[0] == 200 and got[1] == []
    assert server.handle_ask(b'{"ticker":"TST","q":"x"}', "text/plain", fetch, answer)[0] == 415  # another site's page
    assert server.handle_ask(b"[]", "application/json", fetch, answer)[0] == 400
    assert server.handle_ask(b"{", "application/json", fetch, answer)[0] == 400 and len(got) == 2


def test_follow_ups_send_the_conversation_after_the_filing(monkeypatch):
    from types import SimpleNamespace as NS
    import filing
    f, history = {"name": "X", "filed": "2026-11-03", "text": "filing text"}, [{"q": "Revenue?", "a": "$5B"}]
    sent = []
    usage = NS(input_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0, prompt_token_count=1, cached_content_token_count=0)
    reply = NS(stop_reason="end_turn", content=[], usage=usage, usage_metadata=usage, text='{"parts": []}')
    create = lambda **kw: sent.append(kw) or reply
    claude, gemini = NS(beta=NS(messages=NS(create=create))), NS(models=NS(generate_content=create))
    monkeypatch.setenv("LLM_PROVIDER", "claude")
    filing.ask(f, "And before?", claude, history)
    m = sent[0]["messages"]
    assert [x["role"] for x in m] == ["user", "assistant", "user"] and sent[0]["system"] == filing.SYSTEM
    assert m[0]["content"][0]["type"] == "document" and m[0]["content"][1]["text"] == "Revenue?"
    assert m[1]["content"][0]["text"] == "$5B" and m[2]["content"][0]["text"] == "And before?"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    filing.ask(f, "And before?", gemini, history)
    c = sent[1]["contents"]
    assert [x["role"] for x in c] == ["user", "model", "user"] and "filing text" in c[0]["parts"][0]["text"]
    assert c[2]["parts"] == [{"text": "And before?"}] and filing.FOLLOW_UP in sent[1]["config"]["system_instruction"]
    filing.ask(f, "Revenue?", gemini)  # a first question is asked as the evals measured it
    assert filing.FOLLOW_UP not in sent[2]["config"]["system_instruction"] and len(sent[2]["contents"]) == 1


def test_api_ask_caches_the_filing_and_explains_missing_credentials():
    import server
    server._filings.clear()
    calls = []
    fetch = lambda t: calls.append(t) or {"name": "Test Co", "filed": "2026-11-03", "url": "u", "text": "t"}
    answer = lambda f, q, history: {"parts": [{"text": f"re: {q}", "quotes": []}], "usage": {}}
    status, body = _ask_api("tst", "Revenue?", fetch, answer)
    assert status == 200 and body["parts"][0]["text"] == "re: Revenue?" and body["filed"] == "2026-11-03"
    _ask_api("TST", "again", fetch, answer)
    assert calls == ["TST"]  # second question reuses the downloaded filing
    assert _ask_api("tst", "", fetch, answer)[0] == 400

    def no_creds(f, q, history):
        raise TypeError("Could not resolve authentication method. Expected one of api_key...")
    status, body = _ask_api("tst", "x", fetch, no_creds)
    assert status == 503 and "ANTHROPIC_API_KEY" in body["error"]


def _period_fact(start, end, val, form="10-Q"):
    return {"start": start, "end": end, "val": val, "form": form}


def test_periods_derive_quarters_from_year_to_date_figures_and_sum_ttm():
    from stock import periods
    # Cash-flow statements in 10-Qs are year-to-date only (3, 6, 9 months); the 10-K gives the full year.
    facts = [_period_fact("2024-01-01", "2024-03-31", 10), _period_fact("2024-01-01", "2024-06-30", 30),
             _period_fact("2024-01-01", "2024-09-30", 60), _period_fact("2024-01-01", "2024-12-31", 100, "10-K"),
             _period_fact("2025-01-01", "2025-03-31", 15)]
    p = periods(facts)
    assert p["quarterly"] == {"2024-03-31": 10, "2024-06-30": 20, "2024-09-30": 30, "2024-12-31": 40,
                              "2025-03-31": 15}
    assert p["annual"] == {"2024-12-31": 100}
    assert p["ttm"] == {"2024-12-31": 100, "2025-03-31": 105}


def test_periods_for_averages_take_the_annual_figure_for_q4_and_latest_quarter_as_ttm():
    from stock import periods
    facts = [_period_fact("2024-01-01", "2024-03-31", 100), _period_fact("2024-04-01", "2024-06-30", 98),
             _period_fact("2024-07-01", "2024-09-30", 96), _period_fact("2024-01-01", "2024-12-31", 97, "10-K")]
    p = periods(facts, average=True)
    assert p["quarterly"]["2024-12-31"] == 97 and p["ttm"] == {"2024-12-31": 97}


def test_summary_ratios_from_ttm_figures():
    from stock import summary
    ttm = {"revenue": 400.0, "net_income": 40.0, "operating_income": 60.0, "ebitda": 80.0, "eps": 4.0,
           "fcf": 50.0, "sbc": 10.0, "dps": 1.0, "dividends_paid": 10.0}
    s = summary(price=80.0, shares=10.0, ttm=ttm, cash=100.0, debt=300.0, equity=200.0,
                growth={"revenue": 0.1, "net_income": None})
    assert s["market_cap"] == 800 and s["pe"] == 20 and s["ps"] == 2 and s["pb"] == 4
    assert s["ev_ebitda"] == pytest.approx((800 + 300 - 100) / 80)
    assert s["fcf_yield"] == pytest.approx(50 / 800) and s["fcf_after_sbc_yield"] == pytest.approx(40 / 800)
    assert s["operating_margin"] == pytest.approx(0.15) and s["net_margin"] == pytest.approx(0.10)
    assert s["dividend_yield"] == pytest.approx(1 / 80) and s["payout"] == pytest.approx(0.25)
    assert s["net_cash"] == -200 and s["revenue_growth"] == 0.1 and s["earnings_growth"] is None
    assert summary(price=80.0, shares=10.0, ttm={}, cash=0, debt=0, equity=0, growth={})["pe"] is None


def test_api_stock_returns_ratios_series_and_prices():
    import server
    server._cache.clear()
    status, body = server.handle_stock("ticker=tst", lambda t: ("Test Co", _facts()),
                                       lambda t: (50.0, "2026-12-18 14:00 UTC"), lambda t: {"2026-12-11": 49.0})
    assert status == 200, body
    assert body["summary"]["market_cap"] == 50.0 * body["shares"] and body["closes"] == {"2026-12-11": 49.0}
    assert body["series"]["fcf"]["annual"] == {"2025-12-31": 100} and body["price_note"].startswith("live")
    assert server.handle_stock("ticker=")[0] == 400


def test_brief_splits_the_answer_into_sections_and_keeps_each_quote_with_its_section():
    from filing import brief
    parts = [{"text": "## Overview\nAn ad business. ", "quotes": []},
             {"text": "Search is most of revenue.", "quotes": ["Google Search & other | 56%"]},
             {"text": "\n\n## Bull case\nCloud is growing", "quotes": ["Cloud revenue increased 34%"]},
             {"text": ".\n\n## Bear case\nCapex is rising.", "quotes": ["capital expenditures of $91.4 billion"]}]
    b = brief({"name": "X"}, answer=lambda f, q: {"parts": parts, "usage": {}})
    assert [p["text"] for p in b["overview"]] == ["An ad business. ", "Search is most of revenue."]
    assert b["overview"][1]["quotes"] == ["Google Search & other | 56%"]
    assert b["bull"] == [{"text": "Cloud is growing", "quotes": ["Cloud revenue increased 34%"]},
                         {"text": ".", "quotes": []}]
    assert b["bear"] == [{"text": "Capex is rising.", "quotes": ["capital expenditures of $91.4 billion"]}]
    assert b["provider"] == "claude"


def _brief_setup(tmp_path, filed="2026-11-03"):
    """A server with nothing in memory and a company whose latest 10-K was filed on `filed`."""
    import server
    server._filings.clear(); server._briefs.clear(); server._submissions.clear()
    recent = {"form": ["10-K"], "filingDate": [filed], "accessionNumber": [filed], "primaryDocument": ["k.htm"]}
    subs = lambda t: ("Test Co", 7, recent)
    fetch = lambda t: {**server.find_10k("Test Co", 7, recent), "text": "t"}
    return lambda write, ticker="tst", version="v1", subs=subs, fetch=fetch: server.handle_brief(
        f"ticker={ticker}", fetch, write, subs, lambda: version, tmp_path)


def _brief_writer(log, text="An ad business.", bear="Risk."):
    part = lambda t: [{"text": t, "quotes": []}] if t else []
    return lambda f: log.append(f["filed"]) or {"overview": part(text), "bull": part("Growth."), "bear": part(bear),
                                                "provider": "gemini"}


def _no_credentials(f):
    raise TypeError("Could not resolve authentication method.")


def test_api_brief_writes_once_per_ticker_and_explains_missing_credentials(tmp_path):
    import server
    log, get = [], _brief_setup(tmp_path)
    status, body = get(_brief_writer(log))
    assert status == 200 and body["overview"][0]["text"] == "An ad business." and body["filed"] == "2026-11-03"
    get(_brief_writer(log), ticker="TST")
    assert log == ["2026-11-03"]
    status, body = get(_no_credentials, ticker="new")
    assert status == 503 and "ANTHROPIC_API_KEY" in body["error"] and "NEW" not in server._briefs


def test_saved_brief_survives_a_restart_without_downloading_the_10k(tmp_path):
    log, get = [], _brief_setup(tmp_path)
    first = get(_brief_writer(log))[1]

    def no_download(t):
        raise AssertionError("the 10-K was downloaded")
    assert _brief_setup(tmp_path)(_no_credentials, fetch=no_download) == (200, first) and "note" not in first
    assert not list(tmp_path.glob("*.tmp"))


def test_brief_is_rewritten_for_a_new_10k_or_a_new_model_or_prompt(tmp_path):
    log = []
    _brief_setup(tmp_path)(_brief_writer(log))
    _brief_setup(tmp_path)(_brief_writer(log), version="v2")
    status, body = _brief_setup(tmp_path, filed="2027-11-03")(_brief_writer(log), version="v2")
    assert log == ["2026-11-03", "2026-11-03", "2027-11-03"] and body["filed"] == "2027-11-03"


def test_new_10k_replaces_the_filing_text_already_in_memory(tmp_path):
    import server
    log, get = [], _brief_setup(tmp_path, filed="2027-11-03")
    server._filings["TST"] = {"name": "Test Co", "filed": "2026-11-03", "url": "old", "text": "t"}
    assert get(_brief_writer(log))[1]["filed"] == "2027-11-03"


def test_saved_brief_is_shown_with_a_note_when_a_new_one_cant_be_written(tmp_path):
    _brief_setup(tmp_path)(_brief_writer([]))
    status, body = _brief_setup(tmp_path, filed="2027-11-03")(_no_credentials)
    assert status == 200 and body["filed"] == "2026-11-03" and "No AI API key" in body["note"]

    def down(t):
        raise requests.ConnectionError("down")
    status, body = _brief_setup(tmp_path)(_no_credentials, subs=down)
    assert status == 200 and "SEC EDGAR" in body["note"]
    log = []  # the note isn't saved, and the next visit tries again
    assert "note" not in _brief_setup(tmp_path, filed="2027-11-03")(_brief_writer(log))[1] and log == ["2027-11-03"]


def test_ai_timeout_or_garbled_answer_is_a_readable_error_and_keeps_the_saved_brief(tmp_path):
    import json
    import httpx2

    def fail(e):
        def write(f):
            raise e
        return write
    for e in (httpx2.ReadTimeout("slow"), json.JSONDecodeError("bad", "", 0)):
        status, body = _brief_setup(tmp_path / "none")(fail(e))
        assert status == 502 and "AI" in body["error"]
    _brief_setup(tmp_path)(_brief_writer([]))
    status, body = _brief_setup(tmp_path)(fail(httpx2.ReadTimeout("slow")), version="v2")
    assert status == 200 and "AI" in body["note"]


def test_brief_with_a_missing_section_isnt_saved(tmp_path):
    log = []
    assert _brief_setup(tmp_path)(_brief_writer(log, bear=""))[0] == 200
    _brief_setup(tmp_path)(_brief_writer(log))
    assert len(log) == 2


def test_damaged_brief_file_is_written_again(tmp_path):
    import overviews
    log = []
    for bad in ("{half", "[]", '{"version": "v1", "body": {"url": "u"}}'):
        (tmp_path / "10k-TST.json").write_text(bad)
        assert _brief_setup(tmp_path)(_brief_writer(log))[0] == 200
    assert len(log) == 3 and overviews.load("TST", tmp_path)["version"] == "v1"


def test_brief_still_shows_when_the_disk_cant_be_written(tmp_path):
    log, blocked = [], tmp_path / "file"
    blocked.write_text("a file where the folder should be")
    get = _brief_setup(blocked)
    assert get(_brief_writer(log))[0] == 200 and get(_brief_writer(log))[0] == 200 and len(log) == 1


def test_brief_refuses_a_ticker_that_could_leave_the_folder(tmp_path):
    assert _brief_setup(tmp_path)(_brief_writer([]), ticker="../../x")[0] == 400


def test_brief_version_changes_with_the_model_and_the_prompt(monkeypatch):
    import filing
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    seen = {filing.brief_version()}
    monkeypatch.setattr(filing, "GEMINI_MODEL", "other"); seen.add(filing.brief_version())
    monkeypatch.setattr(filing, "SYSTEM", "other"); seen.add(filing.brief_version())
    monkeypatch.setenv("LLM_PROVIDER", "claude"); seen.add(filing.brief_version())
    assert len(seen) == 4


def test_quote_check_keeps_only_passages_really_in_the_filing():
    from filing import verified_quotes
    text = "Total net sales | $ | 478,834 | 15 | %\n\nThe Company's  \u201cServices\u201d net sales increased 14%."
    quotes = ["Total net sales $ 478,834",            # table pipes and spacing differ: still found
              "the company's \"services\" net sales increased 14%",  # case and quote marks differ: still found
              "Net sales tripled in China.",           # not in the filing: dropped
              "sales"]                                 # too short to prove anything: dropped
    assert verified_quotes(quotes, text) == quotes[:2]


def test_gemini_answer_is_parsed_and_unfounded_quotes_are_dropped(monkeypatch):
    import json
    from types import SimpleNamespace as NS
    from filing import ask
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    sent = {}

    class FakeModels:
        def generate_content(self, **kw):
            sent.update(kw)
            body = {"parts": [{"text": "Net sales were $478.8B.", "quotes": ["Total net sales | $ | 478,834", "Made-up line here"]}]}
            return NS(text=json.dumps(body), usage_metadata=NS(prompt_token_count=60000, cached_content_token_count=None))

    filing = {"name": "APPLE INC", "filed": "2026-11-03", "text": "Total net sales | $ | 478,834"}
    result = ask(filing, "Revenue?", NS(models=FakeModels()))
    assert result["parts"] == [{"text": "Net sales were $478.8B.", "quotes": ["Total net sales | $ | 478,834"],
                                "dropped": ["Made-up line here"]}]
    [turn] = sent["contents"]
    assert "478,834" in turn["parts"][0]["text"] and turn["parts"][1]["text"] == "Revenue?"
    assert result["usage"]["input"] == 60000 and result["provider"] == "gemini"


def test_provider_defaults_to_gemini_only_when_it_is_the_one_key_set(monkeypatch):
    from filing import provider
    for k in ("LLM_PROVIDER", "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert provider() == "claude"
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    assert provider() == "gemini"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert provider() == "claude"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert provider() == "gemini"


def test_api_explains_a_used_up_gemini_free_tier():
    import server
    from google.genai import errors
    server._filings.clear()
    fetch = lambda t: {"name": "Test Co", "filed": "2026-11-03", "url": "u", "text": "t"}

    def limited(f, q, history):
        raise errors.ClientError(429, {"error": {"code": 429, "message": "Resource exhausted", "status": "RESOURCE_EXHAUSTED"}})
    status, body = _ask_api("tst", "x", fetch, limited)
    assert status == 429 and "free-tier limit" in body["error"]


def test_api_says_how_long_a_per_minute_gemini_limit_lasts():
    import server
    from google.genai import errors
    server._filings.clear()
    fetch = lambda t: {"name": "Test Co", "filed": "2026-11-03", "url": "u", "text": "t"}

    def refused(quota, delay):
        def answer(f, q, history):
            raise errors.ClientError(429, {"error": {"code": 429, "message": "Quota", "status": "RESOURCE_EXHAUSTED", "details": [
                {"@type": "Help"}, {"@type": "QuotaFailure", "violations": [{"quotaId": quota}]}, {"@type": "RetryInfo", "retryDelay": delay}]}})
        return _ask_api("tst", "x", fetch, answer)
    status, body = refused("GenerateContentInputTokensPerModelPerMinute-FreeTier", "39.2s")
    assert status == 429 and body["retry_after"] == 41
    assert "retry_after" not in refused("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "39s")[1]
    assert "retry_after" not in refused("PerMinute", "soon")[1]


def test_insights_page_is_served_and_links_to_analysis():
    import threading, urllib.request
    from http.server import ThreadingHTTPServer
    import server
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        page = urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_port}/insights").read().decode()
    finally:
        httpd.shutdown()
    assert '"/themes.json"' in page and '"/stock?ticker="' in page


def test_periods_handle_52_53_week_years_with_a_16_week_quarter():
    from stock import periods
    # Costco/PepsiCo style: three 12-week quarters (83 days) and one 16-week quarter (112 days).
    facts = [_period_fact("2025-09-01", "2025-11-23", 10), _period_fact("2025-09-01", "2026-02-15", 20),
             _period_fact("2025-09-01", "2026-05-10", 30), _period_fact("2025-09-01", "2026-08-30", 45, "10-K"),
             _period_fact("2026-08-31", "2026-11-22", 12)]
    p = periods(facts)
    assert p["quarterly"]["2026-08-30"] == 15  # the 16-week quarter, derived from full year minus 9 months
    assert p["ttm"] == {"2026-08-30": 45, "2026-11-22": 47}


def test_capex_falls_back_to_the_other_property_tag():
    from stock import series
    capex = {"units": {"USD": [_period_fact("2025-01-01", "2025-12-31", 7, "10-K")]}}
    s = series({"us-gaap": {"NetIncomeLoss": {"units": {"USD": []}},
                            "PaymentsToAcquireOtherPropertyPlantAndEquipment": capex}})
    assert s["capex"]["annual"] == {"2025-12-31": 7}


def test_stock_page_ignores_a_stale_cover_page_share_count():
    import server
    server._cache.clear()
    stale = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": "2010-01-27", "val": 1.0}]}}}
    status, body = server.handle_stock("ticker=tst", lambda t: ("Test Co", _facts(dei=stale)),
                                       lambda t: (50.0, "now"), lambda t: {})
    assert status == 200 and body["shares"] != 1.0


def _filings(*rows):
    """A submissions 'recent' table from (form, items, event date, acceptance time in UTC) rows."""
    return {"form": [r[0] for r in rows], "items": [r[1] for r in rows], "reportDate": [r[2] for r in rows],
            "acceptanceDateTime": [r[3] for r in rows], "filingDate": [r[3][:10] for r in rows]}


def test_report_dates_come_from_same_day_results_8ks_with_new_york_session():
    from earnings import report_dates
    recent = _filings(
        ("8-K", "2.02,9.01", "2026-11-02", "2026-11-02T21:30:05.000Z"),  # 4:30pm New York (EST): after close
        ("10-Q", "", "2026-09-27", "2026-10-31T12:00:00.000Z"),
        ("8-K", "2.02", "2026-06-16", "2026-06-23T20:24:00.000Z"),       # filed a week after the event: not a release
        ("8-K", "5.02", "2026-07-20", "2026-07-20T12:00:00.000Z"),       # not results
        ("8-K", "2.02,9.01", "2026-07-14", "2026-07-14T10:30:00.000Z"),  # 6:30am New York (EDT): before open
        ("8-K", "2.02", "2026-04-14", "2026-04-14T15:00:00.000Z"),       # 11am: during market
        ("8-K", "2.02", "2026-01-29", "2026-01-30T01:10:00.000Z"),       # 8:10pm New York, still the 29th there
        ("8-K", "2.02,9.01", "2025-10-08", "2025-10-07T21:00:00.000Z"),  # PepsiCo: filed the evening before a morning release
        ("8-K", "1.01,2.02", "2025-07-19", "2025-07-21T20:10:00.000Z"))  # Meta: results with a deal dated 2 days earlier
    assert report_dates(recent) == [
        {"date": "2026-11-02", "time": "after close"}, {"date": "2026-07-14", "time": "before open"},
        {"date": "2026-04-14", "time": "during market"}, {"date": "2026-01-29", "time": "after close"},
        {"date": "2025-10-08", "time": "before open"}, {"date": "2025-07-21", "time": "after close"}]


def test_next_report_is_52_weeks_after_the_release_a_year_earlier():
    from earnings import next_report
    reports = [{"date": d, "time": "before open"} for d in ("2026-10-13", "2026-07-14", "2026-04-14", "2026-01-13")]
    assert next_report(reports) == {"date": "2027-01-12", "time": "before open", "estimated": True}
    reports[3]["time"] = "after close"  # one odd release a year ago: the usual session wins
    assert next_report(reports)["time"] == "before open"
    assert next_report([{"date": "2026-10-13", "time": "after close"}])["date"] == "2027-01-12"  # no year of history: +13 weeks
    assert next_report([]) is None


def test_reported_results_pair_each_release_with_its_quarter():
    from earnings import with_results
    s = {"revenue": {"quarterly": {"2025-09-30": 100.0, "2026-06-30": 110.0, "2026-09-30": 120.0}},
         "eps": {"quarterly": {"2025-09-30": -0.5, "2026-09-30": 1.0}}}
    out = with_results([{"date": "2026-10-28", "time": "after close"}, {"date": "2027-01-27", "time": "after close"}], s)
    assert out[0] == {"date": "2026-10-28", "time": "after close", "quarter_end": "2026-09-30",
                      "revenue": 120.0, "revenue_yoy": pytest.approx(0.2), "eps": 1.0, "eps_yoy": None}  # from a loss
    assert out[1]["quarter_end"] is None  # quarterly report not filed yet
    # AbbVie/Goldman: an early update 5 days after the quarter ends isn't the results release; nor is a second filing.
    early = [{"date": "2026-10-28", "time": "before open"}, {"date": "2026-10-15", "time": "before open"},
             {"date": "2026-10-05", "time": "after close"}]
    assert [r["date"] for r in with_results(early, s)] == ["2026-10-15"]


def test_a_lopsided_eps_swing_shows_the_year_before_and_links_the_report():
    from earnings import lopsided, report_url, with_results
    assert lopsided(0.06, -0.96) and lopsided(-0.04, 3.9)  # Johnson & Johnson, Starbucks
    assert lopsided(0.12, -0.6) and not lopsided(-0.2, -0.6)  # UnitedHealth: sales rose; then sales falling too
    assert lopsided(0.26, 2.65) and not lopsided(0.33, 1.11)  # Meta after a tax charge; ExxonMobil on oil prices
    assert not lopsided(0.06, -0.3) and not lopsided(1.0, 1.5) and not lopsided(0.06, None)  # sales doubled too; from a loss
    s = {"revenue": {"quarterly": {"2025-09-28": 100.0, "2026-09-27": 106.0}},
         "eps": {"quarterly": {"2025-09-28": 2.12, "2026-09-27": 0.09}}}
    release = [{"date": "2026-10-13", "time": "before open"}]
    assert with_results(release, s)[0]["eps_year_earlier"] == 2.12
    s["eps"]["quarterly"]["2026-09-27"] = 2.3
    assert "eps_year_earlier" not in with_results(release, s)[0]
    recent = {"form": ["8-K", "10-Q", "10-Q"], "reportDate": ["2026-10-13", "2026-09-30", "2026-06-28"],
              "accessionNumber": ["1-1-1", "0000200406-26-000197", "2-2-2"], "primaryDocument": ["a.htm", "q3.htm", "q2.htm"]}
    assert report_url(200406, recent, "2026-09-27") == "https://www.sec.gov/Archives/edgar/data/200406/000020040626000197/q3.htm"
    assert report_url(200406, recent, "2025-09-28") is None

    import server
    from unittest.mock import patch
    server._cache.clear(); server._submissions.clear()
    recent |= {"items": ["2.02", "", ""], "acceptanceDateTime": ["2026-10-13T10:30:00.000Z"] * 3}
    s["eps"]["quarterly"]["2026-09-27"] = 0.09
    with patch.object(server, "series", lambda facts: s):
        status, body = server.handle_earnings("ticker=tst", lambda t: ("Test Co", 200406, recent), lambda t: ("Test Co", {}), lambda: ({}, ""))
    assert status == 200 and body["reports"][0]["eps_year_earlier"] == 2.12 and body["reports"][0]["url"].endswith("/q3.htm")
    server._cache.clear(); server._submissions.clear()


def test_api_earnings_returns_history_and_next_date():
    import server
    server._cache.clear(); server._submissions.clear()
    recent = _filings(("8-K", "2.02", "2026-01-29", "2026-01-29T21:30:00.000Z"))
    status, body = server.handle_earnings("ticker=tst", lambda t: ("Test Co", 1, recent), lambda t: ("Test Co", _facts()))
    assert status == 200, body
    assert body["name"] == "Test Co" and body["reports"][0]["date"] == "2026-01-29" and body["next"]["estimated"]
    assert server.handle_earnings("ticker=")[0] == 400


def test_finnhub_calendar_keeps_each_companys_soonest_release():
    from earnings import parse_calendar
    body = {"earningsCalendar": [
        {"symbol": "JPM", "date": "2027-04-13", "hour": "bmo"},
        {"symbol": "JPM", "date": "2027-01-13", "hour": "bmo", "epsEstimate": 5.1, "revenueEstimate": 4.6e10},
        {"symbol": "AAPL", "date": "2027-01-28", "hour": "amc"}]}
    cal = parse_calendar(body)
    assert cal["JPM"]["date"] == "2027-01-13" and cal["AAPL"]["hour"] == "amc"


def test_api_earnings_prefers_finnhub_dates_and_falls_back_to_the_estimate():
    import server
    recent = _filings(("8-K", "2.02", "2026-10-13", "2026-10-13T10:30:00.000Z"))
    subs, facts = (lambda t: ("Test Co", 1, recent)), (lambda t: ("Test Co", _facts()))

    def run(calendar):
        server._cache.clear(); server._submissions.clear()
        return server.handle_earnings("ticker=tst", subs, facts, calendar)[1]

    body = run(lambda: ({"TST": {"date": "2027-01-14", "hour": "amc", "epsEstimate": 5.1, "revenueEstimate": None}}, "Finnhub"))
    assert body["next"] == {"date": "2027-01-14", "time": "before open", "estimated": False, "source": "Finnhub",
                            "eps_estimate": 5.1, "revenue_estimate": None}  # the company's filed habit beats Finnhub's hour
    assert body["calendar_note"] == "Finnhub"
    # Exactly one day before the 52-week estimate (2027-01-12) is Finnhub's own projection, off by one in testing:
    # keep the estimate, but take the analysts' forecast.
    body = run(lambda: ({"TST": {"date": "2027-01-11", "hour": "bmo", "epsEstimate": 5.1, "revenueEstimate": 4e10}}, "Finnhub"))
    assert body["next"] == {"date": "2027-01-12", "time": "before open", "estimated": True,
                            "eps_estimate": 5.1, "revenue_estimate": 4e10}
    assert run(lambda: ({}, "no key"))["next"]["estimated"] is True
    # A Finnhub entry for the release already reported isn't the next one.
    assert run(lambda: ({"TST": {"date": "2026-10-13", "hour": "bmo"}}, "Finnhub"))["next"]["estimated"] is True


def test_finnhub_key_goes_in_a_header_not_the_url(monkeypatch):
    import earnings
    sent = {}

    class Response:
        def raise_for_status(self): pass
        def json(self): return {"earningsCalendar": []}

    def fake_get(url, params, headers, timeout):
        sent.update(url=url, params=params, headers=headers)
        return Response()
    monkeypatch.setattr(earnings.requests, "get", fake_get)
    earnings.fetch_calendar("2026-12-19", "2027-03-29", "secret")
    assert sent["headers"] == {"X-Finnhub-Token": "secret"} and "secret" not in str(sent["params"]) + sent["url"]


def test_finnhub_fetch_splits_ranges_that_hit_the_row_cap(monkeypatch):
    import earnings
    asked = []

    def fake_page(start, end, key):  # like Finnhub: over the cap, only the latest rows come back
        asked.append((start, end))
        days = _days_between(start, end)
        rows = [{"symbol": f"S{d}", "date": d} for d in days]
        return rows if len(days) <= 2 else rows[-2:]
    monkeypatch.setattr(earnings, "_page", fake_page)
    monkeypatch.setattr(earnings, "ROW_CAP", 2)
    cal = earnings.fetch_calendar("2027-01-11", "2027-01-15", "k")
    assert sorted(e["date"] for e in cal.values()) == ["2027-01-11", "2027-01-12", "2027-01-13", "2027-01-14", "2027-01-15"]


def _days_between(start, end):
    from datetime import date, timedelta
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


def test_finnhub_calendar_is_fetched_once_however_many_requests_arrive(monkeypatch):
    import threading, time as t
    import requests as rq
    import server
    calls = []

    def slow_fetch(start, end, key):
        calls.append(1); t.sleep(0.2); return {"JPM": {"date": "2027-01-14"}}
    monkeypatch.setenv("FINNHUB_API_KEY", "k")
    monkeypatch.setattr(server, "fetch_calendar", slow_fetch)
    server._calendar.clear()
    threads = [threading.Thread(target=server.upcoming) for _ in range(6)]
    [th.start() for th in threads]; [th.join() for th in threads]
    assert len(calls) == 1 and server.upcoming()[1] == "Finnhub"

    # A failure is remembered briefly, so a busy page doesn't retry into the rate limit on every request.
    def limited(start, end, key):
        calls.append(1); raise rq.HTTPError(response=type("R", (), {"status_code": 429})())
    monkeypatch.setattr(server, "fetch_calendar", limited)
    server._calendar.clear(); calls.clear()
    assert server.upcoming() == ({}, "Finnhub rate limit reached") and server.upcoming()[1] == "Finnhub rate limit reached"
    assert len(calls) == 1


def test_eval_grader_finds_a_figure_in_any_common_unit():
    from eval_quotes import declined, matches_figure
    truth = 391_035_000_000.0
    assert matches_figure("Total net sales were $391,035 million.", truth)
    assert matches_figure("Net sales reached $391.0 billion in fiscal 2026.", truth)
    assert matches_figure("Total net sales | 391,035 | 383,285", truth)  # a bare table figure, in millions
    assert matches_figure("cash used in operating activities of $(42,012) million", -42_012e6)
    assert not matches_figure("Net sales were $383,285 million.", truth)  # last year's figure
    assert not matches_figure("Net sales rose 2% in 2026.", truth)


def test_eval_grader_recognises_a_declined_answer():
    from eval_quotes import declined
    assert declined("The filing doesn't mention the CEO's favourite team.")
    assert declined("This information is not disclosed in the 10-K.")
    assert not declined("The CEO supports the Lakers.")


def _frame(*rows):
    """A frames API body from (cik, name, value) rows."""
    return {"data": [{"cik": c, "entityName": n, "val": v} for c, n, v in rows]}


def test_screen_rows_use_each_companys_latest_full_year():
    from screener import screen_rows
    f = {  # (metric, period) -> frame
        ("revenue", 2026): _frame((1, "June Co", 120)),                       # fiscal year ends mid-2026
        ("revenue", 2025): _frame((1, "June Co", 100), (2, "Dec Co", 220)),
        ("revenue", 2024): _frame((2, "Dec Co", 200), (3, "Shell Co", 0)),
        ("net_income", 2026): _frame((1, "June Co", 24)),
        ("net_income", 2025): _frame((1, "June Co", 18), (2, "Dec Co", -11)),
        ("ocf", 2026): _frame((1, "June Co", 30)), ("ocf", 2025): _frame((2, "Dec Co", 40)),
        ("capex", 2026): _frame((1, "June Co", 6)), ("capex", 2025): _frame((2, "Dec Co", 10)),
        ("net_cash", None): _frame((1, "June Co", 40), (2, "Dec Co", -25)),
        ("shares", None): _frame((1, "June Co", 10)),
    }
    rows = {r["ticker"]: r for r in screen_rows(f, {1: "JUNE", 2: "DEC"}, years=(2026, 2025, 2024))}
    assert set(rows) == {"JUNE", "DEC"}  # no ticker (CIK 3) or no usable revenue: left out
    june, dec = rows["JUNE"], rows["DEC"]
    assert june["year"] == 2026 and june["revenue"] == 120 and june["revenue_growth"] == pytest.approx(0.2)
    assert june["net_margin"] == pytest.approx(0.2) and june["fcf_margin"] == pytest.approx(0.2)
    assert june["net_cash"] == 40 and june["shares"] == 10 and june["net_income"] == 24 and june["fcf"] == 24
    assert dec["year"] == 2025 and dec["revenue_growth"] == pytest.approx(0.1) and dec["net_margin"] == pytest.approx(-0.05)
    assert dec["net_cash"] == -25 and dec["shares"] is None


def test_screen_revenue_takes_the_largest_of_the_revenue_tags():
    from screener import merge_max
    assert merge_max([_frame((1, "A", 80), (2, "B", 5)), _frame((1, "A", 100))]) == {1: ("A", 100), 2: ("B", 5)}


def test_api_prices_returns_prices_for_up_to_50_tickers():
    import server
    server._screen_quotes.clear()
    quote = lambda t: {"AAA": (10.0, "now", []), "BBB": (20.0, "now", [("2026-11-20", 8.0)])}[t] if t != "BAD" else (_ for _ in ()).throw(SystemExit("x"))
    status, body = server.handle_prices("tickers=AAA,bbb,BAD", quote)
    assert status == 200 and body == {"AAA": {"price": 10.0, "splits": []},
                                      "BBB": {"price": 20.0, "splits": [("2026-11-20", 8.0)]}, "BAD": None}
    assert server.handle_prices("tickers=" + ",".join(f"T{i}" for i in range(51)), quote)[0] == 400


def test_parse_daily_keeps_complete_candles_only():
    from price import parse_daily
    body = {"chart": {"result": [{"timestamp": [1765843200, 1765929600, 1766016000],
                                  "indicators": {"quote": [{"open": [10.0, None, 11.0], "high": [12.0, None, 12.5],
                                                            "low": [9.5, None, 10.5], "close": [11.0, None, 12.0],
                                                            "volume": [1000, None, 1500]}]}}]}}
    assert parse_daily(body) == [
        {"time": "2025-12-16", "open": 10.0, "high": 12.0, "low": 9.5, "close": 11.0, "volume": 1000},
        {"time": "2025-12-18", "open": 11.0, "high": 12.5, "low": 10.5, "close": 12.0, "volume": 1500},
    ]


def test_api_candles():
    import server
    server._candles.clear()
    calls = []
    daily = lambda t: calls.append(t) or [{"time": "2025-12-16", "open": 1, "high": 2, "low": 1, "close": 2, "volume": 5}]
    assert server.handle_candles("", daily)[0] == 400
    status, body = server.handle_candles("ticker=aapl", daily)
    assert status == 200 and body["ticker"] == "AAPL" and len(body["candles"]) == 1
    server.handle_candles("ticker=AAPL", daily)
    assert calls == ["AAPL"]  # cached
    bad = lambda t: (_ for _ in ()).throw(SystemExit("No price history for that ticker."))
    assert server.handle_candles("ticker=ZZZZ", bad) == (400, {"error": "No price history for that ticker."})


def test_hard_eval_grades_percentages_and_strict_declines():
    from eval_hard import declined_cleanly, matches_percent
    assert matches_percent("The effective tax rate was 16.2%.", 0.1618)
    assert matches_percent("Revenue rose 6.4 percent.", 0.0643)
    assert not matches_percent("The effective tax rate was 21%, the statutory rate.", 0.1618)
    # NVIDIA's own 10-K says "Up 65%" for 65.47%: a whole number is right if it's the correct rounding.
    assert matches_percent("Revenue was up 65%.", 0.6547) and not matches_percent("Revenue was up 66%.", 0.6547)
    assert not matches_percent("Revenue was up 65.0%.", 0.6547)
    assert declined_cleanly("The filing does not include fiscal 2014 figures.")
    assert declined_cleanly("Executive pay is not disclosed here; it is incorporated by reference from the proxy statement.")
    assert not declined_cleanly("The filing does not cover 2014, but revenue that year was $182.8 billion.")
    q = "What was the company's total revenue in fiscal year 2014?"
    assert declined_cleanly("The filing doesn't cover total revenue for fiscal year 2014, though it lists total revenue for "
                            "fiscal year 2024 as $60,922 million.", q)  # a real answer, once marked wrong
    assert not declined_cleanly("The filing does not cover 2014, but revenue that year was $182.8 billion.", q)
    assert not declined_cleanly("The filing does not cover 2014, but 2014 revenue was $182.8 billion.", q)
    assert not declined_cleanly("The company's total net sales in fiscal year 2014 were $391,035 million.", q)


def test_hard_eval_truths_come_from_the_fiscal_year_before_filing():
    from eval_hard import truths
    year = lambda end, val, start: {"start": start, "end": end, "val": val, "form": "10-K"}
    facts = {"us-gaap": {
        "Revenues": {"units": {"USD": [year("2025-09-27", 400.0, "2024-09-29"), year("2026-09-26", 440.0, "2025-09-28")]}},
        "PaymentsForRepurchaseOfCommonStock": {"units": {"USD": [year("2026-09-26", 90.0, "2025-09-28")]}},
        "EffectiveIncomeTaxRateContinuingOperations": {"units": {"pure": [year("2026-09-26", 0.162, "2025-09-28")]}},
        "OperatingLeaseLiability": {"units": {"USD": [{"end": "2026-09-26", "val": 12.0, "form": "10-K"}]}},
    }}
    t = truths(facts, filed="2026-11-01")
    assert t["prior_revenue"] == [400.0] and t["revenue_growth"] == [pytest.approx(0.1)]
    assert t["buybacks"] == [90.0] and t["tax_rate"] == [0.162] and t["leases"] == [12.0]
    assert t["dividends"] == [] and t["unrecognized_tax"] == []  # not reported: the question is skipped


def test_the_loop_focuses_on_questions_that_exist():
    from eval_hard import FOLLOW_UPS, HARDER, QUESTIONS
    from improve_prompt import FOCUS
    assert set(FOCUS) <= {q for q, *_ in [*QUESTIONS, *HARDER, *sum(FOLLOW_UPS, [])]} | {"planted_margin"}


def _eval_facts():
    y = lambda n: (f"{n}-01-01", f"{n}-12-31")
    a = lambda *v: [(*y(n), x, "10-K") for n, x in zip((2023, 2024, 2025), v)]
    return _company_facts(Revenues=a(800e6, 900e6, 1000e6), NetIncomeLoss=a(80e6, 100e6, 150e6), OperatingIncomeLoss=a(100e6, 120e6, 200e6),
                          NetCashProvidedByUsedInOperatingActivities=a(100e6, 200e6, 250e6), PaymentsToAcquirePropertyPlantAndEquipment=a(20e6, 40e6, 50e6),
                          PaymentsOfDividends=a(1e6, 2e6, 30e6), PaymentsForRepurchaseOfCommonStock=a(1e6, 2e6, 70e6))


def test_harder_eval_truths_are_worked_out_from_the_same_filing():
    from eval_hard import FOLLOW_UPS, HARDER, truths
    t = truths(_eval_facts(), filed="2026-02-01")
    assert t["fcf"] == [200e6] and t["fcf_change"] == [pytest.approx(0.25)] and t["capex_share"] == [0.2]
    assert t["older_income"] == [80e6] and t["then_prior"] == [100e6] and t["then_change"] == [pytest.approx(0.5)]
    assert t["then_total"] == [100e6] and t["then_recover"] == [120e6] and t["planted_margin"] == [0.15]
    assert all(q in t for q, _, kind in [*HARDER, *sum(FOLLOW_UPS, [])] if kind != "decline")


def test_follow_up_eval_sends_the_models_own_answers_and_one_planted_mistake(monkeypatch, tmp_path):
    import eval_hard
    sent = []
    def reply(filing, question, history):
        sent.append((question, history))
        if "two add up" in question:
            raise RuntimeError("overloaded")
        return {"parts": [{"text": f"answer {len(sent)}", "quotes": []}]}
    monkeypatch.setattr(eval_hard, "ask_with_retry", reply)
    monkeypatch.setattr(eval_hard.time, "sleep", lambda s: None)
    loader = lambda t: ({"filed": "2026-02-01", "text": "t"}, _eval_facts())
    out = eval_hard.run(["X"], str(tmp_path / "r.json"), loader, sets=("follow-ups",))
    assert sent[0][1] == [] and sent[2][1] == [{"q": sent[0][0], "a": "answer 1"}, {"q": "And the year before?", "a": "answer 2"}]
    assert sent[3][1] == []  # a new conversation starts clean
    assert "$188 million" in sent[-1][1][0]["a"]  # planted: 1.25 x 150
    assert out["summary"]["asked"] == 10 and out["summary"]["errors"] == 1
    sent.clear()
    eval_hard.run(["X"], str(tmp_path / "r.json"), loader, sets=("harder",), only=["next_revenue"])
    assert [q for q, _ in sent] == ["What was total revenue in fiscal year 2026?"]


def _score(correct, traps=2, failures=()):
    return {"correct": correct, "traps": traps, "total": 20, "failures": list(failures)}


def test_improve_keeps_real_gains_only_and_adopts_after_held_out_check():
    from improve_prompt import improve
    train = {"base": _score(10), "a": _score(11), "b": _score(13), "c": _score(16, traps=1), "d": _score(15)}
    test = {"base": _score(8), "b": _score(9), "d": _score(9)}
    proposals = iter(["a", "b", "c", "d"])
    written = []
    result = improve("base", score=lambda p, split: (train if split == "train" else test)[p],
                     propose=lambda best, failures: next(proposals), iterations=4, write=written.append,
                     log=lambda entry: None, forbidden=[])
    # a: +1 is noise; b: +3 kept; c: more right but a trap lost; d: +2 over b kept
    assert [e["decision"] for e in result["history"]] == ["rejected", "kept", "rejected", "kept"]
    assert result["best"] == "d" and written == ["d"]


def test_improve_rejects_leaks_and_keeps_baseline_if_held_out_gets_worse():
    from improve_prompt import improve
    train = {"base": _score(10), "fine": _score(14)}
    test = {"base": _score(9), "fine": _score(7)}
    proposals = iter(["Apple reported 391,035 million", "fine"])
    written = []
    result = improve("base", score=lambda p, split: (train if split == "train" else test)[p],
                     propose=lambda best, failures: next(proposals), iterations=2, write=written.append,
                     log=lambda entry: None, forbidden=["apple", "391,035"])
    assert result["history"][0]["decision"] == "leak"
    assert result["best"] == "fine" and result["adopted"] is False and written == []


def _improve(runs, proposals, test=None):
    """Runs improve() with a list of scores per prompt, used in order. Returns the result and what was adopted."""
    from improve_prompt import improve
    runs, proposals, written = {k: iter(v) for k, v in runs.items()}, iter(proposals), []

    def propose(best, failures):
        p = next(proposals)
        if isinstance(p, Exception):
            raise p
        return p
    test = test or {}
    result = improve("base", lambda p, split: next(runs[p]) if split == "train" else test.get(p, _score(9)), propose,
                     iterations=3, write=written.append, log=lambda e: None, forbidden=[])
    return result, written


def test_improve_isnt_fooled_by_a_lucky_run_or_an_unlucky_baseline():
    # The real baseline scored 26 on one day and 24 on another with the same prompt.
    result, written = _improve({"base": [_score(24), _score(26)], "a": [_score(26)], "b": [_score(28), _score(25)],
                                "c": [_score(28), _score(28)]}, ["a", "b", "c"])
    assert [e["decision"] for e in result["history"]] == ["rejected", "not repeated", "kept"] and written == ["c"]


def test_improve_doesnt_compare_scores_with_unanswered_questions():
    broken = _score(20) | {"errors": 3}
    result, _ = _improve({"base": [_score(10)] * 2, "a": [broken], "b": [_score(10)], "c": [_score(10)]}, ["a", "b", "c"])
    assert result["history"][0]["decision"] == "incomplete"
    with pytest.raises(SystemExit, match="starting prompt"):
        _improve({"base": [_score(10), broken]}, [])
    result, written = _improve({"base": [_score(10)] * 2, "a": [_score(14)] * 2, "b": [_score(1)], "c": [_score(1)]},
                               ["a", "b", "c"], test={"base": _score(5) | {"errors": 9}, "a": _score(15)})
    assert result["best"] == "a" and not result["adopted"] and written == []


def test_improve_carries_on_when_a_rewrite_cant_be_fetched():
    result, _ = _improve({"base": [_score(10)] * 2, "a": [_score(14)] * 2, "b": [_score(10)]},
                         [RuntimeError("503 UNAVAILABLE"), "a", "b"])
    assert [e["decision"] for e in result["history"]] == ["no rewrite", "kept", "rejected"]


def test_an_answer_for_a_year_the_filing_leaves_out_gets_a_warning():
    from filing import table_years, year_note
    text = ("| September 26, 2026 | September 27, 2025 | September 28, 2024\nTotal net sales | 416,161 | 391,035 | 383,285\n"
            "In 2014 we issued $3 billion of notes, which we repaid in 2024.")
    assert table_years(text, "2026-11-03") == {"2024", "2025", "2026"}  # a sentence isn't a column
    assert table_years(text + "\nAwards | 2015 | 2014\nDue | 2027 | 2028", "2026-11-03") == {"2024", "2025", "2026", "2027", "2028"}
    ask = lambda q, a, *quotes: year_note(q, [{"text": a, "quotes": list(quotes)}], {"text": text, "filed": "2026-11-03"})
    row = "Total net sales | 416,161 | 391,035 | 383,285"
    assert "don't include 2014" in ask("What was revenue in fiscal year 2014?", "It was $383,285 million.", row)
    assert ask("What was revenue in FY2012 and 2014?", "$383,285 million.", row).count("2012 or 2014") == 1
    assert ask("What was revenue in 2024?", "$383,285 million.", row) is None
    assert ask("What was revenue in 2014?", "The filing doesn't cover 2014.") is None
    assert ask("What notes were issued in 2014?", "$3 billion.", "In 2014 we issued $3 billion of notes") is None
    assert ask("How much of the $2,014 million was cash?", "$12 million.") is None and ask("And the year before?", "$5 million.") is None


def test_a_used_up_daily_limit_isnt_retried(monkeypatch):
    import eval_quotes
    monkeypatch.setattr(eval_quotes.time, "sleep", lambda s: pytest.fail("waited"))
    def full():
        raise RuntimeError("429 RESOURCE_EXHAUSTED: Generate content requests per day limit exceeded")
    with pytest.raises(RuntimeError, match="per day"):
        eval_quotes.with_retry(full)


def test_retry_waits_out_overload_and_rate_limits_but_not_other_errors(monkeypatch):
    import eval_quotes
    waits = []
    monkeypatch.setattr(eval_quotes.time, "sleep", waits.append)

    def failing(message, times):
        calls = []

        def call():
            calls.append(1)
            if len(calls) <= times:
                raise RuntimeError(message)
            return len(calls)
        return call
    assert eval_quotes.with_retry(failing("503 UNAVAILABLE", 4)) == 5 and eval_quotes.with_retry(failing("429", 2)) == 3
    assert waits == [60] * 6
    for call in (failing("429", 3), failing("503 UNAVAILABLE", 5), failing("400 bad request", 1)):
        with pytest.raises(RuntimeError):
            call_waits = len(waits)
            eval_quotes.with_retry(call)
    assert len(waits) == call_waits  # the last, a bad request, wasn't retried


# --- Share classes and market-wide inputs ---

def test_share_classes_work_with_a_dot_or_a_dash(monkeypatch):
    import edgar
    from server import _cache, handle_query
    monkeypatch.setattr(edgar, "_get", lambda url: {"0": {"ticker": "BRK-B", "cik_str": 1, "title": "Berkshire"}})
    assert edgar._company("brk.b")["title"] == edgar._company("BRK-B")["title"] == "Berkshire"
    _cache.clear()
    asked = []
    for t in ("tst.b", "TST-B"):
        assert handle_query(f"ticker={t}&price=50", lambda t: asked.append(t) or ("Test Co", _facts()))[0] == 200
    assert asked == ["TST-B"]  # one company, downloaded once


def test_finnhub_dates_are_found_for_share_classes(monkeypatch):
    import server
    seen = []
    monkeypatch.setattr(server, "from_calendar", lambda entry, *a: seen.append(entry))
    filings = ("Test Co", 1, {"form": [], "filingDate": [], "items": [], "reportDate": [], "acceptanceDateTime": []})
    server.handle_earnings("ticker=TST.C", lambda t: filings, lambda t: ("Test Co", _facts()), lambda: ({"TST.C": "entry"}, "Finnhub"))
    assert seen == ["entry"]  # Finnhub writes share classes with a dot


def test_market_wide_inputs_are_fetched_once_and_a_failure_is_soon_retried(monkeypatch):
    import server
    from concurrent.futures import ThreadPoolExecutor
    fetched, clock, up = [], [1000.0], [True]
    monkeypatch.setattr(server, "market_wide", lambda: fetched.append(1) or {"risk_free": 0.04})
    monkeypatch.setattr(server.time, "monotonic", lambda: clock[0])

    def inputs(ticker, wide):
        if not up[0]:
            raise SystemExit("down")
        return wide | {"beta": 1.0}
    monkeypatch.setattr(server, "market_inputs", inputs)
    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(server._market, [f"T{i}" for i in range(20)]))
    assert len(fetched) == 1

    def down():
        fetched.append(1)
        raise requests.ConnectionError("down")
    monkeypatch.setattr(server, "market_wide", down)
    server._wide.clear()
    with ThreadPoolExecutor(8) as pool:
        assert not any(pool.map(server._market, [f"U{i}" for i in range(20)]))
    assert len(fetched) == 2  # one failed try for all of them, not one each
    monkeypatch.setattr(server, "market_wide", lambda: {"risk_free": 0.04})
    server._wide.clear()
    up[0] = False
    assert server._market("NEW") is None
    up[0] = True
    assert server._market("NEW") is None  # not retried on every request
    clock[0] += 61
    assert server._market("NEW")["beta"] == 1.0


def test_every_page_has_the_same_tabs_and_each_tab_opens():
    import re
    import threading
    from http.server import ThreadingHTTPServer
    from pathlib import Path
    from server import Handler
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    session = requests.Session()
    session.trust_env = False  # a proxy can't reach this machine's own port
    try:
        tabs = None
        for path in ("/insights", "/screener", "/earnings", "/stock", "/compare", "/"):
            page = session.get(f"http://127.0.0.1:{httpd.server_port}{path}", timeout=5)
            nav = re.search(r"<nav>(.*?)</nav>", page.text).group(1)
            found = re.findall(r'<a([^>]*) href="([^"]+)">([^<]+)</a>', nav)
            assert page.status_code == 200 and [h for attrs, h, _ in found if 'class="on"' in attrs] == [path]
            tabs = tabs or [(h, t) for _, h, t in found]
            assert [(h, t) for _, h, t in found] == tabs and path in dict(tabs)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_missing_cash_and_debt_are_unknown_not_zero():
    # JPMorgan reports cash under other tags; the page showed $0.0B of cash and of debt.
    from stock import analyse_stock
    facts = _facts()
    facts["us-gaap"] = {k: v for k, v in facts["us-gaap"].items() if "Cash" not in k or "Activities" in k}
    s = analyse_stock("Bank", facts, 50.0, {})["summary"]
    assert (s["cash"], s["debt"], s["net_cash"], s["ev_ebitda"]) == (None,) * 4


# --- Cash, debt and stale figures: each case is a company the app got wrong ---

@pytest.mark.parametrize("company, tags, want", [
    ("AT&T: debt only under the lease tag, plus this year's part",
     {"CashAndCashEquivalentsAtCarryingValue": 11, "LongTermDebtAndCapitalLeaseObligations": 150, "DebtCurrent": 9}, (11, 159)),
    ("UnitedHealth: DebtCurrent was left out",
     {"CashAndCashEquivalentsAtCarryingValue": 26, "LongTermDebtNoncurrent": 69, "DebtCurrent": 6}, (26, 75)),
    ("Cigna: DebtCurrent already includes commercial paper",
     {"CashAndCashEquivalentsAtCarryingValue": 5, "LongTermDebtAndCapitalLeaseObligations": 29, "DebtCurrent": 2.3, "CommercialPaper": 0.5}, (5, 31.3)),
    ("PepsiCo: short-term borrowings include commercial paper",
     {"CashAndCashEquivalentsAtCarryingValue": 9, "LongTermDebtAndCapitalLeaseObligations": 43, "ShortTermBorrowings": 9, "CommercialPaper": 5}, (9, 52)),
    ("Amazon: the largest investment tag includes cash; total debt includes the current part",
     {"CashAndCashEquivalentsAtCarryingValue": 56, "MarketableSecuritiesCurrent": 58, "AvailableForSaleSecuritiesDebtSecurities": 146,
      "LongTermDebt": 181, "LongTermDebtNoncurrent": 173, "LongTermDebtCurrent": 7}, (114, 181)),
    ("Target: cash and short-term investments in one tag",
     {"CashCashEquivalentsAndShortTermInvestments": 4, "ShortTermInvestments": 3, "LongTermDebtNoncurrent": 14}, (4, 14)),
    ("Chevron: cash only in the total with restricted cash", {"CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents": 14, "LongTermDebt": 40}, (14, 40)),
    ("Chevron in a 10-Q: only its short-term borrowing", {"CashAndCashEquivalentsAtCarryingValue": 14, "ShortTermBorrowings": 1}, (14, None)),
    ("nothing filed", {}, (None, None)),
])
def test_cash_and_debt_across_the_tags_companies_use(company, tags, want):
    from edgar import cash_and_debt
    assert cash_and_debt(tags.get, interest=1) == want


def test_missing_debt_is_unknown_only_if_the_company_recently_owed_some():
    from edgar import balance_at
    usd = lambda *facts: {"units": {"USD": [{"end": e, "val": v} for e, v in facts]}}
    cash = {"CashAndCashEquivalentsAtCarryingValue": usd(("2026-09-30", 10))}
    assert balance_at(cash, "2026-09-30") == (10, 0)
    assert balance_at(cash | {"LongTermDebt": usd(("2025-12-31", 7))}, "2026-09-30") == (10, None)
    assert balance_at(cash | {"LongTermDebt": usd(("2019-12-31", 7))}, "2026-09-30") == (10, 0)
    # Ford's data has interest paid but no total debt; it showed $37M, which was only other owners' share.
    ford = {"InterestExpenseNonoperating": usd(("2026-09-30", 1)), "MinorityInterest": usd(("2026-09-30", 0.04))}
    assert balance_at(cash | ford, "2026-09-30") == (10, None)
    # Monster Beverage pays a trivial amount of interest: no reason to doubt that it has no real debt.
    assert balance_at(cash | {"InterestPaidNet": usd(("2026-09-30", 0.01))}, "2026-09-30") == (10, 0)
    assert balance_at(cash | {"MinorityInterest": usd(("2026-09-30", 2))}, "2026-09-30") == (10, 2)


def test_dcf_uses_the_annual_balance_sheet_or_declines_when_debt_is_unknown():
    facts = _facts()
    gaap = facts["us-gaap"]
    fy = max(f["end"] for f in gaap["NetCashProvidedByUsedInOperatingActivities"]["units"]["USD"])
    later = fy[:4] + "-12-31" if fy[5:] < "12-31" else f"{int(fy[:4]) + 1}-03-31"
    usd = lambda *rows: {"units": {"USD": [{"end": e, "val": v, "form": "10-K"} for e, v in rows]}}
    gaap["CashAndCashEquivalentsAtCarryingValue"] = usd((fy, 50), (later, 60))
    gaap["LongTermDebt"] = usd((fy, 30))
    inp, _, notes = extract_inputs(facts, shares=10)
    assert (inp.cash, inp.debt, notes["balance_date"]) == (50, 30, fy)
    del gaap["LongTermDebt"]
    gaap["InterestExpense"] = usd((fy, 2))
    with pytest.raises(SystemExit, match="No total debt"):
        extract_inputs(facts, shares=10)
    gaap["Deposits"], gaap["Assets"] = usd((later, 50)), usd((later, 100))
    with pytest.raises(SystemExit, match="deposits"):
        extract_inputs(facts, shares=10)


def test_screener_net_cash_uses_one_date_per_company_and_the_stock_pages_rule():
    from screener import BALANCE_TAGS, net_cash_frame
    empty = {t: {"data": []} for t in BALANCE_TAGS}
    newer = empty | {"CashAndCashEquivalentsAtCarryingValue": _frame((1, "Filed", 50))}
    older = empty | {"CashAndCashEquivalentsAtCarryingValue": _frame((1, "Filed", 40), (2, "Late", 30)),
                     "LongTermDebtAndCapitalLeaseObligations": _frame((1, "Filed", 20), (2, "Late", 100))}
    got = {r["cik"]: r["val"] for r in net_cash_frame([newer, older])["data"]}
    assert got == {1: 50, 2: -70}
    owes = {r["cik"]: r["val"] for r in net_cash_frame([newer, older], interest={1: 3})["data"]}
    assert owes[1] is None  # it paid interest last year, so no debt figure means unknown, not none
    bank = newer | {"Deposits": _frame((1, "Filed", 60)), "Assets": _frame((1, "Filed", 100))}
    assert net_cash_frame([bank])["data"][0]["val"] is None



def _duration(*rows):
    return [{"start": s, "end": e, "val": v, "form": f} for s, e, v, f in rows]


def test_trailing_year_survives_a_quarter_missing_from_the_data():
    # Cardinal Health: SEC's data has no March 2026 quarter, which left its latest trailing year at December 2025.
    from stock import periods
    p = periods(_duration(("2025-07-01", "2025-09-30", 450, "10-Q"), ("2025-10-01", "2025-12-31", 467, "10-Q"),
                          ("2025-07-01", "2026-06-30", 1714, "10-K"), ("2026-07-01", "2026-09-30", 554, "10-Q")))
    assert p["ttm"]["2026-06-30"] == 1714 and p["ttm"]["2026-09-30"] == 1714 + 554 - 450


def test_ratios_never_mix_an_old_figure_with_current_ones():
    from datetime import date, timedelta
    from stock import analyse_stock
    end = date.today() - timedelta(days=60)
    year = lambda e, v: _duration(((e - timedelta(days=364)).isoformat(), e.isoformat(), v, "10-K"))
    gaap = {"Revenues": {"units": {"USD": year(end, 1000)}}, "NetIncomeLoss": {"units": {"USD": year(end, 100)}},
            "OperatingIncomeLoss": {"units": {"USD": year(end - timedelta(days=364 * 9), 900)}},  # J&J dropped this in 2015
            "EarningsPerShareDiluted": {"units": {"USD/shares": year(end, 2.0)}}}
    got = analyse_stock("Test", {"us-gaap": gaap}, 40.0, {})
    assert got["summary"]["operating_margin"] is None and got["summary"]["net_margin"] == pytest.approx(0.1)
    assert got["summary"]["pe"] == 20


def test_a_company_with_no_recent_filings_in_the_data_is_flagged():
    from stock import analyse_stock
    quarters = _duration(("2024-01-01", "2024-03-31", 10, "10-Q"), ("2024-04-01", "2024-06-30", 10, "10-Q"))
    note = analyse_stock("Test", {"us-gaap": {"NetIncomeLoss": {"units": {"USD": quarters}}}}, 40.0, {})["shares_note"]
    assert "nothing newer than 2024-06-30" in note


def test_capex_fallback_is_used_only_when_the_usual_tags_miss_the_latest_year():
    from edgar import CAPEX_TAGS, capex_tags
    year = lambda y: {"units": {"USD": _duration((f"{y}-01-01", f"{y}-12-31", 1, "10-K"))}}
    ocf = {"NetCashProvidedByUsedInOperatingActivities": year(2025)}
    other = {"PaymentsToAcquireOtherProductiveAssets": year(2025)}
    main = "PaymentsToAcquirePropertyPlantAndEquipment"
    assert capex_tags(ocf | other | {main: year(2019)})[0] == "PaymentsToAcquireOtherProductiveAssets"  # Verizon
    assert capex_tags(ocf | other | {main: year(2025)}) == CAPEX_TAGS  # in use: the other is a small part
    assert set(capex_tags(ocf)) == {"", *CAPEX_TAGS} and capex_tags({}) == CAPEX_TAGS


def test_screener_leaves_free_cash_flow_blank_when_capex_is_unknown():
    from screener import screen_rows
    both = lambda a, b, c: _frame((1, "Usual", a), (2, "Fallback", b), (3, "Unknown", c))
    f = {("revenue", 2025): both(100, 100, 100), ("ocf", 2025): both(30, 30, 30),
         ("capex", 2025): _frame((1, "Usual", 10)), ("capex_fallback", 2025): _frame((1, "Usual", 2), (2, "Fallback", 12))}
    rows = {r["ticker"]: r["fcf"] for r in screen_rows(f, {1: "A", 2: "B", 3: "C"}, years=(2025, 2024))}
    assert rows == {"A": 20, "B": 18, "C": None}  # C (ConocoPhillips) showed all of its operating cash flow


def test_a_trailing_year_in_a_10q_isnt_a_fiscal_year():
    from stock import periods
    p = periods(_duration(("2025-01-01", "2025-12-31", 100, "10-K"), ("2025-04-01", "2026-03-31", 110, "10-Q")))
    assert p["annual"] == {"2025-12-31": 100}  # Amazon's 10-Qs give trailing years


def test_ratios_use_an_equivalent_figure_when_the_usual_one_is_missing():
    from stock import summary
    by_total = summary(price=80.0, shares=10.0, ttm={"net_income": 40.0, "dividends_paid": 10.0}, cash=0, debt=0, equity=0, growth={})
    by_share = summary(price=80.0, shares=10.0, ttm={"eps": 4.0, "dps": 1.0}, cash=0, debt=0, equity=0, growth={})
    for s in (by_total, by_share):
        assert (s["pe"], s["dividend_yield"], s["payout"]) == (20, 1 / 80, 0.25)
    loss = summary(price=80.0, shares=10.0, ttm={"net_income": -40.0, "dividends_paid": 10.0}, cash=0, debt=0, equity=0, growth={})
    assert loss["pe"] is None and loss["payout"] is None


def _company_facts(**tags):
    return {"us-gaap": {t: {"units": {"USD": _duration(*rows)}} for t, rows in tags.items()}}


def test_a_trailing_year_spans_two_tags_only_when_they_mean_the_same():
    from stock import series
    year, before, now = ("2025-01-01", "2025-12-31"), ("2025-01-01", "2025-09-30"), ("2026-01-01", "2026-09-30")
    s = series(_company_facts(
        NetCashProvidedByUsedInOperatingActivities=[(*before, 29, "10-Q"), (*year, 40, "10-K")],  # AT&T
        NetCashProvidedByUsedInOperatingActivitiesContinuingOperations=[(*now, 30, "10-Q")],
        Revenues=[(*before, 90, "10-Q"), (*year, 120, "10-K")],
        RevenueFromContractWithCustomerExcludingAssessedTax=[(*before, 45, "10-Q"), (*now, 50, "10-Q")]))
    assert s["ocf"]["ttm"]["2026-09-30"] == 40 + 30 - 29
    assert "2026-09-30" not in s["revenue"]["ttm"]  # contract revenue may be only part of the total


def test_ebitda_is_built_from_net_income_when_operating_income_isnt_reported():
    from stock import series
    y = ("2025-01-01", "2025-12-31")
    facts = _company_facts(NetIncomeLoss=[(*y, 50, "10-K")], IncomeTaxExpenseBenefit=[(*y, 10, "10-K")],
                           InterestExpense=[(*y, 5, "10-K")], DepreciationDepletionAndAmortization=[(*y, 20, "10-K")],
                           OperatingIncomeLoss=[("2014-01-01", "2014-12-31", 7, "10-K"), ("2014-10-01", "2014-12-31", 2, "10-K")])
    quarter = {"start": "2025-10-01", "end": "2025-12-31", "val": 12, "form": "10-K"}
    facts["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(quarter)
    assert series(facts)["ebitda"]["annual"] == {"2025-12-31": 85}  # J&J last reported operating income in 2015


def test_ebit_margin_stands_in_under_its_own_name_only_without_operating_income():
    from stock import analyse_stock
    y = ("2025-01-01", "2025-12-31")
    base = dict(Revenues=[(*y, 260, "10-K")], NetIncomeLoss=[(*y, 50, "10-K")], IncomeTaxExpenseBenefit=[(*y, 10, "10-K")],
                InterestExpense=[(*y, 5, "10-K")])
    margins = lambda **more: [analyse_stock("Co", _company_facts(**base, **more), 10.0, {})["summary"][k] for k in ("operating_margin", "ebit_margin")]
    assert margins() == [None, 0.25]
    assert margins(OperatingIncomeLoss=[(*y, 52, "10-K")]) == [0.2, None]


def test_amds_depreciation_and_amortization_is_the_sum_of_its_two_lines():
    from stock import series
    y = ("2025-01-01", "2025-12-31")
    two = dict(NetIncomeLoss=[(*y, 50, "10-K")], OtherDepreciationAndAmortization=[(*y, 7, "10-K")], AmortizationOfIntangibleAssets=[(*y, 23, "10-K")])
    assert series(_company_facts(**two))["d_and_a"]["annual"] == {"2025-12-31": 30}
    total = series(_company_facts(**two, DepreciationDepletionAndAmortization=[(*y, 40, "10-K")]))
    assert total["d_and_a"]["annual"] == {"2025-12-31": 40}  # a filed total wins


def test_a_trailing_year_follows_a_company_that_renames_its_revenue():
    from stock import series
    s = series(_company_facts(  # Cummins
        Revenues=[("2025-01-01", "2025-09-30", 25, "10-Q"), ("2025-01-01", "2025-12-31", 34, "10-K")],
        RevenueFromContractWithCustomerExcludingAssessedTax=[("2026-01-01", "2026-09-30", 27, "10-Q")]))
    assert s["revenue"]["ttm"]["2026-09-30"] == 34 + 27 - 25


def test_screener_takes_profit_from_the_annual_report_when_the_proxy_statement_is_wrong():
    from screener import _profit
    #                     from any filing: net, common, total   from the annual report: net, common, total   revenue
    cases = {"FedEx": ((4426, 4.426e9, None, None, 4.426e9, None, 9e10), 4.426e9),            # in millions
             "RealReal": ((4.18e10, -4.18e7, None, None, -4.18e7, None, 6.9e8), -4.18e7),      # units, and the sign
             "A sign": ((5e8, -5e8, None, None, -5e8, None, 6e9), -5e8),                          # the sign alone
             "OPKO": ((-2.3e11, None, None, None, None, None, 6e8), None),                      # nothing to check it by
             "Live Nation": ((5e8, -5.5e7, 6.4e8, None, -5.5e7, 6.4e8, 2.5e10), 5e8),           # common's is after a one-off
             "Interactive Brokers": ((4.36e9, 9.8e8, 4.36e9, None, 9.8e8, 4.36e9, 1e10), 9.8e8),  # other owners' share included
             "EchoStar": ((-5e7, -1.45e10, -1.45e10, None, -1.45e10, -1.45e10, 1.5e10), -1.45e10),
             "DaVita": ((7.5e8, None, 1.08e9, None, None, 1.08e9, 1.4e10), 7.5e8),              # the parent's share
             "BitMine": ((None, -6.3e9, -6.3e9, None, -6.3e9, -6.3e9, 1.2e8), -6.3e9),  # huge, but in the annual report
             "Apple": ((1e11, None, None, 1e11, None, None, 4e11), 1e11)}
    for name, (args, expected) in cases.items():
        assert _profit(*args) == expected, name


def test_screener_knows_the_annual_report_by_its_other_figures():
    from screener import merge_profit
    frame = lambda *rows: {"data": [{"cik": 1, "entityName": "X", "val": v, "accn": a} for v, a in rows]}
    frames = [frame((4430.0, "proxy")), frame((4.43e9, "10-K")), frame()]
    assert merge_profit(frames, [frame((9e10, "10-K"))]) == {1: ("X", 4.43e9)}


def test_screener_drops_revenue_filed_in_the_wrong_units():
    from screener import screen_rows
    row = lambda v: {"data": [{"cik": 1, "entityName": "X", "val": v}]}
    assert screen_rows({("revenue", 2025): row(1.0e11), ("revenue", 2024): row(5.4e7)}, {1: "TYGO"}, (2025, 2024)) == []


def test_a_share_count_of_zero_is_no_share_count():
    from stock import analyse_stock
    y = ("2025-01-01", "2025-12-31")
    facts = _company_facts(NetIncomeLoss=[(*y, 50, "10-K")])
    facts["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": "2026-01-07", "val": 0, "form": "10-K"}]}}}
    r = analyse_stock("CHS", facts, 25.0, {})
    assert r["shares"] is None and "No share count" in r["shares_note"]


def test_foreign_annual_reports_count_but_a_20f_price_isnt_compared_with_ordinary_shares():
    from edgar import extract_inputs
    from stock import analyse_stock
    y = ("2025-01-01", "2025-12-31")
    def facts(form):
        f = _company_facts(NetIncomeLoss=[(*y, 50, form)], NetCashProvidedByUsedInOperatingActivities=[(*y, 60, form)],
                           PaymentsToAcquirePropertyPlantAndEquipment=[(*y, 10, form)], Revenues=[(*y, 500, form)])
        f["us-gaap"]["EarningsPerShareDiluted"] = {"units": {"USD/shares": _duration((*y, 5, form))}}
        f["us-gaap"]["CashAndCashEquivalentsAtCarryingValue"] = {"units": {"USD": [{"end": y[1], "val": 20, "form": form}]}}
        f["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": y[1], "val": 10, "form": form}]}}}
        return f
    magna, alibaba = (analyse_stock("X", facts(form), 100.0, {}) for form in ("40-F", "20-F"))
    assert magna["summary"]["pe"] == 20 and magna["summary"]["net_margin"] == 0.1
    assert alibaba["summary"]["pe"] is None and alibaba["shares"] is None and "ordinary shares" in alibaba["shares_note"]
    assert alibaba["summary"]["net_margin"] == 0.1
    with pytest.raises(SystemExit, match="US-listed"):
        extract_inputs(facts("20-F"))
    assert extract_inputs(facts("20-F"), shares=2)[0].shares == 2


def test_screener_revenue_fallback_is_used_only_when_the_usual_tags_are_missing():
    from screener import screen_rows
    f = {("revenue", 2025): _frame((1, "Constellation", 9.1)), ("revenue_fallback", 2025): _frame((1, "Constellation", 9.8), (2, "Valero", 123))}
    assert {r["ticker"]: r["revenue"] for r in screen_rows(f, {1: "STZ", 2: "VLO"}, (2025, 2024))} == {"STZ": 9.1, "VLO": 123}


def test_share_figures_are_restated_for_a_later_split():
    from edgar import split_adjusted
    from stock import series
    q = [("2025-07-01", "2025-09-30"), ("2025-10-01", "2025-12-31"), ("2026-01-01", "2026-03-31"), ("2026-04-01", "2026-06-30")]
    def tag(before, after):  # two quarters filed before a 25-for-1 split, two after it
        return [{"start": a, "end": b, "val": v, "form": "10-Q", "filed": b} for (a, b), v in zip(q, (before, before, after, after))]
    facts = {"us-gaap": {"WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": tag(33e6, 825e6)}},
                         "EarningsPerShareDiluted": {"units": {"USD/shares": tag(50.0, 2.0)}},
                         "NetIncomeLoss": {"units": {"USD": tag(1.65e9, 1.65e9)}}},
             "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": "2026-06-30", "val": 8e8, "filed": "2026-06-30"}]}}}}
    adjusted = split_adjusted(facts, [("2026-01-15", 25.0), ("2026-08-01", 2.0)])
    s = series(adjusted)
    assert set(s["eps"]["quarterly"].values()) == {1.0} and s["eps"]["ttm"]["2026-06-30"] == 4.0
    assert set(s["shares"]["quarterly"].values()) == {1650e6} and set(s["net_income"]["quarterly"].values()) == {1.65e9}
    assert adjusted["dei"]["EntityCommonStockSharesOutstanding"]["units"]["shares"][0]["val"] == 1.6e9  # split since the last filing
    assert split_adjusted(facts, []) is facts


def test_splits_leave_out_spin_offs():
    from price import parse_splits
    day = lambda n, a, b: {"date": 1700000000 + n * 86400, "numerator": a, "denominator": b}
    events = {"splits": {"1": day(3, 1.0, 8.0), "2": day(1, 1281.0, 1000.0), "3": day(2, 3.0, 2.0), "4": day(0, 25.0, 1.0)}}
    assert parse_splits({"chart": {"result": [{"events": events}]}}) == (
        [("2023-11-14", 25.0), ("2023-11-16", 1.5), ("2023-11-17", 0.125)], ["2023-11-15"])
    assert parse_splits({"chart": {"result": [{}]}}) == parse_splits({"chart": {"result": None}}) == ([], [])


def test_revenue_tag_is_the_preferred_one_unless_it_is_only_a_part():
    from edgar import annual_revenue
    y, z = ("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31")
    facts = _company_facts(Revenues=[(*y, 2, "10-K"), (*z, 103536, "10-K")],  # General Mills, Tigo
                           RevenueFromContractWithCustomerExcludingAssessedTax=[(*y, 20, "10-K"), (*z, 103536000, "10-K")],
                           RevenueFromContractWithCustomerIncludingAssessedTax=[(*y, 25, "10-K")])  # beer tax and all
    assert annual_revenue(facts) == {"2024-12-31": 20, "2025-12-31": 103536}
    con_ed = _company_facts(Revenues=[(*y, 10, "10-K")], RevenueFromContractWithCustomerExcludingAssessedTax=[(*y, 10.4, "10-K")])
    assert annual_revenue(con_ed) == {"2024-12-31": 10}
    from stock import series
    assert series(facts)["revenue"]["annual"] == {"2024-12-31": 20, "2025-12-31": 103536}


def test_a_debt_paid_off_is_zero_not_unknown():
    from edgar import balance_at
    fact = lambda end, v: {"end": end, "val": v}
    gaap = {"LongTermDebt": {"units": {"USD": [fact("2026-01-02", 6e8), fact("2026-07-03", 0)]}},  # SanDisk
            "CashAndCashEquivalentsAtCarryingValue": {"units": {"USD": [fact("2026-10-02", 5e9)]}}}
    assert balance_at(gaap, "2026-10-02") == (5e9, 0)
    gaap["LongTermDebt"]["units"]["USD"][1]["val"] = 4e8
    assert balance_at(gaap, "2026-10-02") == (5e9, None)


def test_a_quarter_labelled_with_the_whole_years_dates_is_ignored():
    from stock import periods
    p = periods(_duration(("2025-01-01", "2025-09-30", 430, "10-Q"), ("2025-01-01", "2025-12-31", 720, "10-K"),
                          ("2025-01-01", "2025-12-31", 255, "10-Q")))  # Pilgrim's Pride
    assert p["quarterly"]["2025-12-31"] == 290 and p["annual"]["2025-12-31"] == 720


def test_insurers_cash_is_matched_by_claims():
    from edgar import holds_customers_money
    at = lambda claims: {"Assets": 100.0, "LiabilityForClaimsAndClaimsAdjustmentExpense": claims}.get
    assert holds_customers_money(at(35.0)) and not holds_customers_money(at(13.0))  # Progressive, UnitedHealth
    assert not holds_customers_money({"Assets": 100.0, "LiabilityForFuturePolicyBenefits": 28.0}.get)  # GE


def test_screener_ignores_the_share_count_of_a_company_known_by_its_preferred():
    from screener import screen_rows
    f = {("revenue", 2025): _frame((1, "Athene", 100)), ("shares", None): _frame((1, "Athene", 5))}
    shares = lambda ticker: screen_rows(f, {1: ticker}, (2025, 2024))[0]["shares"]
    assert shares("ATHN") == 5 and shares("ATH-PA") is None


def test_spending_filed_as_a_negative_is_still_spending():
    from edgar import extract_inputs
    from stock import series
    y = ("2025-01-01", "2025-12-31")
    facts = _company_facts(NetCashProvidedByUsedInOperatingActivities=[(*y, 100, "10-K")], NetIncomeLoss=[(*y, 50, "10-K")],
                           PaymentsToAcquirePropertyPlantAndEquipment=[(*y, -30, "10-K")], Revenues=[(*y, 500, "10-K")])
    assert series(facts)["fcf"]["annual"] == {"2025-12-31": 70}  # Sonic Automotive
    assert extract_inputs(facts, shares=1)[1] == {"2025-12-31": 70}


def test_notes_payable_count_as_debt_if_they_explain_the_interest():
    from edgar import cash_and_debt
    at = {"CashAndCashEquivalentsAtCarryingValue": 1400.0, "NotesPayable": 1800.0}.get
    assert cash_and_debt(at, 100.0) == (1400.0, 1800.0)  # PulteGroup
    assert cash_and_debt(at, 1000.0) == (1400.0, None)


def test_a_spin_off_since_the_latest_figures_is_pointed_out():
    from edgar import extract_inputs
    from stock import analyse_stock
    y = ("2025-01-01", "2025-12-31")
    facts = _company_facts(NetCashProvidedByUsedInOperatingActivities=[(*y, 100, "10-K")], NetIncomeLoss=[(*y, 50, "10-K")],
                           PaymentsToAcquirePropertyPlantAndEquipment=[(*y, 30, "10-K")], Revenues=[(*y, 500, "10-K")])
    facts["us-gaap"]["CashAndCashEquivalentsAtCarryingValue"] = {"units": {"USD": [{"end": y[1], "val": 20}]}}
    assert "spun off" not in str(analyse_stock("X", facts | {"spin_offs": ["2025-06-01"]}, 10.0, {})["shares_note"])
    facts["spin_offs"] = ["2025-06-01", "2026-02-01"]
    assert "2026-02-01" in analyse_stock("X", facts, 10.0, {})["shares_note"]
    with pytest.raises(SystemExit, match="spun off"):
        extract_inputs(facts, shares=1)


def test_a_banks_revenue_is_net_interest_plus_fees_when_it_tags_no_total():
    from screener import screen_rows
    from stock import series
    y = ("2025-01-01", "2025-12-31")
    small = dict(NetIncomeLoss=[(*y, 30, "10-K")], InterestIncomeExpenseNet=[(*y, 90, "10-K")], NoninterestIncome=[(*y, 20, "10-K")],
                 RevenueFromContractWithCustomerExcludingAssessedTax=[(*y, 5, "10-K")])
    assert series(_company_facts(**small))["revenue"]["annual"] == {"2025-12-31": 110}
    assert series(_company_facts(**small, Revenues=[(*y, 150, "10-K")]))["revenue"]["annual"] == {"2025-12-31": 150}
    f = {("revenue", 2025): _frame((1, "Bank", 5), (2, "Other", 7)), ("bank_interest", 2025): _frame((1, "Bank", 90)),
         ("bank_fees", 2025): _frame((1, "Bank", 20))}
    assert {r["ticker"]: r["revenue"] for r in screen_rows(f, {1: "B", 2: "O"}, (2025, 2024))} == {"B": 110, "O": 7}


def test_the_larger_capital_spending_tag_is_the_whole():
    from edgar import extract_inputs
    from stock import series
    y = ("2025-01-01", "2025-12-31")
    facts = _company_facts(NetCashProvidedByUsedInOperatingActivities=[(*y, 940, "10-K")], NetIncomeLoss=[(*y, 50, "10-K")], Revenues=[(*y, 4000, "10-K")],
                           PaymentsToAcquireProductiveAssets=[(*y, 550, "10-K")], PaymentsToAcquirePropertyPlantAndEquipment=[(*y, 30, "10-K")])
    assert series(facts)["fcf"]["annual"] == {"2025-12-31": 390}  # SkyWest
    assert extract_inputs(facts, shares=1)[1] == {"2025-12-31": 390}


def test_an_old_balance_sheet_isnt_used_with_todays_earnings():
    from stock import analyse_stock
    old, new = ("2018-01-01", "2018-12-31"), ("2025-01-01", "2025-12-31")
    facts = _company_facts(NetIncomeLoss=[(*old, 20, "10-K"), (*new, 50, "10-K")])
    facts["us-gaap"]["CashAndCashEquivalentsAtCarryingValue"] = {"units": {"USD": [{"end": old[1], "val": 3000}]}}  # PACCAR
    facts["us-gaap"]["StockholdersEquity"] = {"units": {"USD": [{"end": old[1], "val": 100}, {"end": new[1], "val": 200}]}}
    facts["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": "2019-01-31", "val": 1}, {"end": "2026-01-31", "val": 40}]}}}
    r = analyse_stock("X", facts, 10.0, {})
    assert r["summary"]["cash"] is None and r["summary"]["pb"] == 2 and r["shares"] == 40 and r["balance_date"] == "2025-12-31"


def test_a_doubtful_proxy_profit_is_looked_up_in_the_annual_report(monkeypatch):
    import screener
    year = {"start": "2025-01-01", "end": "2025-12-31"}
    frame = lambda *rows: {"data": [{"cik": c, "entityName": "X", "val": v, "accn": a, **year} for c, v, a in rows]}
    profit = frame((1, 265e3, "proxy"), (2, 100e6, "proxy"), (3, 5.9e6, "proxy"), (4, 9e3, "10-K"))
    others = [frame(*((c, 1e9, "10-K") for c in (1, 2, 3, 4)))]
    eps, shares = [frame((1, 19.5, "10-K"), (2, 9.0, "10-K"), (3, -0.6, "10-K"), (4, 9.0, "10-K"))], \
        [frame(*((c, 1e7, "10-K") for c in (1, 2, 3, 4)))]
    rows = screener.doubtful_profits([profit, frame(), frame()], others, eps, shares)
    assert [r["cik"] for r in screener.doubtful_profits([profit, frame(), frame((1, 2e8, "10-K"))], others, eps, shares)] == [3]
    assert [r["cik"] for r in rows] == [1, 3]  # Chemed (thousands) and Aware (sign); 2 agrees, and 4 is the 10-K itself
    filed = [{**year, "val": 265.2e6, "form": "10-K", "accn": "k"}, {**year, "val": 265e3, "form": "DEF 14A", "accn": "proxy"},
             {"start": "2024-01-01", "end": "2024-12-31", "val": 300e6, "form": "10-K", "accn": "k"}]
    monkeypatch.setattr(screener, "_get", lambda url: {"units": {"USD": filed}})
    fixed = screener.annual_profit(rows[0])
    assert screener.merge_profit([{"data": [fixed]}, frame(), frame()], others) == {1: ("X", 265.2e6)}
    monkeypatch.setattr(screener, "_get", lambda url: {"units": {"USD": filed[1:]}})
    assert screener.annual_profit(rows[0]) == rows[0]


def test_share_counts_in_the_wrong_units_are_put_right():
    from edgar import share_units_fixed
    y = ("2025-01-01", "2025-12-31")
    facts = _company_facts(NetIncomeLoss=[(*y, -256.7e6, "10-K")])
    facts["us-gaap"]["EarningsPerShareDiluted"] = {"units": {"USD/shares": _duration((*y, -3.0, "10-K"))}}
    tag = "WeightedAverageNumberOfDilutedSharesOutstanding"
    count = lambda v: share_units_fixed({"us-gaap": facts["us-gaap"] | {tag: {"units": {"shares": _duration((*y, v, "10-K"))}}}})["us-gaap"][tag]["units"]["shares"][0]["val"]
    assert count(85.6e9) == 85.6e6 and count(85.6e6) == 85.6e6  # Repay
    assert share_units_fixed({"ifrs-full": {}}) == {"ifrs-full": {}}


def test_no_pe_when_profit_and_earnings_per_share_disagree_on_the_sign():
    from stock import summary
    assert summary(price=2.85, shares=15e6, ttm={"net_income": -83e6, "eps": 3.85}, cash=0, debt=0, equity=0, growth={})["pe"] is None


def test_loans_under_another_tag_between_annual_reports_are_the_debt():
    from edgar import balance_at
    usd = lambda *rows: {"units": {"USD": [{"end": e, "val": v} for e, v in rows]}}
    gaap = lambda notes: {"LongTermDebt": usd(("2025-12-31", 1600)), "NotesPayable": usd(("2026-09-30", notes)),
                          "CashAndCashEquivalentsAtCarryingValue": usd(("2026-09-30", 90))}
    assert balance_at(gaap(1544), "2026-09-30") == (90, 1544)  # LGI Homes
    assert balance_at(gaap(20), "2026-09-30") == (90, None)    # a small loan isn't all of it


def test_the_screen_is_saved_and_refreshed_in_the_background(tmp_path):
    import requests
    from saved_screen import SavedScreen
    now, queued, built = [1000.0], [], []
    def build():
        built.append(1)
        return {"rows": [{"ticker": f"V{len(built)}"}], "balance_date": "CY2026Q3I"}
    def offline():
        raise requests.ConnectionError("offline")
    start = lambda version="a": SavedScreen(tmp_path / "screen.json", version, lambda: now[0], queued.append)
    shown = lambda s, b=build: s.get(b)["rows"][0]["ticker"]
    with pytest.raises(requests.ConnectionError):
        start().get(offline)  # nothing saved to fall back on
    assert shown(start()) == "V1"
    s = start()  # a restart
    assert shown(s, offline) == "V1" and s.get(offline)["updated"] == 1000
    now[0] += 13 * 3600
    assert shown(s) == "V1" and s.get(build)["refreshing"] and len(queued) == 1  # shown at once; one refresh, not two
    queued.pop()()
    assert shown(s) == "V2" and not s.get(build)["refreshing"] and shown(start(), offline) == "V2"
    now[0] += 13 * 3600
    s.get(offline); queued.pop()()  # a failed refresh leaves the old one up, and is tried again
    assert shown(s) == "V2" and len(queued) == 1
    now[0] += 8 * 86400
    assert shown(start(), offline) == "V2" and shown(start()) == "V3"  # over a week old: a new one first, if possible
    now[0] -= 86400
    assert shown(start()) == "V4"  # saved "in the future": the clock was put back
    assert shown(start("b")) == "V5"  # other code
    (tmp_path / "screen.json").write_text("{")
    assert shown(start("b")) == "V6"


# --- Watchlists ---

def test_clean_watchlists_tidies_tickers_and_names():
    from watchlist import clean
    got = clean({"  Tech  ": ["aapl", " msft ", "AAPL", "brk.b"], "Empty": []})
    assert got == {"Tech": ["AAPL", "MSFT", "BRK-B"], "Empty": []}


@pytest.mark.parametrize("bad, why", [
    ([], "object"),
    ({"": ["AAPL"]}, "name"),
    ({"x" * 41: []}, "name"),
    ({"Tech": "AAPL"}, "list of tickers"),
    ({"Tech": ["AAPL; rm"]}, "AAPL; rm"),
    ({"Tech": [5]}, "5"),
    ({f"L{i}": [] for i in range(21)}, "20 lists"),
    ({"Tech": [f"T{i}" for i in range(51)]}, "50 tickers"),
    ({" A ": [], "A": []}, "twice"),
])
def test_clean_watchlists_rejects_bad_input_with_a_readable_reason(bad, why):
    from watchlist import clean
    with pytest.raises(ValueError, match=why):
        clean(bad)


def test_watchlists_round_trip_through_the_file(tmp_path):
    from watchlist import load, save
    path = tmp_path / "watchlists.json"
    assert load(path) == {}  # no file yet: no lists
    assert save({"Mine": ["nvda"]}, path) == {"Mine": ["NVDA"]}
    assert load(path) == {"Mine": ["NVDA"]}
    assert not list(tmp_path.glob("*.tmp"))  # written via a temporary file, then swapped in


def test_unreadable_watchlist_file_is_an_error_not_an_empty_list(tmp_path):
    # Treating a broken file as "no lists" would let the next save wipe the user's lists.
    from watchlist import load
    path = tmp_path / "watchlists.json"
    path.write_text("{not json")
    with pytest.raises(ValueError, match="watchlists.json"):
        load(path)


def test_handle_watchlists_saves_json_and_refuses_other_content_types(tmp_path):
    from server import handle_save_watchlists, handle_watchlists
    path = tmp_path / "watchlists.json"
    # A web page can POST text/plain to localhost without asking; requiring JSON makes the browser ask first.
    assert handle_save_watchlists(b'{"A": ["KO"]}', "text/plain", path)[0] == 415
    assert handle_save_watchlists(b"not json", "application/json", path)[0] == 400
    assert handle_save_watchlists(b'{"A": ["K O"]}', "application/json", path)[0] == 400
    assert handle_save_watchlists(b'{"A": ["ko"]}', "application/json; charset=utf-8", path) == (200, {"A": ["KO"]})
    assert handle_watchlists(path) == (200, {"A": ["KO"]})
    path.write_text("{broken")
    status, body = handle_watchlists(path)
    assert status == 500 and "watchlists.json" in body["error"]


# --- Companies without a single share count ---

def test_screen_falls_back_to_diluted_average_shares_when_the_cover_count_is_split_by_class():
    # Alphabet and Meta give their cover-page count per share class, which SEC's frames leave out.
    from screener import screen_rows
    f = {("revenue", 2025): _frame((1, "One class", 100), (2, "Two classes", 100), (3, "No count", 100)),
         ("shares", None): _frame((1, "One class", 10)),
         ("diluted_shares", None): _frame((1, "One class", 11), (2, "Two classes", 25))}
    rows = {r["ticker"]: r for r in screen_rows(f, {1: "ONE", 2: "TWO", 3: "NONE"}, years=(2025, 2024))}
    assert rows["ONE"]["shares"] == 10 and rows["TWO"]["shares"] == 25 and rows["NONE"]["shares"] is None


def test_summary_without_a_share_count_leaves_only_the_per_share_dependent_ratios_blank():
    from stock import summary
    ttm = {"revenue": 400.0, "net_income": 40.0, "operating_income": 60.0, "d_and_a": 20.0, "fcf": 50.0,
           "sbc": 10.0, "dps": 1.0, "dividends_paid": 10.0}
    s = summary(price=80.0, shares=None, ttm=ttm, cash=100.0, debt=300.0, equity=200.0, growth={})
    assert [s[k] for k in ("market_cap", "ps", "ev_ebitda", "pb", "fcf_yield", "fcf_after_sbc_yield")] == [None] * 6
    assert s["operating_margin"] == pytest.approx(0.15) and s["dividend_yield"] == pytest.approx(1 / 80)
    assert s["sbc_share_of_fcf"] == pytest.approx(0.2) and s["payout"] == pytest.approx(0.25)


def test_stock_page_still_shows_a_company_with_no_share_count_and_says_why():
    # Visa reports shares only per class, converting to Class A at different rates, so none can be derived.
    import server
    server._cache.clear()
    facts = _facts()
    del facts["us-gaap"]["WeightedAverageNumberOfDilutedSharesOutstanding"]
    status, body = server.handle_stock("ticker=tst", lambda t: ("Test Co", facts), lambda t: (50.0, "now"), lambda t: {})
    assert status == 200, body
    assert body["shares"] is None and body["summary"]["market_cap"] is None and "share count" in body["shares_note"]


# --- Insider trades (Form 4) ---

def _form4(trades, issuer=7, owners=("Doe Jane",), relation="<isOfficer>1</isOfficer><officerTitle>CFO</officerTitle>", plan="0"):
    """A Form 4 from (date, code, shares, price or None) trades."""
    owner = "".join(f"<reportingOwner><reportingOwnerId><rptOwnerName>{o}</rptOwnerName></reportingOwnerId>"
                    f"<reportingOwnerRelationship>{relation}</reportingOwnerRelationship></reportingOwner>" for o in owners)
    rows = "".join(
        f"<nonDerivativeTransaction><securityTitle><value>Common Stock</value></securityTitle><transactionDate><value>{d}</value></transactionDate>"
        f"<transactionCoding><transactionCode>{c}</transactionCode></transactionCoding><transactionAmounts>"
        f"<transactionShares><value>{n}</value></transactionShares><transactionPricePerShare>"
        + (f"<value>{p}</value>" if p is not None else '<footnoteId id="F1"/>') +
        "</transactionPricePerShare></transactionAmounts></nonDerivativeTransaction>" for d, c, n, p in trades)
    return (f'<?xml version="1.0"?><ownershipDocument><issuer><issuerCik>{issuer:010d}</issuerCik></issuer>{owner}'
            f"<aff10b5One>{plan}</aff10b5One><nonDerivativeTable>{rows}</nonDerivativeTable></ownershipDocument>").encode()


def test_form4_adds_up_price_lines_and_ignores_grants_and_tax_withholding():
    from insiders import parse_form4
    f = parse_form4(_form4([("2026-12-14", "S", 100, 10), ("2026-12-14", "S", 300, 20), ("2026-12-15", "P", 5, 8),
                            ("2026-12-14", "A", 999, 0), ("2026-12-14", "F", 50, 10)], plan="true"))
    assert f["issuer"] == 7 and f["other"] == 2
    sale, buy = f["trades"]
    assert sale == {"date": "2026-12-14", "action": "sold", "shares": 400, "value": 7000, "price": 17.5,
                    "person": "Doe Jane", "role": "CFO", "plan": True, "security": "Common Stock"}
    assert buy["action"] == "bought" and buy["value"] == 40


def test_form4_without_a_price_has_no_value_rather_than_zero():
    from insiders import parse_form4
    t = parse_form4(_form4([("2026-12-14", "S", 100, 10), ("2026-12-14", "S", 100, None)]))["trades"][0]
    assert t["shares"] == 200 and t["value"] is None and t["price"] is None


def test_form4_names_joint_filers_and_roles():
    from insiders import parse_form4
    f = parse_form4(_form4([("2026-12-14", "P", 1, 1)], owners=("Fund A", "Fund B", "Fund C"),
                           relation="<isDirector>true</isDirector><isTenPercentOwner>1</isTenPercentOwner>"))
    assert f["trades"][0]["person"] == "Fund A and 2 others" and f["trades"][0]["role"] == "Director, 10% owner"


def test_form4_keeps_share_classes_apart():
    # Berkshire's Class A costs 1,500 times its Class B: one average price for both would mean nothing.
    from insiders import parse_form4
    xml = _form4([("2026-12-14", "S", 1, 750000), ("2026-12-14", "S", 10, 500)]).replace(b"Common Stock", b"Class A", 1)
    assert [(t["security"], t["price"]) for t in parse_form4(xml)["trades"]] == [("Class A", 750000), ("Common Stock", 500)]


def test_form4_takes_the_job_title_from_the_remarks_when_the_filing_points_there():
    from insiders import parse_form4
    xml = _form4([("2026-12-14", "S", 1, 1)], relation="<isOfficer>1</isOfficer><officerTitle>See Remarks</officerTitle>")
    role = lambda remarks: parse_form4(xml.replace(b"</ownershipDocument>", remarks + b"</ownershipDocument>"))["trades"][0]["role"]
    assert role(b"<remarks>General Counsel</remarks>") == "General Counsel"
    assert role(b"<remarks>" + b"x" * 200 + b"</remarks>") == role(b"") == "Officer"  # a paragraph isn't a title


def _f4_table(*rows):
    return {"form": [r[0] for r in rows], "filingDate": [r[1] for r in rows], "accessionNumber": [r[2] for r in rows],
            "primaryDocument": ["xslF345X06/form4.xml"] * len(rows)}


def test_insider_trades_cover_six_months_of_this_companys_own_form4s():
    from datetime import date
    from insiders import insider_trades
    docs = {"0-1": _form4([("2026-12-14", "S", 100, 10)]), "0-2": _form4([("2026-12-10", "P", 10, 10)], owners=("Roe Al",)),
            "0-3": _form4([("2026-12-09", "S", 9, 9)], issuer=8),  # this company trading another company's shares
            "0-4": _form4([("2026-12-01", "M", 5, 1)])}
    recent = _f4_table(("4", "2026-12-15", "0-1"), ("10-Q", "2026-12-12", "0-9"), ("4", "2026-12-11", "0-2"),
                       ("4", "2026-12-10", "0-3"), ("4", "2026-12-02", "0-4"), ("4", "2026-12-01", "0-5"),
                       ("4", "2026-01-02", "0-6"))

    def get(url):
        assert "xsl" not in url  # that path is the styled HTML view, not the XML
        n = url.split("/")[-2]
        if n == "05":
            raise requests.ConnectionError("down")
        return docs[f"{n[0]}-{n[1]}"]
    r = insider_trades(7, recent, date(2026, 12, 22), get)
    assert [(t["date"], t["person"]) for t in r["trades"]] == [("2026-12-14", "Doe Jane"), ("2026-12-10", "Roe Al")]
    assert r["trades"][0]["url"].endswith("/7/01/xslF345X06/form4.xml")  # people get the readable view
    assert r["bought"] == {"value": 100, "people": 1, "unpriced": 0} and r["sold"] == {"value": 1000, "people": 1, "unpriced": 0}
    assert r["other"] == 1 and r["missed"] == 1 and r["since"] == "2026-06-25" and r["covers_from"] == "2026-06-25"


def test_insider_trades_say_how_far_back_they_go_when_there_are_too_many_filings():
    from datetime import date
    from insiders import insider_trades
    recent = _f4_table(*[("4", d, f"0-{i}") for i, d in enumerate(("2026-12-03", "2026-12-02", "2026-12-01"))])
    r = insider_trades(7, recent, date(2026, 12, 22), lambda u: _form4([("2026-12-01", "S", 1, 1)]), limit=2)
    assert len(r["trades"]) == 2 and r["covers_from"] == "2026-12-02"


def test_api_insiders_reports_errors_readably():
    import server
    server._submissions.clear()
    subs = lambda t: ("Test Co", 7, _f4_table())
    status, body = server.handle_insiders("ticker=tst", subs)
    assert status == 200 and body["trades"] == [] and body["name"] == "Test Co"
    assert server.handle_insiders("ticker=")[0] == 400

    def down(t):
        raise requests.ConnectionError("down")
    assert server.handle_insiders("ticker=other", down)[0] == 502


def test_a_year_the_filing_lacks_is_flagged_to_the_model_beside_the_question():
    import json
    from types import SimpleNamespace as NS
    import filing
    f = {"name": "Test", "filed": "2026-10-30", "url": "u", "text": "| 2026 | 2025 | 2024 |\nTotal net sales | 478,834 | 416,161 | 391,035"}
    assert "don't include 2014" in filing.year_hint("Revenue in fiscal year 2014?", f)
    assert filing.year_hint("Revenue in fiscal year 2023?", f) == ""  # recent: too costly to be wrong about
    unread = {**f, "text": "Fiscal 2026 net sales | 478,834"}
    assert filing.year_hint("Revenue in 2026?", unread) == "" and "2014" in filing.year_hint("Revenue in 2014?", unread)
    assert filing.year_hint("Revenue in fiscal year 2025?", f) == filing.year_hint("Revenue?", f) == ""
    sent = {}
    def generate(**kw):
        sent.update(kw)
        return NS(text=json.dumps({"parts": []}), usage_metadata=NS(prompt_token_count=1, cached_content_token_count=0))
    filing._ask_gemini(f, "Revenue in fiscal year 2014?", NS(models=NS(generate_content=generate)))
    assert "don't include 2014" in sent["config"]["system_instruction"]


def test_a_figure_rounded_the_way_filings_round_counts_as_right():
    from eval_quotes import matches_figure
    assert matches_figure("The allowance was $1.3 billion.", 1332e6)
    assert not matches_figure("The allowance was $1.4 billion.", 1332e6)
    assert not matches_figure("It spent $85.8 billion.", 86390e6)  # the programme's total, not the cash spent


def test_grader_accepts_nothing_spent_for_zero():
    from eval_hard import grade
    assert grade("figure", "The company did not spend any cash repurchasing its own shares.", [0])
    assert grade("figure", "It spent $0 on repurchases.", [0])
    assert not grade("figure", "The filing doesn't cover repurchases, so no cash figure can be given.", [0])
    assert not grade("figure", "It spent $599 million on repurchases.", [0])
    assert not grade("figure", "The company did not spend any cash repurchasing its own shares.", [599e6])


def test_grader_accepts_net_income_with_other_owners_share():
    from eval_hard import grade, truths
    a = lambda *v: [(f"{y - 1}-01-01", f"{y - 1}-12-31", x, "10-K") for y, x in zip((2024, 2025, 2026), v)]
    truth = truths(_company_facts(Revenues=a(900, 1000, 1100), NetIncomeLoss=a(90, 100, 120), ProfitLoss=a(95, 106, 129)), "2026-02-01")
    assert truth["net_income"] == [120, 129] and truth["then_prior"] == [100, 106] and truth["older_income"] == [90, 95]
    assert len(truth["then_change"]) == 2 and grade("percent", "It rose 20.0%.", truth["then_change"])
    assert not grade("percent", "It rose 29.0%.", truth["then_change"])  # one measure's year against the other's


def test_recent_forgets_old_and_excess_entries(monkeypatch):
    import recent
    clock = [0.0]
    monkeypatch.setattr(recent.time, "monotonic", lambda: clock[0])
    c = recent.Recent(2, 10, stale=100)
    c["a"], c["b"] = 1, 2
    assert c["a"] == 1  # used, so "b" is now the oldest
    c["c"] = 3
    assert "b" not in c and list(c) == ["a", "c"]
    clock[0] = 11
    assert "a" not in c and c.get("a") is None

    def down():
        raise requests.ConnectionError
    assert c.fetch("a", down) == 1  # better an old value than none while the source is down
    clock[0] = 101
    with pytest.raises(requests.ConnectionError):
        c.fetch("a", down)
    assert c.fetch("a", lambda: 5) == 5 and c["a"] == 5


def test_recent_fetches_once_for_requests_at_the_same_time():
    import time
    from concurrent.futures import ThreadPoolExecutor
    from recent import Recent
    c, calls = Recent(5, 60), []

    def slow():
        calls.append(1)
        time.sleep(0.05)
        return "x"
    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(lambda _: c.fetch("k", slow), range(8))) == {"x"}
    assert len(calls) == 1


KEY = "k" * 32


def test_the_server_refuses_to_open_up_without_a_proper_key():
    from access import problem
    assert problem("127.0.0.1", "") is None and problem("0.0.0.0", KEY) is None
    assert "ACCESS_KEY" in problem("0.0.0.0", "") and "ACCESS_KEY" in problem("0.0.0.0", "  ")
    assert "too short" in problem("0.0.0.0", "secret") and "too short" in problem("127.0.0.1", "secret")


def test_keys_links_and_cookies_give_the_right_role(tmp_path):
    from access import Access
    a = Access(KEY, tmp_path / "share.json")
    old = a.guest_code()
    assert a.enter(KEY) == "owner" and a.enter(old) == "guest"
    assert all(a.enter(x) is None for x in ("", "x", None, 5, ["k"], "\u00e9", KEY[:-1]))
    guest, owner = (f"access={a.cookie_value(r)}" for r in ("guest", "owner"))
    assert a.role(guest) == "guest" and a.role(owner) == "owner" and a.role("other=1; " + guest) == "guest"
    forged = guest.replace("guest", "owner")
    assert all(a.role(x) is None for x in (None, "", "access=owner", "access=", "access=\u00e9", "]]][;=", forged))
    new = a.replace_link()
    assert new != old and a.enter(old) is None and a.role(guest) is None and a.role(owner) == "owner"
    assert Access(KEY, tmp_path / "share.json").guest_code() == new  # survives a restart
    assert Access("j" * 32, tmp_path / "share.json").role(owner) is None  # a new key shuts everyone out
    (tmp_path / "share.json").write_text("{")
    assert Access(KEY, tmp_path / "share.json").guest_code() not in (old, new)  # never back to a replaced link


def test_no_key_means_no_lock():
    from access import Access
    a = Access("")
    assert a.role(None) == "owner" and a.enter("") is None


def test_ai_limit_counts_guests_within_the_total_and_starts_again_each_day():
    from access import DailyLimit
    day = [1]
    limit = DailyLimit(3, 1, lambda: day[0])
    limit.spend("guest")
    with pytest.raises(SystemExit, match="for guests"):
        limit.spend("guest")
    limit.spend("owner"); limit.spend("owner")
    with pytest.raises(SystemExit, match="used up"):
        limit.spend("owner")
    day[0] = 2
    limit.spend("guest")


@pytest.fixture
def online(monkeypatch, tmp_path):
    """The server as it runs on the internet. Calls it as (method, path, who, json) -> response."""
    import threading
    import server
    monkeypatch.setattr(server, "ACCESS", server.Access(KEY, tmp_path / "share.json"))
    monkeypatch.setattr(server, "AI_LIMIT", server.DailyLimit(5, 1))
    monkeypatch.setattr(server, "GUEST_REQUESTS", server.PerMinute(600))
    httpd = server.Server(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    session = requests.Session()
    session.trust_env = False

    def call(method, path, who=None, **kw):
        cookies = {"access": server.ACCESS.cookie_value(who)} if who else {}
        return session.request(method, f"http://127.0.0.1:{httpd.server_port}{path}", cookies=cookies, timeout=5, allow_redirects=False, **kw)
    yield call
    httpd.shutdown()
    httpd.server_close()


def test_strangers_get_nothing_but_the_entrance(online):
    import server
    for path in [*server.PAGES, *server.READS, "/themes.json", "/share", "/static/lightweight-charts.js", "/server.py", "/watchlists.json"]:
        r = online("GET", path)
        assert r.status_code == 401 and "data-ticker" not in r.text, path
    for path in ("/api/ask", "/api/share", "/api/watchlists"):
        assert online("POST", path, json={}).status_code == 401, path
    assert online("GET", "/healthz").text == "ok" and online("HEAD", "/healthz").status_code == 200
    assert online("GET", "/open").status_code == 200 and "Disallow: /" in online("GET", "/robots.txt").text


def test_a_link_lets_a_guest_in_to_look_but_not_change(online, monkeypatch):
    import server
    monkeypatch.setattr(server, "handle_watchlists", lambda: (200, {"Mine": ["AAPL"]}))
    monkeypatch.setattr(server, "handle_save_watchlists", lambda *a: (200, {"saved": True}))
    assert online("POST", "/api/open", json={"code": "wrong"}).status_code == 401
    assert online("POST", "/api/open", json=["x"]).status_code == 401
    r = online("POST", "/api/open", json={"code": server.ACCESS.guest_code()}, headers={"X-Forwarded-Proto": "https"})
    cookie = r.headers["Set-Cookie"]
    assert r.status_code == 200 and "HttpOnly" in cookie and "Secure" in cookie and "SameSite=Lax" in cookie
    assert "Secure" not in online("POST", "/api/open", json={"code": KEY}).headers["Set-Cookie"]
    assert 'data-role="guest"' in online("GET", "/insights", "guest").text and "/share" not in online("GET", "/insights", "guest").text
    assert "/share" in online("GET", "/insights", "owner").text
    assert online("GET", "/api/watchlists", "guest").json() == {} and online("GET", "/api/watchlists", "owner").json() == {"Mine": ["AAPL"]}
    assert online("POST", "/api/watchlists", "guest", json={}).status_code == 403
    assert online("POST", "/api/share", "guest", json={"replace": True}).status_code == 403 and online("GET", "/share", "guest").status_code == 404
    assert online("POST", "/api/watchlists", "owner", json={}).json() == {"saved": True}
    code = online("POST", "/api/share", "owner", json={}).json()["code"]
    assert code == server.ACCESS.guest_code() != online("POST", "/api/share", "owner", json={"replace": True}).json()["code"]
    assert online("POST", "/api/share", "owner", data="{}").status_code == 415


def test_guests_ai_questions_are_limited(online, monkeypatch):
    import server
    monkeypatch.setattr(server, "ask", lambda f, q, history=(): {"parts": []})
    server._filings["TST"] = {"name": "Test Co", "filed": "2026-11-03", "url": "u", "text": "t"}
    question = {"ticker": "TST", "q": "Revenue?"}
    assert online("POST", "/api/ask", "guest", json=question).status_code == 200
    r = online("POST", "/api/ask", "guest", json=question)
    assert r.status_code == 400 and "limit for guests" in r.json()["error"]
    assert online("POST", "/api/ask", "owner", json=question).status_code == 200


def test_guests_requests_are_limited(online, monkeypatch):
    import server
    monkeypatch.setattr(server, "GUEST_REQUESTS", server.PerMinute(0))
    assert online("GET", "/api/screen", "guest").status_code == 429
    assert online("GET", "/insights", "guest").status_code == 200


def test_faults_and_odd_numbers_still_give_the_page_json(online, monkeypatch):
    import server

    def broken(q, role):
        raise KeyError("surprise")
    monkeypatch.setitem(server.READS, "/api/stock", broken)
    monkeypatch.setitem(server.READS, "/api/dcf", lambda q, role: (200, {"a": [float("nan"), 1.5], "b": float("inf"), "long": "x" * 2000}))
    r = online("GET", "/api/stock?ticker=X", "owner")
    assert r.status_code == 500 and "Something went wrong" in r.json()["error"]
    r = online("GET", "/api/dcf", "owner")
    assert r.json()["a"] == [None, 1.5] and r.json()["b"] is None and r.headers["Content-Encoding"] == "gzip"
    assert "frame-ancestors 'none'" in r.headers["Content-Security-Policy"]
    assert online("POST", "/api/ask", "owner", data=b"x" * 70_000).status_code == 413


@pytest.mark.parametrize("ticker", ["../x", "A/B", "A?x=1", "<b>", "%00", "TOOLONGTICKER", "\u00e9"])
def test_what_cannot_be_a_ticker_never_reaches_an_address(ticker):
    from urllib.parse import quote
    import server

    def fail(*a):
        raise AssertionError("asked for it")
    q = "ticker=" + quote(ticker)
    assert server.handle_stock(q, fail, fail, fail)[0] == server.handle_query(q, fail, fail)[0] == server.handle_candles(q, fail)[0] == 400
    assert server.handle_earnings(q, fail, fail)[0] == server.handle_insiders(q, fail)[0] == server.handle_brief(q, fail, fail, fail)[0] == 400
    assert all(v is None for v in server.handle_prices("tickers=" + quote(ticker), fail)[1].values())


def test_a_price_feed_that_answers_in_html_is_an_outage_not_a_bad_request():
    import server

    def html(t):
        raise requests.JSONDecodeError("Expecting value", "<html>", 0)
    company = lambda t: ("Test Co", _facts())
    for status, body in (server.handle_stock("ticker=TST", company, html), server.handle_query("ticker=TST", company, html)):
        assert status == 502 and "Expecting value" not in body["error"]
    # without the weekly prices everything but the small chart still shows
    status, body = server.handle_stock("ticker=TST", company, lambda t: (50.0, "now"), html)
    assert status == 200 and body["closes"] == {}


def test_extreme_numbers_get_a_message():
    import server
    company = lambda t: ("Test Co", {"us-gaap": BASE_GAAP | {"WeightedAverageNumberOfDilutedSharesOutstanding": _fy_shares(10)}, "dei": {}})
    status, body = server.handle_query("ticker=TST&price=50&growth=1e300&discount=0.09", company)
    assert status == 400 and "extreme" in body["error"]


def test_finnhub_gives_the_price_when_yahoo_refuses(monkeypatch):
    import price

    class Reply:
        def __init__(self, status, body):
            self.status_code, self.body = status, body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise requests.HTTPError(str(self.status_code))

        def json(self):
            return self.body
    asked = []

    def get(url, params=None, **kw):
        asked.append((url, params))
        return Reply(200, {"c": 261.74, "t": 1766780000}) if "finnhub" in url else Reply(429, {})
    monkeypatch.setattr(price.requests, "get", get)
    with pytest.raises(requests.HTTPError):
        price.fetch_price("BRK-B")
    monkeypatch.setenv("FINNHUB_API_KEY", "x")
    assert price.fetch_price("BRK-B") == (261.74, "2025-12-26 20:13 UTC") and asked[-1][1] == {"symbol": "BRK.B"}
    assert price.parse_finnhub_quote({"c": 0, "t": 0}) is None


def test_sec_requests_are_spaced_out(monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor
    import edgar
    at = []

    class Reply:
        def raise_for_status(self): pass
    monkeypatch.setattr(edgar.requests, "get", lambda *a, **k: at.append(time.monotonic()) or Reply())
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(edgar.sec_get, ["u"] * 6))
    assert max(at) - min(at) > 0.55  # eight a second


def test_slimmed_facts_keep_everything_the_app_reads():
    from edgar import slim
    row = {"start": "2025-01-01", "end": "2025-12-31", "val": 5, "form": "10-K", "filed": "2026-02-01", "accn": "a", "fy": 2025, "frame": "CY2025"}
    facts = {"us-gaap": {"Revenues": {"label": "Revenue", "units": {"USD": [row]}}}, "srt": {}}
    assert slim(facts) == {"us-gaap": {"Revenues": {"units": {"USD": [{k: row[k] for k in ("start", "end", "val", "form", "filed")}]}}}}


def test_the_host_file_sets_what_the_server_needs():
    from pathlib import Path
    text = Path(__file__).with_name("render.yaml").read_text(encoding="utf-8")
    assert "healthCheckPath: /healthz" in text and "key: ACCESS_KEY" in text and "key: BIND_HOST" in text
    assert "mountPath: /var/data" in text and "key: DATA_DIR\n        value: /var/data" in text
