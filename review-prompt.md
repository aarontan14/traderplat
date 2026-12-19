# Review prompt: Scenario DCF web app

Use with one reviewer per lens (fund manager, software developer). Each reviewer reads the code, runs it, and reports gaps. Reviewers do **not** edit files; a single fixer applies changes afterwards so edits never collide.

---

## Context

A small stock valuation app in this folder:

| File | Role |
|---|---|
| `dcf.py` | DCF maths: two-stage growth (full for years 1–5, linear fade to terminal by year 10), Gordon terminal value, sensitivity grid, reverse DCF by bisection |
| `edgar.py` | Pulls SEC EDGAR XBRL "companyfacts" and derives inputs: FCF = operating cash flow − capex; normalized FCF = 3-yr average FCF margin × latest revenue; cash incl. marketable securities; debt; diluted shares |
| `main.py` | `analyse()` builds bear/base/bull scenarios (±5pp growth, ∓1pp discount, ±0.5pp terminal) and the CLI. Default growth = 5-yr revenue CAGR clipped to 0–20% |
| `server.py` | stdlib HTTP server on 127.0.0.1:8000; `GET /api/dcf?ticker&price&growth&discount&terminal&shares` returns JSON; caches EDGAR data per ticker |
| `index.html` | Single page: inputs, sliders that refetch on change, scenario tiles, reverse-DCF sentence, FCF bar chart, sensitivity heatmap |
| `test_dcf.py` | pytest suite (`python -m pytest -q`) |

How to exercise it:
- The server may already be running: `curl "http://localhost:8000/api/dcf?ticker=AAPL&price=250"`. If not, start it with `python server.py` in the background and stop that process when done.
- CLI: `python main.py MSFT --price 450`.
- Good test tickers: AAPL, MSFT, NVDA, GOOGL, AMZN, META, KO, COST, TSLA; V needs `--shares 1.96e9`; JPM and XOM fail on purpose.
- SEC asks for ≤10 requests/second; don't hammer it.

## Your lens

### Fund manager (buy-side analyst, 15 years running DCFs)
Judge whether a professional would trust the numbers. Check at least:
- **Cash-flow definition vs discounting vs bridge.** Is the FCF levered or unlevered? Is the discount rate consistent with it? Is the EV→equity bridge (cash, debt) consistent with that choice?
- **What's missing from FCF**: stock-based compensation, leases, acquisitions, working-capital swings, minority interests, pensions.
- **Inputs**: share count choice (weighted-average diluted vs period-end), stale or mismatched dates between FCF, balance sheet and shares, cash that is trapped or restricted.
- **Model mechanics**: fade design, terminal value as a share of total value, mid-year convention, scenario spreads (are bear/bull meaningful?), clipping of default growth, reverse DCF wording.
- **Presentation**: would anything on the page mislead a user (labels, implied precision, missing caveats, units)?
Spot-check at least three real companies against figures you can derive from the API output, and say whether each output is defensible.

### Software developer (senior backend + frontend)
Judge whether this is correct, robust and safe to run. Check at least:
- **Failure paths**: EDGAR down or slow, bad JSON, unknown ticker, price ≤ 0, nonsense query params, NaN/inf, division by zero, bisection limits.
- **Concurrency/UX races**: slider-driven requests returning out of order, stale UI state after errors or ticker changes.
- **Security**: XSS via `innerHTML` with data from SEC or the URL, request handling, bind address, user agent.
- **Correctness of extraction logic** in `edgar.py` (tag merging, `since` filtering, duplicate facts, 10-K/A amendments, fiscal years that are 52/53 weeks).
- **Tests**: important behaviour that has no test; tests that would pass even if the code were wrong.
- **Simplicity**: anything over-built or duplicated. (House rules: minimum code, no speculative features, surgical changes.)

## Rules
- **Evidence for every finding**: file:line, plus a reproduction (command and output) or a worked number. No finding without evidence.
- **Severity**: `critical` (wrong numbers a user would act on, crash, security hole), `major` (misleading or fragile in common cases), `minor` (polish).
- Say what is **fine**, briefly, so the fixer knows what not to touch.
- Don't edit any file. Don't install packages.

## Output format
```
## Findings (most severe first)
### [severity] Short title
- Where: file:line
- Evidence: …
- Why it matters: …
- Suggested fix: … (smallest change that solves it)

## Checked and fine
- …
```
Maximum 12 findings. Prefer fewer, well-evidenced ones.
