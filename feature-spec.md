# Stock analysis platform: feature spec and MVP scope

Source: Qualtrim's public homepage and Terms of Service, read 2026-12-18. Nothing here comes from behind the login.

## 1. What Qualtrim offers (public claims)

Price: $9.99/month or $99/year, with a 7-day free trial. Both plans include every feature. They say over 10,000 users.

| # | Feature | What it does (per their site) |
|---|---------|-------------------------------|
| 1 | Stock dashboard | 15+ interactive charts per ticker: price, revenue, revenue by segment, EBITDA, free cash flow, EPS, net income, margins, key ratios. 30+ years of history. |
| 2 | Custom KPI charts | Company-specific metrics picked by hand by their team (the demo shows things like cloud operating margin, cloud backlog, weekly active users). |
| 3 | AI competitive analysis | AI-written competitive advantages and investment risks for each company. |
| 4 | DCF calculator | You enter a growth rate and a required return and get a fair value. |
| 5 | Earnings calendar | Upcoming earnings dates, with whether each company beat or missed estimates. |
| 6 | Earnings transcripts | Searchable call transcripts back to 2005, plus AI summaries (themes, guidance changes, management commentary). |
| 7 | Portfolio tracking | Unlimited portfolios, performance, dividends, sector breakdown, AI portfolio insights, multiple currencies. |
| 8 | Watchlists and alerts | Unlimited watchlists, price alerts, a 200-day moving average indicator, a news feed. |
| 9 | Dip Finder | Shows stocks that have fallen, as possible buys. |
| 10 | Market data | Live and after-hours prices, index tracking, insider trading. |
| 11 | Community | Discord access and episodes of the creator's show. These are about distribution, not software. |

**The data comes from a third party.** Their ToS names Financial Modeling Prep (FMP) as a licensor, so most of features 1, 5, 6, 8 and 10 are likely FMP's API with a good frontend on top. You can buy the same data from FMP yourself.

## 2. Terms of Service: what this means for "subscribe and reverse-engineer"

Their ToS explicitly prohibits:
- Reverse engineering, decompiling, or extracting source code or underlying data.
- Scraping or any automated retrieval without written consent.
- Using the Service's output or data "to operate a competing service".

**So subscribing in order to study the product for a clone would break the agreement you'd accept.** The risks are account termination and, in their words, possible legal action. Using it normally as an investor (for example, to get a feel for the UX) is fine, but don't use it as the blueprint or the data source. Everything you need for a better product is already public: the list above plus FMP's or SEC's docs.

## 3. Where you could beat it

Their weak spots (inferred from the feature list, not tested):
- **The DCF is a single-scenario calculator.** You enter one growth rate and get one number.
- **The AI is boilerplate per company.** It generates "moats and risks" but doesn't seem to answer *your* questions.
- **The KPI charts are hand-picked by their team**, which limits how many companies get them.
- **Nothing suggests sources are cited**, so you can't check where an AI claim came from.

Feature ideas, ranked by value to you as an AI-systems portfolio piece:
1. **Ask-a-filing chat (RAG over 10-K/10-Q/transcripts)** with citations down to the paragraph. This is the clearest AI-engineering showcase.
2. **Earnings diff.** Compare this quarter's call or filing to last quarter's: new risks, dropped guidance, tone shifts.
3. **Scenario DCF.** Bear, base and bull cases, a sensitivity grid, and a reverse DCF ("what growth does today's price imply?").
4. **Auto-extracted KPIs.** An LLM pulls segment and operating metrics out of filings, which replaces their manual team and scales to every ticker.
5. **Alert on fundamentals, not just price** (e.g. "FCF margin fell below 15%" or "new risk factor added").
6. **Peer comparison**: put 3–5 tickers on one chart.

## 4. Proposed MVP (2–3 weekends)

Scope: **one ticker page and a filing chat**. No portfolios, accounts or real-time data.

| Piece | Build | Data source |
|-------|-------|-------------|
| Ticker page | Price chart, plus 6 fundamentals charts (revenue, net income, EPS, FCF, margins, shares outstanding) over 10+ years | SEC EDGAR XBRL `companyfacts` API (free) + a free daily price source |
| Scenario DCF | Bear, base and bull cases, a sensitivity table, and a reverse DCF | Computed from the ticker data |
| Filing chat | Ask questions about the latest 10-K, with cited answers | EDGAR filings → chunk → embed → Claude |
| Earnings diff (stretch) | Compare two consecutive 10-Q risk sections | EDGAR |

Suggested stack: Python (FastAPI) backend, SQLite for cache, a simple React or plain HTML frontend, Claude API for the AI parts.

Why EDGAR first rather than FMP: it's free and authoritative, and the work of cleaning its data is itself something to discuss in interviews. Switch to FMP later (about $20–30/mo) if you need prices, estimates, or non-US companies.

## 5. Open decisions for you

1. Are you building for **learning and your portfolio** (EDGAR, focus on the AI features) or for **real users** (FMP, polish, accounts)?
2. Which killer feature should lead: filing chat, earnings diff, or scenario DCF?
3. Web app, or a local tool for your own investing?
