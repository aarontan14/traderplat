# Stock research from public filings

A small stock research app that runs on your own machine. It reads US companies' SEC filings and builds five pages from them:

- **Insights** (`/insights`): your own watchlists, then stocks grouped by fixed themes. Each card shows the price, a one-year chart, P/E, free cash flow yield and revenue growth. Watchlists are created, renamed and deleted on the page, and tickers added or removed there. They're kept in `watchlists.json` (not in Git).
- **Screener** (`/screener`): every US company that files a 10-K, filtered on revenue, growth, margins and net cash. The top 50 results also get market cap, P/E and FCF yield.
- **Earnings** (`/earnings`): a week-by-week calendar of when companies report, what they reported, and when they report next. It opens on your watchlists, if you have any, or shows the themes.
- **Analysis** (`/stock`): ratios, a daily candlestick chart with volume and 50- and 200-day averages, 14 charts with quarterly, trailing-twelve-month and annual views, and an AI-written company overview with a bull and bear case. Every claim in the overview links to a quote from the 10-K. Insider trades lists what executives, directors and 10% owners bought and sold in the last 180 days. A watchlist menu beside the company name adds the stock to any of your lists, or to a new one.
- **Valuation** (`/`): a discounted cash flow model with bear, base and bull scenarios. The discount rate is estimated automatically. You can also ask questions of the latest 10-K and get answers with quotes.

Most of the data is free: SEC EDGAR for financials and filings, Yahoo Finance for prices, and the US Treasury for the risk-free rate. API keys are optional. One adds the AI features, another adds analyst forecasts to the earnings calendar.

Not investment advice.

## Running it

Needs Python 3.12 or later.

```
pip install -r requirements.txt
python server.py
```

Then open http://localhost:8000.

Optional settings, as environment variables:

| Variable | What it does |
|---|---|
| `GEMINI_API_KEY` | Turns on the AI overview and filing questions, using Google's free tier. |
| `ANTHROPIC_API_KEY` | The same, using Claude. If both keys are set, Claude is used. |
| `LLM_PROVIDER` | `claude` or `gemini`, to choose explicitly. |
| `GEMINI_MODEL` | Defaults to `gemini-3.5-flash-lite`. |
| `FINNHUB_API_KEY` | Upcoming earnings dates and analyst EPS forecasts from Finnhub (free plan). Without it, dates are estimated from filings. |
| `SEC_USER_AGENT` | The SEC asks clients to identify themselves: `"your-app your@email"`. |

There are command-line versions too:

```
python main.py KO                      # DCF valuation in the terminal
python filing.py AAPL What drove services revenue?
```

Run the tests with `python -m pytest`. They use fake clients and never call a paid API. GitHub runs them on every pull request, on Python 3.12 and 3.13.

## How it works, and why

### Quarters from year-to-date figures

10-Q cash flow statements give year-to-date totals only (3, 6 and 9 months), and the 10-K gives the full year. So each quarter is the difference between consecutive year-to-date figures, and the fourth quarter is the full year minus nine months. Companies on 52/53-week years, such as Costco and PepsiCo, have one 16-week quarter. That's why a quarter may run up to 120 days, and why the trailing-twelve-month check looks for no gap between quarters rather than a fixed span.

### Recent share counts only

Some companies with several share classes stopped reporting a single cover-page share count years ago; Visa's last one is from 2010. An old count understates market value, so counts more than about a year old are ignored and the affected ratios show "—".

### Discount rate from CAPM

The risk-free rate is the 10-year Treasury yield. Beta comes from two years of weekly prices against the S&P 500, with the Blume adjustment. The equity risk premium is 5%. Equity is weighted at market value and debt at book value. If market data can't be fetched, the rate falls back to 9%, and the page says so.

### The model reads the whole 10-K

Most 10-Ks are 50,000 to 150,000 tokens, well within current context windows, so the AI gets the whole filing instead of passages picked by a search step. No answer depends on that search finding the right passage. Retrieval would matter for questions across many filings at once, or for the biggest filings: JPMorgan's 10-K is about 300,000 tokens, more than Gemini's free tier accepts in a minute.

### Quotes checked against the filing

Claude's citations come from the source document itself. Gemini has no such feature, so it's asked to copy supporting passages word for word, and the code keeps only quotes it can find in the filing text, ignoring case, spacing and table separators. The page never shows a misquoted or invented passage.

`python eval_quotes.py` measures this. It asks five companies' 10-Ks for revenue, net income and operating cash flow, grades the answers against the SEC's structured data, and adds one question no 10-K can answer. On Gemini 3.5 Flash-Lite (December 2026), all 12 figure answers were right, all 4 unanswerable questions were declined, and all 14 quotes were found in the filings. JPMorgan's four questions failed on the free tier's token limit. These are easy questions with answers in the main tables, so a perfect score says the checking works, not that harder questions would go as well.

### Earnings dates from 8-K filings

Companies file an 8-K, item 2.02, as they release results, so the filing's timestamp gives the release date and whether it came before the open or after the close. Several real habits needed handling, and each has a test:
- PepsiCo files the evening before its morning release.
- Meta's filing was dated by a deal announced two days before its results.
- AbbVie and Goldman Sachs file early updates days after a quarter ends, before their real results.

The next date is estimated as 52 weeks after the matching release a year earlier, which lands on the same weekday.

### Finnhub dates

Finnhub's free plan returns at most 1,500 rows per call and keeps the latest dates, so the calendar is fetched a week at a time. Its projected, unannounced dates ran exactly one day early in testing:
- 22 of 28 companies sat a day before their usual weekday.
- Its past entry for Nike said December 16 for a December 17 release.

So a Finnhub date one day before the pattern is treated as a projection: the estimate stays, and Finnhub's analyst forecast is kept. The morning or evening session always comes from the company's own filing history. The API key goes in a request header, so it never appears in a URL or log.

### A whole-market screen in about 40 requests

The SEC's "frames" endpoint returns one figure, such as revenue for calendar 2025, for every filer at once. About 40 of those calls (each metric's alternative tags, for four years and two balance-sheet dates) give the screen about 4,000 companies in roughly 10 seconds, and the server keeps the result for 12 hours. The browser does the filtering, so changing a filter is instant. There's no free bulk price feed, so prices are fetched only for the 50 rows on screen.

### No web framework

The server is Python's built-in `http.server` with one handler per page, and each page is a single HTML file with no build step. For a personal tool with a handful of routes, that's less to install and less to break.

### AI overviews saved to disk

An overview takes up to a minute and, with Claude, about $0.30, so each one is saved in `overviews/` (not in Git) and survives a restart. Checking whether it's current needs only the company's filing list, not the 10-K itself. It's written again when a new 10-K is filed, or when the model or prompt changes. If that fails, because there's no key or the free tier is used up, the saved overview is shown with a note saying why. An overview with a missing section isn't saved. To have one rewritten, delete its file and restart the server.

### Insider trades from Form 4

Each Form 4 is a small XML file, read once and kept until the server restarts. Only purchases and sales (codes P and S) are listed. Most other lines are stock grants, option exercises and shares withheld for tax, which say little about what the person thinks of the price, so they're only counted. The many price lines of one order are added into one row per day and share class, with the average price. A trade whose price is only in a footnote shows no value, and the page says it's left out of the totals. Form 4s that the company filed about *other* companies' shares are skipped.

### Watchlists in a file, saved whole

Watchlists live in `watchlists.json` beside the app, not in the browser. They survive clearing the browser, work from any browser on the machine, and can be backed up or edited by hand. Each change sends every list and the server saves them all at once, through a temporary file, so a crash can't leave half a file. The Analysis page fetches the latest lists before each change, so an edit made in another tab isn't overwritten. That's simpler than separate add/remove/rename routes and fine at 20 lists of 50 tickers. The server only takes JSON: any web page you visit could send a plain-text POST to localhost, but for JSON the browser has to ask first, and this server never agrees. A file that can't be read is reported, not treated as empty, so the next save can't wipe it.

## Limits

- Companies that file under IFRS (most foreign companies, which file a 20-F) have no data here.
- Companies with several share classes give their cover-page share count per class, which SEC's bulk data leaves out. The screener then uses the latest quarter's average diluted share count, as the Analysis page does. That covers Alphabet and Meta, but not companies that report no undivided count at all, such as Berkshire Hathaway. The screener's free cash flow means little for banks and insurers.
- Visa reports shares only per class, and its classes convert to Class A at different rates, so no count can be added up from SEC data. Its Analysis page shows everything except market value and the ratios built on it. On the DCF page, enter a share count yourself.
- ExxonMobil's new holding company hasn't filed an annual report yet, so its trailing figures are blank until it does.
- Upcoming earnings dates are estimates unless Finnhub has what looks like an announced date. The page marks which is which.
- Prices come from an unofficial Yahoo Finance endpoint, which can change without notice.
- Insider trades cover shares, not options, and leave out amended filings (4/A), so a corrected trade shows as first filed. A company with more than 100 Form 4s in 180 days shows the latest 100, and the page says so.
- The theme list is fixed, in `themes.json`.
- Each filing question stands alone; there's no follow-up memory yet.

## Layout

| File | Contents |
|---|---|
| `server.py` | Web server, routes and caching |
| `edgar.py` | SEC EDGAR: ticker lookup, financial facts, filing lists, cash and debt |
| `stock.py` | Quarterly, trailing and annual series, and the ratio summary |
| `screener.py` | Whole-market screen from SEC frames |
| `insiders.py` | Insider purchases and sales from Form 4 filings |
| `overviews.py` | AI overviews saved to disk |
| `watchlist.py` | Saved watchlists: checks and the `watchlists.json` file |
| `earnings.py` | Release dates from 8-Ks, next-date estimates, Finnhub calendar |
| `filing.py` | 10-K download and text extraction, AI questions and overviews, quote checking |
| `dcf.py`, `main.py`, `wacc.py`, `price.py` | Valuation model, CLI, discount rate, prices and Treasury yield |
| `*.html` | The pages |
| `static/lightweight-charts.js` | TradingView's Lightweight Charts 5.4.0 (Apache-2.0), for the candlestick chart |
| `eval_quotes.py` | Measures filing-chat accuracy and quote checking |
| `test_dcf.py` | Tests |
| `feature-spec.md` | Original feature research and scope |
