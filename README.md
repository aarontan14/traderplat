# Stock research from public filings

[![Tests](https://github.com/aarontan14/traderplat/actions/workflows/tests.yml/badge.svg)](https://github.com/aarontan14/traderplat/actions/workflows/tests.yml)

A stock research app that runs on your own machine and is built on US companies' SEC filings. It covers about 4,600 companies, values them with a cash flow model, and answers questions about their annual reports with quotes you can check. It's Python with no web framework, and pages with no build step.

![Analysis page for Coca-Cola: ratios, a daily price chart with moving averages, and quarterly charts](docs/analysis.png)

## What it does

| | |
|---|---|
| ![Insights page showing a watchlist of six stocks](docs/insights.png) | ![Earnings page showing one week of reports](docs/earnings.png) |
| **Insights** (`/insights`): your watchlists, then stocks grouped by theme. Each card shows the price, a one-year chart, P/E, free cash flow yield and revenue growth. Watchlist cards also show the cash flow model's estimate, from bear to bull. | **Earnings** (`/earnings`): when companies report, what they reported and when they report next. EPS swings far out of line with sales are marked as possible one-offs, with a link to the report. It opens on your watchlists, if you have any. |
| ![Screener page with filters and a table of companies](docs/screener.png) | ![Valuation page for Coca-Cola with bear, base and bull cases](docs/valuation.png) |
| **Screener** (`/screener`): companies that file a 10-K, filtered on revenue, growth, margins and net cash. The top 50 results also get market cap, P/E and FCF yield. | **Valuation** (`/`): a discounted cash flow model with bear, base and bull cases and an estimated discount rate. You can also ask questions of the latest 10-K, and follow up on the answers. |

**Compare** (`/compare`): up to four companies side by side, with total return on one chart and a table of ratios and value estimates.

![Compare page showing Coca-Cola, PepsiCo and McDonald's](docs/compare.png)

**Analysis** (`/stock`), at the top of this page, also has 14 charts with quarterly, trailing-twelve-month and annual views, an AI-written overview with a bull and bear case, and insider trades from the last 180 days:

![Insider trades table for Coca-Cola](docs/insiders.png)

Most of the data is free: SEC EDGAR for financials and filings, Yahoo Finance for prices, and the US Treasury for the risk-free rate. API keys are optional. One adds the AI features, another adds analyst forecasts to the earnings calendar.

Not investment advice.

## Can you trust the AI's answers?

Mostly, and the exceptions are the interesting part. Answers are graded automatically against the figures companies file with the SEC as structured data, so nobody has to mark them by hand.

**Every quote is checked.** Claude's citations come from the source document itself. Gemini has no such feature, so it's asked to copy supporting passages word for word, and the code keeps only quotes it can find in the filing, ignoring case, spacing and table separators.

**Easy questions: a perfect score, which says little.** `eval_quotes.py` asks five companies' 10-Ks for revenue, net income and operating cash flow, plus one question no 10-K can answer. Gemini 3.5 Flash-Lite (December 2026) got all 12 figures right, declined all 4 unanswerable questions, and all 14 of its quotes were in the filings. JPMorgan's four questions failed because its 10-K exceeds the free tier's token limit.

**Harder questions: 24 and 26 out of 30.** `eval_hard.py` asks for figures from the notes and a calculation, and sets traps, such as the CEO's pay, which 10-Ks leave to another document. These are two runs of the same prompt on Apple, Coca-Cola and NVIDIA, before the grading fix below. Reading the wrong answers taught more than the score:

- **A real quote can support a wrong answer.** Asked for Apple's 2014 revenue, which its 2026 10-K doesn't contain, the model gave the 2024 figure and quoted the genuine table row. The quote check proves a passage exists, not that it answers the question.
- **Similar figures get mixed up.** For NVIDIA it gave long-term lease liabilities instead of the total, and share repurchases as described in the text instead of the cash paid.
- **The grader can be wrong too.** NVIDIA's 10-K says revenue was "Up 65%". The model said so and was marked wrong, because the exact figure is 65.47%. The grader now accepts correct rounding.

**New questions: 91 out of 104, with two clear weak spots.** Because the first ten questions had become too easy, `eval_hard.py` now adds calculations, older columns, similar-looking note figures and follow-up conversations. One run on five companies (Gemini 3.5 Flash-Lite, December 2026) got every note figure and plain follow-up right. Of the 13 misses:

- **Nine were refusals to calculate.** It found both cash flow figures, then said the filing "doesn't cover" the difference between them or the percentage change. The prompt told it to use only the filing, and it took that too literally.
- **Four gave 2024's figure for 2014.** Asked for a year the filing leaves out, it relabelled the closest-looking column.
- **It didn't repeat a planted mistake.** Given a wrong earlier answer for net income, it never used the wrong figure, though it also declined to work out the margin.

**A loop that improves the prompt, and distrusts its own results.** `improve_prompt.py` has the model rewrite its instructions from its mistakes, then scores each rewrite. The two-point spread above is as large as many real gains, so a rewrite must win by two points in two separate runs without falling for more traps. The winner is then tested on Costco and Microsoft, which the loop never trains on, and is dropped if it does worse there. It runs unattended, so it can change only the prompt file, never commits, runs only on Gemini, and rejects any rewrite that names a training company or contains a long number.

**A warning for the mistake no rewrite fixed.** The loop's best prompt still gave 2024's figure for 2014, with a genuine quote beside it. So the app checks: if a question names a year outside the filing's yearly figures, and the answer gives figures but no quote mentions that year, the page says to check the year. Replayed over 587 saved answers from five companies, it flagged all 31 wrong-year answers and none of the others. Those answers cover only a few missing years, so other questions may do less well.

**Its first full run kept nothing.** On the same 30 questions the starting prompt scored 26 and 28 (after the grading fix), and four rewrites scored 27, 27, 26 and 28, so none could be told apart from luck. With the better run at 28, only a perfect score would have won, so these questions are now too few to show a small gain. One mistake survived every prompt: Apple's 2014 revenue, where the model gives the 2024 figure. It declined the other five of the six traps in both starting runs.

**Its second run found a better prompt.** Aimed at the weak spots above, it added two instructions: work out differences, ratios and percentages from the filing's figures, and use no memory or outside figures.

| | Before | After |
|---|---|---|
| Training companies, two runs, out of 48 | 33 and 35 | 40 and 43 |
| Costco and Microsoft, one run, out of 61 | 49 | 52 |
| Trick questions declined there, out of 10 | 6 | 6 |

The gain on companies it never trained on is small, and each prompt had one run there, so the training runs are the stronger evidence. It now does most calculations it used to refuse, but often still wouldn't work out a margin after a planted wrong answer, and still gave 2024's figure for 2014.

**Then the leftover mistakes, one at a time.** Three changes, written by hand after reading the wrong answers:

- **Missing years.** The code reads which years the filing's tables cover. If a question names an earlier one, a note sent beside the question says the filing doesn't include it. The warning above stays as a second check.
- **Wrong earlier answers.** In a follow-up, the model is told to correct an earlier figure that doesn't match the filing.
- **Similar-looking figures.** The prompt now says to take cash spent from the cash flow statement, and to give a total when asked for one, not a part.

Costco's and Microsoft's wrong answers had been read by then, so the final test moved to two unseen companies, Procter & Gamble and Home Depot:

| | Before | After |
|---|---|---|
| Training companies, two runs, out of 48 | 40 and 43 | 47 and 46 |
| Procter & Gamble and Home Depot, one run, out of 60 | 54 | 58 |
| Trick questions declined there, out of 10 | 8 | 10 |

At first the second row read 49 and 55. The grader had marked "did not spend any cash" wrong because it wasn't "$0", which hurt only the old prompt, and had rejected Procter & Gamble's own "net earnings", which include other owners' share of its subsidiaries. Both were fixed and every answer regraded, which made the gain smaller. All the scores are from Gemini 3.5 Flash-Lite in December 2026.

Two mistakes remain. Lease totals still go wrong: for NVIDIA it gives only the long-term part, and in one of two runs for Apple it included finance leases. For Procter & Gamble it gives the company's own "adjusted" free cash flow, even when the question spells out the plain definition.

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

| `DATA_DIR` | Where watchlists, AI overviews and the saved screen are kept. Defaults to the app's folder. |
| `PORT` | Defaults to 8000. |
| `BIND_HOST`, `ACCESS_KEY`, `AI_DAILY_LIMIT`, `GUEST_AI_DAILY_LIMIT` | For [putting it online](#putting-it-online). |

There are command-line versions too:

```
python main.py KO                      # DCF valuation in the terminal
python filing.py AAPL What drove services revenue?
```

Run the tests with `python -m pytest`. They use fake clients and never call a paid API. GitHub runs them on every pull request, on Python 3.12 and 3.13.

## Putting it online

On your own computer only that computer can open the app. `render.yaml` puts it on [Render](https://render.com) with a public address, behind a key:

1. In Render's dashboard, choose **New > Blueprint** and pick this repository. It uses a paid plan, because the free one has no permanent disk and would lose your watchlists.
2. Fill in `GEMINI_API_KEY` and `SEC_USER_AGENT` when asked. `FINNHUB_API_KEY` is optional, but it gives the app a second source for prices.
3. When it's running, copy `ACCESS_KEY` from the service's **Environment** page. Open the app's address and enter it.
4. Choose **Share this app** at the bottom of any page to get a guest link.

Any other host works too, if it runs Python and has a permanent disk. Set `BIND_HOST=0.0.0.0`, `DATA_DIR` to a folder on the disk, and `ACCESS_KEY` to a long random text. Without a key of at least 20 characters the server refuses to start.

| | Owner | Guest | Anyone else |
|---|---|---|---|
| Look at the pages | Yes | Yes | No |
| Watchlists | See and change | Hidden | No |
| AI questions and new overviews a day | 200 in all (`AI_DAILY_LIMIT`) | 50 of those, shared (`GUEST_AI_DAILY_LIMIT`) | No |

**Replace link** on the Share page shuts out everyone who used the old one. Changing `ACCESS_KEY` shuts out everyone, you included.

## How it works, and why

### Quarters from year-to-date figures

10-Q cash flow statements give year-to-date totals only (3, 6 and 9 months), and the 10-K gives the full year. So each quarter is the difference between consecutive year-to-date figures, and the fourth quarter is the full year minus nine months. Companies on 52/53-week years, such as Costco and PepsiCo, have one 16-week quarter. That's why a quarter may run up to 120 days, and why the trailing-twelve-month check looks for no gap between quarters rather than a fixed span.

### Recent share counts only

Some companies with several share classes stopped reporting a single cover-page share count years ago; Visa's last one is from 2010. An old count understates market value, so counts more than about a year old are ignored and the affected ratios are left blank.

### Discount rate from CAPM

The risk-free rate is the 10-year Treasury yield. Beta comes from two years of weekly prices against the S&P 500, with the Blume adjustment. The equity risk premium is 5%. Equity is weighted at market value and debt at book value. If market data can't be fetched, the rate falls back to 9%, and the page says so.

### The model reads the whole 10-K

Most 10-Ks are 50,000 to 150,000 tokens, well within current context windows, so the AI gets the whole filing instead of passages picked by a search step. No answer depends on that search finding the right passage. Retrieval would matter for questions across many filings at once, or for the biggest filings: JPMorgan's 10-K is about 300,000 tokens, more than Gemini's free tier accepts in a minute.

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

### A whole-market screen in about 260 requests

The SEC's "frames" endpoint returns one figure, such as revenue for calendar 2025, for every filer at once. About 160 of those calls (each metric's alternative tags, for four years and two balance-sheet dates), plus about 100 lookups to check doubtful profits, give the screen about 4,600 companies in roughly 30 seconds, within the SEC's limit of 10 a second, and the result is saved in `screen.json` (not in Git), so a restart shows it at once. After 12 hours it's still shown while a new one is built in the background. A change to the code that works out the figures discards it. The browser does the filtering, so changing a filter is instant. There's no free bulk price feed, so prices are fetched only for the 50 rows on screen.

### Checking the numbers against each other

The screener and the Analysis page get the same figures by different routes, so comparing them finds mistakes that neither shows alone. A check of 60 companies, mostly the largest, found 23 disagreements. A wider one covered the 360 largest by revenue, plus about 360 spread across the rest. Looking into them turned up real errors:

- The screener gave AT&T $11 billion of net cash. It has about $160 billion of net debt, filed under a tag the screener didn't read.
- Cardinal Health's P/E used 2016 earnings, and Johnson & Johnson's operating margin used 2015 profit, because each company had stopped using a tag and the app took the newest figure it could find.
- Chevron, Procter & Gamble and Target showed $0 of cash.
- About 500 companies, among them Valero, TJX and Truist, were missing from the screener because they report revenue under tags it didn't read. Many smaller banks tag no total at all, only the fees that count as contract revenue, so theirs is now net interest plus fees.
- FedEx's profit showed as zero in the screener, and The RealReal's as $42 billion instead of a $42 million loss. SEC's bulk data gives the latest filing's figure, which for net income is often the proxy statement's, and many of those have the wrong units or sign. The screener now takes profit from the annual report.
- Booking's P/E came out at 0.9, because a 25-for-1 split left its trailing year mixing old and new earnings per share. Filings restate only the periods they compare with, so the app now takes each company's splits from Yahoo and applies them to every figure filed earlier. That also covers a split since the last filing, such as SanDisk's.
- About 50 screener profits had the wrong sign or were a thousand times out, because the SEC's newest figure for them came from a proxy statement (Middleby's loss showed as a profit). Any profit far from earnings per share times shares is now looked up in the 10-K.
- PACCAR's page set today's earnings against its 2018 balance sheet, the last one with a cash figure under the tag the app read.
- The screener counted missing capital spending as zero, so all of ConocoPhillips's operating cash flow looked free. That affected about 700 companies.

Now one rule works out cash and debt for every page. Ratios only combine figures for the same twelve months. A figure that can't be found is left blank: if a company pays enough interest to imply real borrowing but the data has no debt total, as with Oracle and Ford, its debt is unknown, not zero. Five disagreements remain, such as a small company whose filing overstates its revenue a thousandfold.

### No web framework

The server is Python's built-in `http.server` with one handler per page, and each page is a single HTML file with no build step. For a personal tool with a handful of routes, that's less to install and less to break.

### AI overviews saved to disk

An overview takes up to a minute and, with Claude, about $0.30, so each one is saved in `overviews/` (not in Git) and survives a restart. Checking whether it's current needs only the company's filing list, not the 10-K itself. It's written again when a new 10-K is filed, or when the model or prompt changes. If that fails, because there's no key or the free tier is used up, the saved overview is shown with a note saying why. An overview with a missing section isn't saved. To have one rewritten, delete its file and restart the server.

### Insider trades from Form 4

Each Form 4 is a small XML file, read once and then kept in memory. Only purchases and sales (codes P and S) are listed. Most other lines are stock grants, option exercises and shares withheld for tax, which say little about what the person thinks of the price, so they're only counted. The many price lines of one order are added into one row per day and share class, with the average price. A trade whose price is only in a footnote shows no value, and the page says it's left out of the totals. Form 4s that the company filed about *other* companies' shares are skipped.

### Value estimates on watchlist cards

Each watchlist card shows the base case from the cash flow model and the bear-to-bull range, because the middle figure alone would look more certain than the model is. The model leans cautious, taking the lower of two past growth rates, so an estimate well below the price is common and isn't a reason to sell. If a company can't be valued, the card says why: Intel's free cash flow after stock compensation averages below zero over three years, and the data has no usable free cash flow for JPMorgan. Themes don't show estimates, since each one costs an extra price request. The Treasury yield and S&P 500 history are fetched once an hour and shared, rather than once per stock.

### Comparing companies

A $90 stock and a $1,000 stock can't share a price axis, so the Compare chart shows each one's change since the same week, dividends included. It uses only weeks that every company has, so a recent listing shortens all the lines instead of joining late at 0%. The table doesn't mark a "best" figure: a low P/E or high debt can be good or bad depending on the business. Fiscal quarters end on different dates, so one row says when each company's latest one ended.

### A key and a link, not user accounts

One person owns this app and shows it to a few others, so accounts, passwords and a database would be more to get wrong than they're worth. The owner has a key and guests have a link. Both set a signed cookie, so the server stores no sessions, only which guest link is current. The link's secret sits after the `#`, which browsers don't send, so it isn't in the host's logs and chat apps that preview links don't use it. The server checks every request; hiding buttons from guests is only tidiness.

### Caches with limits

A server that runs for months can't keep everything it has read, and shouldn't show what it read last quarter. `recent.py` limits each cache by size and age, fetches a value once when several visitors want it together, and falls back on the last value if the source is down. With 50 companies requested at once, the server used 340 MB, which fits the smallest paid plan (512 MB). All requests to the SEC go through one queue at eight a second, because it blocks clients that make more than ten.

### Watchlists in a file, saved whole

Watchlists live in `watchlists.json` beside the app, not in the browser. They survive clearing the browser, work from any browser on the machine, and can be backed up or edited by hand. Each change sends every list and the server saves them all at once, through a temporary file, so a crash can't leave half a file. The Analysis page fetches the latest lists before each change, so an edit made in another tab isn't overwritten. That's simpler than separate add/remove/rename routes and fine at 20 lists of 50 tickers. The server only takes JSON: any web page you visit could send a plain-text POST to localhost, but for JSON the browser has to ask first, and this server never agrees. A file that can't be read is reported, not treated as empty, so the next save can't wipe it.

## Limits

- Companies that file under IFRS (most foreign companies) have no data here. Foreign companies that use US accounting rules do, but those filing a 20-F, such as Alibaba, get no market value: their US-listed shares can each stand for several ordinary ones, and that ratio isn't in SEC data.
- Companies with several share classes give their cover-page share count per class, which SEC's bulk data leaves out. The screener then uses the latest quarter's average diluted share count, as the Analysis page does. That covers Alphabet and Meta, but not companies that report no undivided count at all, such as Berkshire Hathaway. The screener's free cash flow means little for banks and insurers.
- Visa reports shares only per class, and its classes convert to Class A at different rates, so no count can be added up from SEC data. Its Analysis page shows everything except market value and the ratios built on it. On the DCF page, enter a share count yourself.
- Banks, card companies that take deposits, and insurers get no net cash figure or valuation, because their cash and bonds are matched by what they owe customers. A company whose total debt isn't in SEC's data, such as Ford, gets no valuation either.
- A few companies are missing from the screener because their revenue isn't under any total, such as APA and American Homes 4 Rent.
- Many large companies, such as Johnson & Johnson and IBM, have no operating income in SEC's data. The Analysis and Compare pages then show EBIT margin (profit before interest and tax) under that name. It isn't the same figure: at 81 large companies that report both, it was within two points for 62, but Alphabet's came out at 62% instead of 33%, because investment gains count. If interest is missing too, as for Eli Lilly, both stay blank.
- Stock-based compensation is blank for some companies, such as Caterpillar. The other tag they file it under disagreed with the usual one at 10 of 79 companies that use both, so the app doesn't substitute it.
- Free cash flow is blank where SEC's data has no capital spending figure, as for ConocoPhillips and Cigna.
- The valuation assumes past growth goes on, wherever it came from. Diamondback Energy grew by buying companies, so its estimate comes out at several times its price.
- When a company has spun off a business since its latest filing, as Corteva has, its figures still include that business and its price doesn't. The Analysis page says so, and there's no valuation until the next filing.
- Williams's revenue is too high (about $15 billion for 2025, not $12 billion), because it includes gas it resells at cost.
- SEC's data for several utilities, such as Duke Energy and NextEra, stops at March 2026. Their pages say so.
- ExxonMobil's new holding company hasn't filed an annual report yet, so its trailing figures are blank until it does.
- Upcoming earnings dates are estimates unless Finnhub has what looks like an announced date. The page marks which is which.
- Prices come from an unofficial Yahoo Finance endpoint, which can change without notice.
- When the app runs on a hosting company's server, Yahoo may turn it away, as it does some shared addresses. Current prices then come from Finnhub, if there's a key, but price charts and the Screener's prices stay blank, and valuations use a 9% discount rate.
- The daily AI limits are counted in memory, so a restart starts them again.
- Insider trades cover shares, not options, and leave out amended filings (4/A), so a corrected trade shows as first filed. A company with more than 100 Form 4s in 180 days shows the latest 100, and the page says so.
- The theme list is fixed, in `themes.json`.
- A filing chat remembers its last six questions, until you change company or reload the page.
- Every question sends the whole filing again. Gemini's free tier takes 250,000 tokens a minute, so after a long filing the next question can wait up to a minute; the page counts down and retries by itself.

## Layout

| File | Contents |
|---|---|
| `server.py` | Web server, routes and caching |
| `access.py`, `open.html`, `share.html` | The owner's key, the guest link and daily AI limits, for when the app is online |
| `recent.py`, `storage.py` | Caches with size and age limits, and where files are kept |
| `render.yaml` | Settings for putting it on Render |
| `edgar.py` | SEC EDGAR: ticker lookup, financial facts, filing lists, cash and debt |
| `stock.py` | Quarterly, trailing and annual series, and the ratio summary |
| `screener.py` | Whole-market screen from SEC frames |
| `saved_screen.py` | The screen saved to disk and refreshed in the background |
| `insiders.py` | Insider purchases and sales from Form 4 filings |
| `overviews.py` | AI overviews saved to disk |
| `watchlist.py` | Saved watchlists: checks and the `watchlists.json` file |
| `earnings.py` | Release dates from 8-Ks, next-date estimates, Finnhub calendar |
| `filing.py` | 10-K download and text extraction, AI questions and overviews, quote checking |
| `dcf.py`, `main.py`, `wacc.py`, `price.py` | Valuation model, CLI, discount rate, prices and Treasury yield |
| `*.html` | The pages |
| `static/lightweight-charts.js` | TradingView's Lightweight Charts 5.4.0 (Apache-2.0), for the candlestick chart |
| `eval_quotes.py`, `eval_hard.py` | Measure filing-chat accuracy and quote checking |
| `improve_prompt.py`, `prompts/` | The prompt-improvement loop, and the prompt it works on |
| `.github/workflows/tests.yml` | Runs the tests on GitHub |
| `docs/` | Screenshots for this page |
| `test_dcf.py` | Tests |
| `feature-spec.md` | Original feature research and scope |
