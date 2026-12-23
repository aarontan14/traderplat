"""Earnings: when each company released results (from its SEC filings), what it reported, and when it's next expected."""
from collections import Counter
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from stock import _days

NEW_YORK = ZoneInfo("America/New_York")
FINNHUB = "https://finnhub.io/api/v1/calendar/earnings"
HOURS = {"bmo": "before open", "amc": "after close", "dmh": "during market"}
ROW_CAP = 1500  # Finnhub's free plan returns at most this many rows per call, keeping the latest dates


def _session(accepted_utc: str) -> tuple[str, str]:
    """New York date and market session of an SEC acceptance time (given in UTC)."""
    t = datetime.fromisoformat(accepted_utc.replace("Z", "+00:00")).astimezone(NEW_YORK)
    minutes = t.hour * 60 + t.minute
    when = "before open" if minutes < 9 * 60 + 30 else "after close" if minutes >= 16 * 60 else "during market"
    return t.date().isoformat(), when


def report_dates(recent: dict) -> list[dict]:
    """Results releases, newest first. A company files an 8-K with item 2.02 ("results of operations") as it
    releases results, so the filing's acceptance time says whether it came before the open or after the close.
    Some file the evening before a morning release (PepsiCo): then the event date is the release, before the open.
    Only filings within 3 days of the event count (a filing with several items is dated by its earliest event,
    as when Meta announced a deal two days before results); one filed later is an update, not the release."""
    out = []
    for form, items, event, accepted in zip(recent["form"], recent["items"], recent["reportDate"],
                                            recent["acceptanceDateTime"]):
        if form == "8-K" and "2.02" in items.split(","):
            day, when = _session(accepted)
            if -1 <= _days(event, day) <= 3:
                out.append({"date": event, "time": "before open"} if day < event else {"date": day, "time": when})
    return out


def next_report(reports: list[dict]) -> dict | None:
    """Expected next release: 52 weeks after the matching one a year earlier, which keeps the weekday, since
    companies hold a steady calendar. Without a year of history, 13 weeks after the last release.
    The session is the company's usual one, not that of a single release."""
    if not reports:
        return None
    last, usual = reports[0], Counter(r["time"] for r in reports).most_common(1)[0][0]
    for r in reversed(reports):  # oldest first, so the first match is the soonest
        d = (date.fromisoformat(r["date"]) + timedelta(weeks=52)).isoformat()
        if 45 < _days(last["date"], d) <= 140:
            return {"date": d, "time": usual, "estimated": True}
    return {"date": (date.fromisoformat(last["date"]) + timedelta(weeks=13)).isoformat(),
            "time": usual, "estimated": True}


def _year_earlier(values: dict[str, float], end: str) -> float | None:
    prior = [e for e in values if 350 <= _days(e, end) <= 380]
    return values[prior[-1]] if prior else None


def _yoy(values: dict[str, float], end: str) -> float | None:
    prior = _year_earlier(values, end)
    if end not in values or prior is None or prior <= 0:
        return None  # growth from a loss isn't meaningful
    return values[end] / prior - 1


def lopsided(revenue_yoy: float | None, eps_yoy: float | None) -> bool:
    """EPS at least halved or doubled, and sales moved less than a fifth as much, or the other way. Usually one of the two quarters holds a
    one-off: a lawsuit (Johnson & Johnson's $0.09), a write-down, a tax charge."""
    if revenue_yoy is None or eps_yoy is None:
        return False
    return revenue_yoy > eps_yoy / 5 if eps_yoy <= -0.5 else eps_yoy >= 1 and revenue_yoy < eps_yoy / 5


def with_results(reports: list[dict], s: dict) -> list[dict]:
    """Each results release (newest first) with the quarter it reported: the last quarter ending within 100 days
    before it. Figures come from the quarterly report (10-Q/10-K), so a release a few days old may have none yet.
    Drops 2.02 filings that aren't the release: ones within 10 days of the quarter's end, too soon for results
    (AbbVie's and Goldman's early updates), and any after the first for the same quarter."""
    rev, eps = s["revenue"]["quarterly"], s["eps"]["quarterly"]
    ends = sorted(set(rev) | set(eps))
    out, seen = [], set()
    for r in reversed(reports):  # oldest first, so the first filing for a quarter wins
        q = max((e for e in ends if 0 < _days(e, r["date"]) <= 100), default=None)
        if q and (_days(q, r["date"]) < 10 or q in seen):
            continue
        seen.add(q)
        r = r | {"quarter_end": q, "revenue": rev.get(q), "revenue_yoy": _yoy(rev, q) if q else None,
                 "eps": eps.get(q), "eps_yoy": _yoy(eps, q) if q else None}
        out.append(r | ({"eps_year_earlier": _year_earlier(eps, q)} if lopsided(r["revenue_yoy"], r["eps_yoy"]) else {}))
    return out[::-1]


def report_url(cik: int, recent: dict, quarter_end: str) -> str | None:
    """The 10-Q or 10-K for a quarter. Its date can be a few days off the quarter's in the data."""
    for form, period, accession, document in zip(recent["form"], recent["reportDate"], recent.get("accessionNumber", []),
                                                 recent.get("primaryDocument", [])):
        if form in ("10-Q", "10-K") and document and abs(_days(period, quarter_end)) <= 7:
            return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{document}"
    return None


def _page(start: str, end: str, key: str) -> list[dict]:
    """One Finnhub call. The key goes in a header, not the URL, so it can't leak into logs that print URLs."""
    r = requests.get(FINNHUB, params={"from": start, "to": end}, headers={"X-Finnhub-Token": key}, timeout=20)
    r.raise_for_status()
    return r.json().get("earningsCalendar") or []


def _rows(start: str, end: str, key: str) -> list[dict]:
    """All rows for a range, halving it while a call comes back full (it drops the earliest dates)."""
    rows = _page(start, end, key)
    if len(rows) >= ROW_CAP and start < end:
        mid = date.fromisoformat(start) + timedelta(days=_days(start, end) // 2)
        return _rows(start, mid.isoformat(), key) + _rows((mid + timedelta(days=1)).isoformat(), end, key)
    return rows


def fetch_calendar(start: str, end: str, key: str) -> dict[str, dict]:
    """Upcoming releases from Finnhub, by symbol, fetched a week at a time: every company in one pass,
    about 15 calls for 100 days. A whole-range call would hit the row cap and lose the nearest weeks."""
    rows, day, last = [], date.fromisoformat(start), date.fromisoformat(end)
    while day <= last:
        week_end = min(day + timedelta(days=6), last)
        rows += _rows(day.isoformat(), week_end.isoformat(), key)
        day = week_end + timedelta(days=1)
    return parse_calendar({"earningsCalendar": rows})


def parse_calendar(body: dict) -> dict[str, dict]:
    """Each symbol's soonest entry."""
    out = {}
    for e in sorted(body.get("earningsCalendar") or [], key=lambda e: e["date"]):
        out.setdefault(e["symbol"], e)
    return out


def from_calendar(entry: dict | None, reports: list[dict], estimate: dict | None) -> dict | None:
    """The next release from a Finnhub entry, if it's after the last reported one; else the SEC estimate.
    Finnhub doesn't say which dates companies have confirmed, so the page credits the source, not certainty.
    The session comes from the company's filed history when there is one: companies almost never switch, and
    Finnhub's hour on a projected date can be wrong (it had JPMorgan, always before the open, after the close)."""
    if not entry or (reports and entry["date"] <= reports[0]["date"]):
        return estimate
    if estimate and _days(entry["date"], estimate["date"]) == 1:
        # Finnhub's projected (unannounced) dates ran one day early in testing: 22 of 28 companies sat exactly a day
        # before their 52-week date, and Nike's past entry said Dec 16 for a Dec 17 release. Keep the estimate.
        return estimate | {"eps_estimate": entry.get("epsEstimate"), "revenue_estimate": entry.get("revenueEstimate")}
    when = estimate["time"] if estimate else HOURS.get(entry.get("hour"), "after close")
    return {"date": entry["date"], "time": when, "estimated": False,
            "source": "Finnhub", "eps_estimate": entry.get("epsEstimate"), "revenue_estimate": entry.get("revenueEstimate")}
