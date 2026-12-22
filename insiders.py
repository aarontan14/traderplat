"""Insider buying and selling: trades by a company's officers, directors and 10% owners, from SEC Form 4.

Only codes P and S (purchases and sales, on the open market or private) are shown. Most Form 4 lines are stock grants, option exercises and shares
withheld for tax, which say little about what the person thinks of the price; they're counted, not listed."""
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import requests

from edgar import HEADERS

ACTIONS = {"P": "bought", "S": "sold"}
DAYS = 180
LIMIT = 100  # filings read per company; each is its own request
_parsed: dict[str, dict] = {}  # XML address -> parsed filing; a filing never changes once it's filed


def fetch_xml(url: str) -> bytes:
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.content


def _yes(node, path: str) -> bool:
    return (node.findtext(path) or "").strip().lower() in ("1", "true")  # filers use both


def _number(node, path: str) -> float | None:
    text = (node.findtext(path) or "").strip()
    return float(text) if text else None


def _role(owner, remarks: str) -> str:
    rel = "reportingOwnerRelationship/"
    title = (owner.findtext(rel + "officerTitle") or "").strip()
    if "remarks" in title.lower():  # "See Remarks": use them if they're short enough to be a title
        title = remarks if len(remarks) <= 80 else ""
    parts = [title or "Officer"] if _yes(owner, rel + "isOfficer") else []
    parts += ["Director"] if _yes(owner, rel + "isDirector") else []
    parts += ["10% owner"] if _yes(owner, rel + "isTenPercentOwner") else []
    return ", ".join(parts) or "Other"


def parse_form4(xml: bytes) -> dict:
    """One filing's purchases and sales, one row per day, direction and share class: a large order is often filed as a dozen
    price lines. `price` is the average; it and `value` are None if any line leaves its price to a footnote."""
    root = ET.fromstring(xml)
    owners = root.findall("reportingOwner")
    names = [(o.findtext("reportingOwnerId/rptOwnerName") or "").strip() for o in owners]
    more = len(names) - 1  # a fund and its managers file one form for the same shares
    person = names[0] + (f" and {more} other{'s' if more > 1 else ''}" if more else "") if names else "Unknown"
    # The box covers the form as a whole, so on a form with several trades it needn't apply to every one.
    plan = _yes(root, "aff10b5One")
    role = _role(owners[0], (root.findtext("remarks") or "").strip()) if owners else "Other"
    groups: dict[tuple[str, str, str], list[tuple[float, float | None]]] = {}
    other = 0
    for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        action = ACTIONS.get((t.findtext("transactionCoding/transactionCode") or "").strip())
        shares = _number(t, "transactionAmounts/transactionShares/value")
        if action is None or not shares:
            other += 1
            continue
        day = (t.findtext("transactionDate/value") or "").strip()[:10]  # some add a time zone: 2026-12-14-05:00
        security = (t.findtext("securityTitle/value") or "").strip()
        groups.setdefault((day, action, security), []).append((shares, _number(t, "transactionAmounts/transactionPricePerShare/value")))
    trades = []
    for (day, action, security), lines in groups.items():
        shares = sum(n for n, _ in lines)
        value = sum(n * p for n, p in lines) if all(p for _, p in lines) else None
        trades.append({"date": day, "action": action, "shares": shares, "value": value,
                       "price": value / shares if value is not None else None,
                       "person": person, "role": role, "plan": plan, "security": security})
    return {"issuer": int(root.findtext("issuer/issuerCik") or 0), "trades": trades, "other": other}


def _total(trades: list[dict], action: str) -> dict:
    mine = [t for t in trades if t["action"] == action]
    return {"value": sum(t["value"] or 0 for t in mine), "people": len({t["person"] for t in mine}),
            "unpriced": sum(t["value"] is None for t in mine)}


def insider_trades(cik: int, recent: dict, today: date, get=fetch_xml, limit: int = LIMIT) -> dict:
    """Trades filed in the last 180 days, newest first, with totals. `covers_from` is later than `since` when a
    company has more filings than `limit`; `missed` counts filings that couldn't be read."""
    since = (today - timedelta(days=DAYS)).isoformat()
    rows = [(filed, acc, doc) for form, filed, acc, doc in
            zip(recent["form"], recent["filingDate"], recent["accessionNumber"], recent["primaryDocument"])
            if form == "4" and filed >= since]
    covers_from = rows[limit - 1][0] if len(rows) > limit else since

    def read(row):
        _, acc, doc = row
        folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/"
        url = folder + doc.split("/")[-1]  # primaryDocument is the styled HTML view; the XML is one folder up
        try:
            if url not in _parsed:
                _parsed[url] = parse_form4(get(url))
        except (requests.RequestException, ET.ParseError, ValueError):
            return None
        return _parsed[url], folder + doc
    with ThreadPoolExecutor(4) as pool:  # SEC allows 10 requests a second
        got = list(pool.map(read, rows[:limit]))
    # A company's list also holds Form 4s it filed itself, as a large owner of another company.
    own = [g for g in got if g and g[0]["issuer"] == cik]
    trades = sorted(({**t, "url": link} for f, link in own for t in f["trades"]), key=lambda t: t["date"], reverse=True)
    return {"trades": trades, "bought": _total(trades, "bought"), "sold": _total(trades, "sold"),
            "other": sum(f["other"] for f, _ in own), "missed": got.count(None), "since": since, "covers_from": covers_from}
