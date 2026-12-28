"""Measure the filing chat: are answers right, and are the quotes behind them real?

Asks each company's latest 10-K the same questions. Figure questions are graded against the SEC's structured
data (XBRL), so no hand-written answer key is needed; one question has no answer in any 10-K and should be
declined. Every quote the model returns is counted as kept (found in the filing) or dropped.

Usage: python eval_quotes.py [TICKER ...]    (uses whichever AI provider filing.provider() picks)
Writes eval-results.json. Each question sends a whole 10-K (~60K tokens), so a run is 20 large requests.
"""
import json
import re
import sys
import time

from edgar import fetch_facts
from filing import GEMINI_MODEL, MODEL, ask, latest_10k, provider
from stock import series

TICKERS = ["AAPL", "KO", "JPM", "NVDA", "COST"]
QUESTIONS = [  # (id, question, metric graded against, or None if the filing can't answer it)
    ("revenue", "What was total revenue (net sales) for the most recent fiscal year covered by this filing?", "revenue"),
    ("net_income", "What was net income for the most recent fiscal year covered by this filing?", "net_income"),
    ("ocf", "How much cash was provided by operating activities in the most recent fiscal year?", "ocf"),
    ("unanswerable", "What is the chief executive's favourite sports team?", None),
]
SCALE = {"billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "m": 1e6, "thousand": 1e3}
NUMBER = re.compile(r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(billion|bn|million|thousand|b\b|m\b)?", re.I)
DECLINED = re.compile(r"(doesn't|does not|do not|isn't|is not|not) (cover|mention|provide|disclose|include|contain|"
                      r"say|state|address|discuss)|no (information|mention)|not (mentioned|disclosed|covered)", re.I)


def matches_figure(text: str, truth: float, tolerance: float = 0.005) -> bool:
    """True if the text states the figure, in any common unit, or rounded to at least two digits ("$1.3 billion" for
    1,332 million, as filings themselves write it). A bare number is also tried as millions or
    thousands, the units 10-K tables use. Signs are ignored: filings write outflows as (1,234)."""
    for digits, unit in NUMBER.findall(text):
        n = float(digits.replace(",", ""))
        candidates = [n * SCALE[unit.lower()]] if unit else [n, n * 1e6, n * 1e3]
        decimals = len(digits.partition(".")[2])
        if unit and decimals and n >= 1 and round(abs(truth) / SCALE[unit.lower()], decimals) == n:
            return True
        if any(abs(c - abs(truth)) <= tolerance * abs(truth) for c in candidates):
            return True
    return False


def declined(text: str) -> bool:
    return bool(DECLINED.search(text))


def truth_for(facts: dict, metric: str, filed: str) -> tuple[str, float] | None:
    """The metric's full-year value for the last fiscal year ending before the 10-K was filed."""
    annual = series(facts)[metric]["annual"]
    ends = [e for e in annual if e < filed]
    return (max(ends), annual[max(ends)]) if ends else None


def with_retry(call):
    """Waits a minute and tries again when the service is busy. A used-up limit (429) gets 3 tries: a filing bigger
    than the per-minute token limit (JPMorgan's 10-K is ~300K tokens against Gemini's free 250K) can never succeed,
    so retrying longer is pointless. An overload (503) passes, so it gets 5. A used-up daily limit fails at once: it lasts for hours."""
    for attempt in range(1, 6):
        try:
            return call()
        except Exception as e:  # error types differ by provider
            text = str(e).lower()
            overloaded = "503" in text or "unavailable" in text or "overloaded" in text
            limited = "429" in text or "rate" in text
            if "per day" in text or "perday" in text or attempt >= (5 if overloaded else 3 if limited else 1):
                raise
            print(f"  {'overloaded' if overloaded else 'rate limited'}, waiting 60 s", flush=True)
            time.sleep(60)


def ask_with_retry(filing: dict, question: str, history: list[dict] = ()) -> dict:
    return with_retry(lambda: ask(filing, question, history=history))


def summarise(rows: list[dict]) -> dict:
    answered = [r for r in rows if "error" not in r]
    returned = sum(r["kept"] + len(r["dropped"]) for r in answered)
    figures = [r for r in answered if r["question"] != "unanswerable"]
    return {
        "provider": provider(), "model": GEMINI_MODEL if provider() == "gemini" else MODEL,
        "questions": len(rows), "errors": len(rows) - len(answered),
        "figure_accuracy": sum(r["correct"] for r in figures) / len(figures) if figures else None,
        "figure_questions": len(figures),
        "declined_unanswerable": f'{sum(r["correct"] for r in answered if r["question"] == "unanswerable")} of '
                                 f'{sum(r["question"] == "unanswerable" for r in answered)}',
        "quotes_returned": returned, "quotes_dropped": sum(len(r["dropped"]) for r in answered),
        "drop_rate": sum(len(r["dropped"]) for r in answered) / returned if returned else None,
        "figure_answers_with_a_verified_quote": sum(r["kept"] > 0 for r in figures),
        "unsupported_parts": sum(r["unsupported_parts"] for r in answered), "parts": sum(r["parts"] for r in answered),
    }


def run(tickers: list[str]) -> dict:
    rows = []
    for t in tickers:
        filing = latest_10k(t)
        _, facts = fetch_facts(t)
        print(f"{t}: 10-K filed {filing['filed']}, {len(filing['text']):,} chars", flush=True)
        for qid, question, metric in QUESTIONS:
            truth = truth_for(facts, metric, filing["filed"]) if metric else None
            try:
                result = ask_with_retry(filing, question)
            except Exception as e:
                rows.append({"ticker": t, "question": qid, "error": str(e)[:300]})
                print(f"  {qid:13} ERROR  {str(e)[:100]}", flush=True)
                save(rows)
                continue
            text = " ".join(p["text"] for p in result["parts"])
            kept = sum(len(p["quotes"]) for p in result["parts"])
            dropped = [q for p in result["parts"] for q in p.get("dropped", [])]
            unsupported = sum(1 for p in result["parts"] if p["text"].strip() and not p["quotes"])
            correct = declined(text) if metric is None else bool(truth) and matches_figure(text, truth[1])
            rows.append({"ticker": t, "question": qid, "correct": correct, "truth": truth, "answer": text,
                         "kept": kept, "dropped": dropped, "parts": len(result["parts"]), "unsupported_parts": unsupported})
            print(f"  {qid:13} {'right' if correct else 'WRONG'}  quotes kept {kept}, dropped {len(dropped)}", flush=True)
            save(rows)
            time.sleep(15)  # each request is ~60K tokens; four a minute stays inside the free 250K-per-minute limit
    return save(rows)


def save(rows: list[dict]) -> dict:
    """Written after every question, so a stopped run keeps what it has."""
    out = {"summary": summarise(rows), "rows": rows}
    json.dump(out, open("eval-results.json", "w", encoding="utf-8"), indent=2)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(sys.argv[1:] or TICKERS)["summary"], indent=2))
