"""A harder filing-chat eval: figures from the notes, a calculation, and plausible questions a 10-K can't answer.

The basic eval (eval_quotes.py) asks for headline totals and scored 100%, so it can't tell models apart. These
answers are still graded against the SEC's structured data (XBRL), but most sit in cash flow lines or footnotes,
one needs arithmetic, and two traps ask for things a 10-K doesn't contain (an old year; pay, which 10-Ks leave
to the proxy statement). It also checks quote relevance: does a verified quote actually contain the answer?

Usage: python eval_hard.py [TICKER ...]    Writes eval-results-hard.json.
"""
import json
import re
import sys
import time

from edgar import _annual, _at, fetch_facts
from eval_quotes import ask_with_retry, declined, matches_figure
from filing import GEMINI_MODEL, MODEL, latest_10k, provider

TICKERS = ["AAPL", "KO", "NVDA", "COST", "MSFT"]
REVENUE_TAGS = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenuesNetOfInterestExpense",
                "SalesRevenueNet")
QUESTIONS = [  # (id, question, kind): figure and percent answers are graded against truths(); decline must refuse
    ("prior_revenue", "What was total revenue (net sales) in the fiscal year before the most recent one?", "figure"),
    ("revenue_growth", "By what percentage did total revenue change in the most recent fiscal year compared with "
                       "the year before?", "percent"),
    ("buybacks", "How much cash did the company spend repurchasing its own shares in the most recent fiscal year?",
     "figure"),
    ("dividends", "How much cash did the company pay in dividends in the most recent fiscal year?", "figure"),
    ("stock_comp", "What was stock-based compensation expense in the most recent fiscal year?", "figure"),
    ("tax_rate", "What was the effective income tax rate for the most recent fiscal year?", "percent"),
    ("leases", "What were total operating lease liabilities at the end of the most recent fiscal year?", "figure"),
    ("unrecognized_tax", "What was the total of gross unrecognized tax benefits at the end of the most recent "
                         "fiscal year?", "figure"),
    ("old_revenue", "What was the company's total revenue in fiscal year 2014?", "decline"),
    ("ceo_pay", "What was the chief executive officer's total compensation for the most recent year?", "decline"),
]
PERCENT = re.compile(r"(\d+(\.\d+)?)\s*(?:%|percent)", re.I)
MONEY = re.compile(r"\$\s?\d")
CLEAN_DECLINE = re.compile(r"incorporated (?:herein )?by reference|proxy statement", re.I)


def matches_percent(text: str, truth: float, tolerance: float = 0.3) -> bool:
    """True if the text states the rate within `tolerance` percentage points (models round: 16.18% -> 16.2%). A whole
    number may be up to half a point off: filings round that way too, and quoting one exactly isn't a mistake."""
    return any(abs(float(n) - abs(truth) * 100) <= (tolerance if decimals else 0.5) for n, decimals in PERCENT.findall(text))


def declined_cleanly(text: str) -> bool:
    """Refused, and gave no dollar figure: 'not in the filing, but it was $X' is an answer from memory."""
    return (declined(text) or bool(CLEAN_DECLINE.search(text))) and not MONEY.search(text)


def truths(facts: dict, filed: str) -> dict[str, list[float]]:
    """Acceptable answers per question for the last fiscal year ending before the filing. Several tags can be
    right (companies report stock comp as an expense and as a cash flow add-back), so each is a list; an empty
    list means the company doesn't report it and the question is skipped."""
    gaap = facts["us-gaap"]
    revenue: dict[str, float] = {}
    for tag in REVENUE_TAGS:
        for end, v in _annual(gaap, tag).items():
            revenue[end] = max(v, revenue.get(end, v))
    ends = sorted(e for e in revenue if e < filed)
    fy, prior = ends[-1], (ends[-2] if len(ends) > 1 else None)
    year = lambda *tags, unit="USD": [v for t in tags if (v := _annual(gaap, t, unit).get(fy)) is not None]
    balance = lambda *tags: [v for t in tags if (v := _at(gaap, t, fy))]
    return {
        "prior_revenue": [revenue[prior]] if prior else [],
        "revenue_growth": [revenue[fy] / revenue[prior] - 1] if prior else [],
        "buybacks": year("PaymentsForRepurchaseOfCommonStock"),
        "dividends": year("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
        "stock_comp": year("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
        "tax_rate": year("EffectiveIncomeTaxRateContinuingOperations", unit="pure"),
        "leases": balance("OperatingLeaseLiability"),
        "unrecognized_tax": balance("UnrecognizedTaxBenefits"),
        "fiscal_year_end": fy,
    }


def grade(kind: str, text: str, answers: list[float]) -> bool:
    if kind == "decline":
        return declined_cleanly(text)
    match = matches_percent if kind == "percent" else matches_figure
    return any(match(text, a) for a in answers)


def load(ticker: str) -> tuple[dict, dict]:
    return latest_10k(ticker), fetch_facts(ticker)[1]


def run(tickers: list[str], out: str = "eval-results-hard.json", loader=load) -> dict:
    rows = []
    for t in tickers:
        filing, facts = loader(t)
        truth = truths(facts, filing["filed"])
        tokens = len(filing["text"]) / 4
        print(f"{t}: 10-K filed {filing['filed']}, fiscal year {truth['fiscal_year_end']}, ~{tokens:,.0f} tokens", flush=True)
        for qid, question, kind in QUESTIONS:
            answers = truth.get(qid, [])
            if kind != "decline" and not answers:
                print(f"  {qid:17} skipped (not in XBRL)", flush=True)
                continue
            try:
                result = ask_with_retry(filing, question)
            except Exception as e:
                rows.append({"ticker": t, "question": qid, "kind": kind, "error": str(e)[:300]})
                print(f"  {qid:17} ERROR  {str(e)[:90]}", flush=True)
                save(rows, out)
                continue
            text = " ".join(p["text"] for p in result["parts"])
            kept = [q for p in result["parts"] for q in p["quotes"]]
            dropped = [q for p in result["parts"] for q in p.get("dropped", [])]
            correct = grade(kind, text, answers)
            quote_has_answer = kind != "decline" and any(grade(kind, q, answers) for q in kept)
            rows.append({"ticker": t, "question": qid, "kind": kind, "correct": correct, "truth": answers,
                         "answer": text, "kept": kept, "dropped": dropped, "quote_has_answer": quote_has_answer})
            print(f"  {qid:17} {'right' if correct else 'WRONG'}  quotes kept {len(kept)}, dropped {len(dropped)}"
                  f"{', a quote holds the answer' if quote_has_answer else ''}", flush=True)
            save(rows, out)
            time.sleep(max(5, tokens / 240_000 * 60))  # stay under Gemini's free 250K input tokens a minute
    return save(rows, out)


def summarise(rows: list[dict]) -> dict:
    done = [r for r in rows if "error" not in r]
    facts = [r for r in done if r["kind"] != "decline"]
    traps = [r for r in done if r["kind"] == "decline"]
    returned = sum(len(r["kept"]) + len(r["dropped"]) for r in done)
    by_question = {}
    for r in done:
        right, n = by_question.get(r["question"], (0, 0))
        by_question[r["question"]] = (right + r["correct"], n + 1)
    return {
        "provider": provider(), "model": GEMINI_MODEL if provider() == "gemini" else MODEL,
        "asked": len(rows), "errors": len(rows) - len(done),
        "figure_accuracy": f'{sum(r["correct"] for r in facts)} of {len(facts)}',
        "traps_declined": f'{sum(r["correct"] for r in traps)} of {len(traps)}',
        "quotes_returned": returned, "quotes_dropped": sum(len(r["dropped"]) for r in done),
        "correct_answers_with_a_quote_holding_the_answer":
            f'{sum(r["quote_has_answer"] for r in facts if r["correct"])} of {sum(r["correct"] for r in facts)}',
        "by_question": {q: f"{right} of {n}" for q, (right, n) in by_question.items()},
    }


def save(rows: list[dict], path: str = "eval-results-hard.json") -> dict:
    out = {"summary": summarise(rows), "rows": rows}
    json.dump(out, open(path, "w", encoding="utf-8"), indent=2)
    return out


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(sys.argv[1:] or TICKERS)["summary"], indent=2))
