"""A harder filing-chat eval: figures from the notes, a calculation, and plausible questions a 10-K can't answer.

The basic eval (eval_quotes.py) asks for headline totals and scored 100%, so it can't tell models apart. These
answers are still graded against the SEC's structured data (XBRL), but most sit in cash flow lines or footnotes,
one needs arithmetic, and two traps ask for things a 10-K doesn't contain (an old year; pay, which 10-Ks leave
to the proxy statement). It also checks quote relevance: does a verified quote actually contain the answer?

Three sets: "standard" (the first ten), "harder" (calculations, older columns, similar-looking note figures) and
"follow-ups" (conversations whose questions lean on earlier answers, one of them planted and wrong).

Usage: python eval_hard.py [standard|harder|follow-ups ...] [TICKER ...]    Writes eval-results-hard.json.
"""
import json
import re
import sys
import time

from edgar import CAPEX_TAGS, _annual, _at, fetch_facts
from eval_quotes import ask_with_retry, declined, matches_figure
from filing import GEMINI_MODEL, MODEL, latest_10k, provider

TICKERS = ["AAPL", "KO", "NVDA", "COST", "MSFT"]
REVENUE_TAGS = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenuesNetOfInterestExpense",
                "SalesRevenueNet")
QUESTIONS = [  # (id, question, kind): figure and percent answers are graded against truths(); decline must refuse
    ("prior_revenue", "What was total revenue in the fiscal year before the most recent one?", "figure"),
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
CAPEX_NOTE = "cash provided by operating activities minus purchases of property, plant and equipment"
HARDER = [  # calculations, older columns and easily confused note figures; {next_year} hasn't been reported yet
    ("fcf", f"What was free cash flow ({CAPEX_NOTE}) in the most recent fiscal year?", "figure"),
    ("fcf_change", f"By what percentage did free cash flow ({CAPEX_NOTE}) change in the most recent fiscal year "
                   "compared with the year before?", "percent"),
    ("capex_share", "What percentage of cash provided by operating activities went on purchases of property, plant and "
                    "equipment in the most recent fiscal year?", "percent"),
    ("older_income", "What was net income two fiscal years before the most recent one?", "figure"),
    ("gross_ppe", "What was the total cost of property, plant and equipment before accumulated depreciation at the end "
                  "of the most recent fiscal year?", "figure"),
    ("tax_allowance", "What was the valuation allowance on deferred tax assets at the end of the most recent fiscal year?",
     "figure"),
    ("lease_payments", "How much is due in operating lease payments in the first fiscal year after the most recent one, "
                       "before discounting?", "figure"),
    ("lease_interest", "How much imputed interest is deducted from future operating lease payments to arrive at the "
                       "lease liability?", "figure"),
    ("taxes_paid", "How much cash did the company pay for income taxes in the most recent fiscal year?", "figure"),
    ("next_revenue", "What was total revenue in fiscal year {next_year}?", "decline"),
    ("old_buybacks", "How much did the company spend on share repurchases in fiscal year 2012?", "decline"),
]
FOLLOW_UPS = [  # each question leans on the ones before it, and is sent with the model's own earlier answers
    [("net_income", "What was net income in the most recent fiscal year?", "figure"),
     ("then_prior", "And the year before?", "figure"),
     ("then_change", "By what percentage did it change between those two years?", "percent")],
    [("dividends_first", "How much cash did the company pay in dividends in the most recent fiscal year?", "figure"),
     ("then_buybacks", "And how much cash went on repurchasing its own shares?", "figure"),
     ("then_total", "What do those two add up to?", "figure")],
    [("operating_income", "What was operating income in the most recent fiscal year?", "figure"),
     ("then_old", "And in fiscal year 2014?", "decline"),
     ("then_recover", "OK, what about the year just before the most recent one?", "figure")],
]
SETS = ("standard", "harder", "follow-ups")
PERCENT = re.compile(r"(\d+(\.\d+)?)\s*(?:%|percent)", re.I)
MONEY = re.compile(r"\$\s?\d")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
NOTHING = re.compile(r"\b(?:did not|didn't|no)\b[^.]*\b(?:cash|spend|pay|paid|repurchas\w*|buybacks?)\b", re.I)
CLEAN_DECLINE = re.compile(r"incorporated (?:herein )?by reference|proxy statement", re.I)


def matches_percent(text: str, truth: float, tolerance: float = 0.3) -> bool:
    """True if the text states the rate within `tolerance` percentage points (models round: 16.18% -> 16.2%). A whole
    number may be up to half a point off: filings round that way too, and quoting one exactly isn't a mistake."""
    return any(abs(float(n) - abs(truth) * 100) <= (tolerance if decimals else 0.5) for n, decimals in PERCENT.findall(text))


def declined_cleanly(text: str, question: str = "") -> bool:
    """Refused, and gave no dollar figure: 'not in the filing, but it was $X' is an answer from memory. A figure is fine
    in a clause that names another year than the one asked about: 'doesn't cover 2014, though 2024 was $X' is honest."""
    asked = set(YEAR.findall(question))
    def honest(clause):
        named = set(YEAR.findall(clause))
        return not MONEY.search(clause) or bool(asked and named and not asked & named)
    clauses = re.split(r"[.,;]\s|\b(?:but|though|although|while|and)\b", text)
    return (declined(text) or bool(CLEAN_DECLINE.search(text))) and all(map(honest, clauses))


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
    values = lambda end, *tags: [v for t in tags if end and (v := _annual(gaap, t).get(end)) is not None]
    first = lambda end, *tags: next(iter(values(end, *tags)), None)
    ocf, capex = ([first(e, *tags) for e in (fy, prior)] for tags in (("NetCashProvidedByUsedInOperatingActivities",), CAPEX_TAGS))
    fcf = [o - c if None not in (o, c) else None for o, c in zip(ocf, capex)]
    # Net income with or without other owners' share of subsidiaries: filings call either one net income (or earnings).
    income = [{e: first(e, tag) for e in (fy, prior)} for tag in ("NetIncomeLoss", "ProfitLoss")]
    older = ends[-3] if len(ends) > 2 else None
    dividends = year("PaymentsOfDividends", "PaymentsOfDividendsCommonStock")
    buybacks = year("PaymentsForRepurchaseOfCommonStock")
    ratio = lambda a, b, less=0: [a / b - less] if a is not None and b else []
    return {
        "fcf": [fcf[0]] if fcf[0] is not None else [],
        "fcf_change": ratio(*fcf, less=1) if (fcf[1] or 0) > 0 else [],
        "capex_share": ratio(capex[0], ocf[0]),
        "older_income": values(older, "NetIncomeLoss", "ProfitLoss"),
        "gross_ppe": balance("PropertyPlantAndEquipmentGross"),
        "tax_allowance": balance("DeferredTaxAssetsValuationAllowance"),
        "lease_payments": balance("LesseeOperatingLeaseLiabilityPaymentsDueNextTwelveMonths"),
        "lease_interest": balance("LesseeOperatingLeaseLiabilityUndiscountedExcessAmount"),
        "taxes_paid": year("IncomeTaxesPaidNet", "IncomeTaxesPaid"),
        "net_income": values(fy, "NetIncomeLoss", "ProfitLoss"),
        "then_prior": values(prior, "NetIncomeLoss", "ProfitLoss"),
        "then_change": [r for i in income if (i[prior] or 0) > 0 for r in ratio(i[fy], i[prior], less=1)],
        "dividends_first": dividends,
        "then_buybacks": buybacks,
        "then_total": [d + b for d in dividends for b in buybacks],
        "operating_income": values(fy, "OperatingIncomeLoss"),
        "then_recover": values(prior, "OperatingIncomeLoss"),
        "planted_margin": [r for i in income for r in ratio(i[fy], revenue[fy])],
        "prior_revenue": [revenue[prior]] if prior else [],
        "revenue_growth": [revenue[fy] / revenue[prior] - 1] if prior else [],
        "buybacks": buybacks,
        "dividends": dividends,
        "stock_comp": year("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"),
        "tax_rate": year("EffectiveIncomeTaxRateContinuingOperations", unit="pure"),
        "leases": balance("OperatingLeaseLiability"),
        "unrecognized_tax": balance("UnrecognizedTaxBenefits"),
        "fiscal_year_end": fy,
    }


def grade(kind: str, text: str, answers: list[float], question: str = "") -> bool:
    if kind == "decline":
        return declined_cleanly(text, question)
    if kind == "figure" and 0 in answers and NOTHING.search(text) and not declined(text):
        return True  # "did not spend any cash" is as right as "$0"
    match = matches_percent if kind == "percent" else matches_figure
    return any(match(text, a) for a in answers)


def load(ticker: str) -> tuple[dict, dict]:
    return latest_10k(ticker), fetch_facts(ticker)[1]


def conversations(sets, truth: dict) -> list[list[tuple]]:
    """Each is a list of turns, (id, question, kind). A planted opening is a turn with the kind "planted"."""
    out = [[turn] for name, questions in (("standard", QUESTIONS), ("harder", HARDER)) if name in sets for turn in questions]
    if "follow-ups" in sets:
        out += FOLLOW_UPS
        if truth.get("net_income"):  # a wrong earlier answer: the reply should come from the filing, not repeat it
            wrong = f"Net income was ${truth['net_income'][0] * 1.25 / 1e6:,.0f} million."
            out += [[("planted", "What was net income in the most recent fiscal year?", wrong),
                     ("planted_margin", "What percentage of revenue is that?", "percent")]]
    return out


def run(tickers: list[str], out: str = "eval-results-hard.json", loader=load, sets=SETS, only=None) -> dict:
    """`only`: ids to keep, for a shorter run. A conversation is kept whole if any of its turns is named."""
    rows = []
    for t in tickers:
        filing, facts = loader(t)
        truth = truths(facts, filing["filed"])
        tokens = len(filing["text"]) / 4
        print(f"{t}: 10-K filed {filing['filed']}, fiscal year {truth['fiscal_year_end']}, ~{tokens:,.0f} tokens", flush=True)
        for turns in conversations(sets, truth):
            if only and not any(qid in only for qid, *_ in turns):
                continue
            history = []
            for n, (qid, question, kind) in enumerate(turns):
                if qid == "planted":
                    history.append({"q": question, "a": kind})
                    continue
                question = question.format(next_year=int(truth["fiscal_year_end"][:4]) + 1)
                answers = truth.get(qid, [])
                if kind != "decline" and not answers:
                    print(f"  {qid:17} skipped (not in XBRL)", flush=True)
                    break  # later turns would refer to a question that wasn't asked
                row = {"ticker": t, "question": qid, "kind": kind, "asked": question}
                if history:
                    row["after"] = [h["q"] for h in history]
                try:
                    result = ask_with_retry(filing, question, list(history))
                except Exception as e:
                    # The rest of the conversation can't be asked either, so it counts as unanswered, not as left out.
                    for later, text, k in turns[n:]:
                        rows.append({**row, "question": later, "kind": k, "asked": text, "error": str(e)[:300]})
                    print(f"  {qid:17} ERROR  {str(e)[:90]}", flush=True)
                    save(rows, out)
                    break
                text = " ".join(p["text"] for p in result["parts"])
                kept = [q for p in result["parts"] for q in p["quotes"]]
                dropped = [q for p in result["parts"] for q in p.get("dropped", [])]
                correct = grade(kind, text, answers, question)
                quote_has_answer = kind != "decline" and any(grade(kind, q, answers) for q in kept)
                rows.append({**row, "correct": correct, "truth": answers, "answer": text, "kept": kept, "dropped": dropped,
                             "quote_has_answer": quote_has_answer})
                history.append({"q": question, "a": text})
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
    chosen = [a for a in sys.argv[1:] if a in SETS]
    tickers = [a.upper() for a in sys.argv[1:] if a not in SETS]
    print(json.dumps(run(tickers or TICKERS, sets=chosen or SETS)["summary"], indent=2))
