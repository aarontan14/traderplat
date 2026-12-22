"""Self-improving loop for the filing-chat prompt: score, propose a rewrite from the failures, keep real gains.

Each round, a model reads the current best prompt and the questions it got wrong, and writes a new prompt. The
hard eval scores it on the training companies. It's kept only if it gets at least MIN_GAIN more answers right
and declines no fewer trap questions, twice: the same prompt has scored 26 and 28 of 30 on different runs, so one
good run proves little. For the same reason the starting prompt is scored twice and its better run is the one to beat. At the end, the winner and the starting prompt are both scored once on
companies the loop never saw; prompts/filing_system.txt is rewritten only if the winner is no worse there.

Guardrails, so it can run unattended: it changes nothing but that one text file, never commits, refuses paid
providers, and throws out any prompt that names a training company or contains a long number (an answer
copied from the failures).

Usage: python improve_prompt.py [ROUNDS]
       python improve_prompt.py --check FILE   only the held-out check, for a prompt a cut-short run had kept. Log: improve-log.jsonl; summary: improve-report.md.
"""
import difflib
import json
import re
import sys
from pathlib import Path

import eval_hard
import filing
from eval_quotes import with_retry

TRAIN = ["AAPL", "KO", "NVDA"]
TEST = ["COST", "MSFT"]  # held out: never scored during the search
# Scored each round: every question the starting prompt has ever got wrong, and three it gets right that a bolder prompt
# might lose. The rest it always gets right, so asking them costs an hour a run and shows nothing. The held-out check asks all.
FOCUS = ("buybacks", "leases", "stock_comp", "old_revenue", "ceo_pay", "fcf", "fcf_change", "capex_share", "next_revenue",
         "then_change", "then_old", "planted_margin")
MIN_GAIN = 2  # answers vary run to run; a one-question gain is often noise
PROMPT_FILE = Path(__file__).parent / "prompts" / "filing_system.txt"
PROPOSER = """You improve the instructions a model follows when answering questions about one company's 10-K,
which it receives in full. Below are the current instructions and the questions they got wrong, with the expected
answers (from the company's structured SEC data) and the model's actual answers.

Diagnose the general patterns behind the failures, then write improved instructions. Rules:
- They must work for any company's 10-K: never name a company, and never include figures from these examples.
- Keep these behaviours: use only the filing; say plainly when the filing doesn't cover something (for example
  years it doesn't present, or matters it leaves to the proxy statement), with no figure from memory; quote
  figures exactly with units and periods; not investment advice.
- At most 1,200 characters.

Current instructions:
{prompt}

Failures:
{failures}"""


def leaks(prompt: str, forbidden: list[str]) -> bool:
    """Names a training company, or carries a number long enough to be a copied answer (3+ digits in a row)."""
    named = any(re.search(rf"\b{re.escape(f)}\b", prompt, re.I) for f in forbidden)  # "KO" but not "token"
    return named or bool(re.search(r"\d,?\d{2}", prompt))


def improve(baseline: str, score, propose, iterations: int, write, log, forbidden: list[str],
            min_gain: int = MIN_GAIN) -> dict:
    """score(prompt, "train" or "test") -> {"correct", "traps", "failures"}; propose(prompt, failures) -> prompt."""
    runs = [score(baseline, "train") for _ in range(2)]
    if any(r.get("errors") for r in runs):
        raise SystemExit("Some questions to the starting prompt went unanswered, so there's no fair score to beat. Try later.")
    best, best_score = baseline, max(runs, key=lambda r: r["correct"])
    log({"round": 0, "decision": "baseline", "correct": [r["correct"] for r in runs], "traps": [r["traps"] for r in runs],
         "prompt": baseline})
    history = []
    for i in range(1, iterations + 1):
        entry = {"round": i}
        beats = lambda s: s["correct"] >= best_score["correct"] + min_gain and s["traps"] >= best_score["traps"]
        try:
            candidate = entry["prompt"] = propose(best, best_score["failures"]).strip()
        except Exception as e:  # one failed request shouldn't end a run of hours
            entry |= {"decision": "no rewrite", "error": str(e)[:300]}
        else:
            if leaks(candidate, forbidden):
                entry["decision"] = "leak"
            else:
                s = score(candidate, "train")
                entry |= {"correct": s["correct"], "traps": s["traps"], "decision": "rejected"}
                if s.get("errors"):
                    entry["decision"] = "incomplete"
                elif beats(s):  # a gain has to show up twice
                    again = score(candidate, "train")
                    entry |= {"correct_again": again["correct"], "traps_again": again["traps"], "decision": "not repeated"}
                    if beats(again) and not again.get("errors"):
                        entry["decision"] = "kept"
                        best, best_score = candidate, max(s, again, key=lambda r: r["correct"])
        history.append(entry)
        log(entry)
    result = {"baseline": baseline, "best": best, "train": best_score, "history": history, "adopted": False}
    if best != baseline:
        result |= held_out(baseline, best, score, write, log)
    return result


def held_out(baseline: str, best: str, score, write, log) -> dict:
    """Scores both prompts on the companies the loop never saw, and adopts `best` if it's no worse there."""
    base_test, best_test = score(baseline, "test"), score(best, "test")
    complete = not (base_test.get("errors") or best_test.get("errors"))
    adopted = complete and best_test["correct"] >= base_test["correct"] and best_test["traps"] >= base_test["traps"]
    if adopted:
        write(best)
    log({"round": "held-out", "baseline": base_test["correct"], "best": best_test["correct"], "adopted": adopted})
    return {"test_baseline": base_test, "test_best": best_test, "adopted": adopted}


_loaded: dict[str, tuple] = {}


def _cached(ticker: str) -> tuple[dict, dict]:
    if ticker not in _loaded:
        _loaded[ticker] = eval_hard.load(ticker)
    return _loaded[ticker]


_runs = 0


def score(prompt: str, split: str) -> dict:
    global _runs
    _runs += 1
    filing.SYSTEM = prompt  # read at call time by both providers
    Path("improve-runs").mkdir(exist_ok=True)
    rows = eval_hard.run(TRAIN if split == "train" else TEST, out=f"improve-runs/{_runs:02d}-{split}.json",
                         loader=_cached, only=FOCUS if split == "train" else None)["rows"]
    done = [r for r in rows if "error" not in r]
    return {
        "correct": sum(r["correct"] for r in done),
        "traps": sum(r["correct"] for r in done if r["kind"] == "decline"),
        "total": len(done), "errors": len(rows) - len(done),
        "failures": [{"question": " / then: ".join([*r.get("after", []), r["asked"]]), "expected": r["truth"] if r["kind"] != "decline"
                      else "decline: the filing doesn't contain this", "answer": r["answer"][:500]}
                     for r in done if not r["correct"]],
    }


def propose(prompt: str, failures: list[dict]) -> str:
    from google import genai
    client = genai.Client(http_options={"timeout": 120_000})
    response = with_retry(lambda: client.models.generate_content(
        model=filing.GEMINI_MODEL,
        contents=PROPOSER.format(prompt=prompt, failures=json.dumps(failures, indent=1)),
        config={"response_mime_type": "application/json", "response_json_schema": {
            "type": "object", "required": ["diagnosis", "prompt"],
            "properties": {"diagnosis": {"type": "string"}, "prompt": {"type": "string"}}}},
    ))
    out = json.loads(response.text)
    print(f"  proposer: {out['diagnosis'][:300]}", flush=True)
    return out["prompt"]


def report(result: dict) -> str:
    rows = "\n".join(f"| {e['round']} | {e.get('correct', '—')}{', then ' + str(e['correct_again']) if 'correct_again' in e else ''} | {e.get('traps', '—')} | {e['decision']} |"
                     for e in result["history"])
    diff = "\n".join(difflib.unified_diff(result["baseline"].split(". "), result["best"].split(". "),
                                          "starting prompt", "best prompt", lineterm=""))
    held = (f"Held-out companies ({', '.join(TEST)}): starting prompt {result['test_baseline']['correct']} right, "
            f"best prompt {result['test_best']['correct']} right. "
            f"{'Adopted: prompts/filing_system.txt rewritten.' if result['adopted'] else 'Not adopted.'}"
            if "test_best" in result else "No prompt beat the starting one, so nothing changed.")
    return (f"# Prompt improvement run\n\nTraining companies: {', '.join(TRAIN)}. Starting score: "
            f"see round 0 in improve-log.jsonl. Best training score: {result['train']['correct']} right, "
            f"{result['train']['traps']} traps declined.\n\n| Round | Right | Traps declined | Decision |\n"
            f"|---|---|---|---|\n{rows}\n\n{held}\n\n```diff\n{diff}\n```\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if filing.provider() != "gemini":
        sys.exit("Runs only on Gemini's free tier, so an unattended run can't spend money. Set LLM_PROVIDER=gemini.")
    names = TRAIN + [eval_hard.load(t)[0]["name"].split()[0] for t in TRAIN]  # e.g. "Apple", "COCA"
    log_file = open("improve-log.jsonl", "a", encoding="utf-8")
    log = lambda e: (log_file.write(json.dumps(e) + "\n"), log_file.flush())
    write = lambda p: PROMPT_FILE.write_text(p + "\n", encoding="utf-8")
    if sys.argv[1:2] == ["--check"]:
        candidate = Path(sys.argv[2]).read_text(encoding="utf-8").strip()
        if leaks(candidate, names):
            sys.exit("That prompt names a training company or contains a long number.")
        r = held_out(PROMPT_FILE.read_text(encoding="utf-8").strip(), candidate, score, write, log)
        for name in ("test_baseline", "test_best"):
            print(name, {k: v for k, v in r[name].items() if k != "failures"})
        sys.exit("Adopted: prompts/filing_system.txt rewritten." if r["adopted"] else "Not adopted.")
    result = improve(PROMPT_FILE.read_text(encoding="utf-8").strip(), score, propose,
                     iterations=int(sys.argv[1]) if len(sys.argv) > 1 else 4, write=write, log=log, forbidden=names)
    Path("improve-report.md").write_text(report(result), encoding="utf-8")
    print(report(result))
