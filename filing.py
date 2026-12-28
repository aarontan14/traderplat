"""Ask questions about a company's latest 10-K; the AI (Claude or Gemini) answers with quotes from the filing."""
import hashlib
import json
from pathlib import Path
import os
import re
from html.parser import HTMLParser

import anthropic
import requests

from edgar import HEADERS, fetch_submissions

MODEL = "claude-opus-5-5"
# Flash-Lite: free-tier, answers a whole 10-K in ~15 s. gemini-3.8-flash writes a little better but is often
# overloaded on the free tier (timed out on a one-word prompt in testing); set GEMINI_MODEL to use it.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
# The filing-chat instructions live in a text file so improve_prompt.py can rewrite them without touching code.
SYSTEM = (Path(__file__).parent / "prompts" / "filing_system.txt").read_text(encoding="utf-8").strip()
BLOCK_TAGS = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"}


def find_10k(name: str, cik: int, recent: dict) -> dict:
    """Name, filing date and URL of the most recent 10-K in a company's filings table, without downloading it."""
    if "10-K" not in recent["form"]:
        raise SystemExit(f"{name} has no recent 10-K (foreign companies file 20-F instead).")
    i = recent["form"].index("10-K")  # newest first
    url = (f"https://www.sec.gov/Archives/edgar/data/{cik}/"
           f"{recent['accessionNumber'][i].replace('-', '')}/{recent['primaryDocument'][i]}")
    return {"name": name, "filed": recent["filingDate"][i], "url": url}


def latest_10k(ticker: str) -> dict:
    """Name, filing date, URL and plain text of the company's most recent 10-K."""
    found = find_10k(*fetch_submissions(ticker))
    html = requests.get(found["url"], headers=HEADERS, timeout=30).text
    return {**found, "text": html_to_text(html)}


class _Text(HTMLParser):
    """Visible text only. Skips the hidden XBRL header (thousands of machine-readable facts)."""

    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("ix:header", "script", "style"):
            self.skip += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")
        elif tag == "td":
            self.parts.append(" | ")  # keep table cells apart so figures stay with their labels

    def handle_endtag(self, tag):
        if tag in ("ix:header", "script", "style"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    text = "".join(p.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"( ?\| ?)+", " | ", text)  # empty spacer cells
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def provider() -> str:
    """LLM_PROVIDER picks "claude" or "gemini"; unset, Gemini is used only when its key is the one present."""
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    return os.environ.get("LLM_PROVIDER") or ("gemini" if gemini_key and not os.environ.get("ANTHROPIC_API_KEY") else "claude")


# Added only to follow-ups, so a first question is asked exactly as the evals measured it.
FOLLOW_UP = (" The question may refer to earlier ones in this conversation. Earlier answers may contain mistakes: look "
             "every figure up in the filing again, and quote only the filing, never an earlier answer. If an earlier answer's "
             "figure is wrong, say so, then answer the question using the filing's figure.")


YEAR = re.compile(r"(?<![\d$,.])(?:FY ?)?((?:19|20)\d\d)(?![\d%]|[,.]\d)")
FIGURE = re.compile(r"\$\s?\d|\d,\d{3}|\d(?:\.\d+)?\s*(?:%|percent|million|billion)", re.I)


def table_years(text: str, filed: str) -> set[str]:
    """Years the filing's tables have columns for: those on a line with at least two years, one per cell. Past years count
    only in an unbroken run back from the filing date: a stray 2014 in a debt or awards table isn't a year of results."""
    years = set()
    for line in text.split("\n"):
        cells = [c for c in line.split("|") if c.strip()]
        found = {y for c in cells for y in YEAR.findall(c)}
        if len(found) > 1 and all(len(c) < 40 for c in cells):
            years |= found
    recent = {str(int(filed[:4]) - n) for n in range(4)}
    if len(years & recent) < 2:  # headings this can't read (Performance Food Group, SLB): assume the recent years are there
        years |= recent
    first = int(filed[:4])
    while str(first - 1) in years:
        first -= 1
    return {y for y in years if int(y) >= first}


def missing_years(question: str, filing: dict) -> list[str]:
    return sorted(set(YEAR.findall(question)) - table_years(filing["text"], filing["filed"]))


def year_hint(question: str, filing: dict) -> str:
    """Sent beside a question naming a year the filing has no column for: told only to decline, models still give
    another year's figure."""
    # A wrong hint would make the model refuse a fair question, so the last three years are never called missing: TJX
    # calls its year to February 2024 "fiscal 2024" in some tables and 2023 elsewhere.
    past = int(filing["filed"][:4])
    years = " or ".join(y for y in missing_years(question, filing) if not past - 3 <= int(y) < past)
    return years and (f" Note: this filing's yearly figures don't include {years}. Unless a passage names {years} itself, "
                      f"say the filing doesn't cover {years}, and don't give another year's figure instead.")


def year_note(question: str, parts: list[dict], filing: dict) -> str | None:
    """A warning when the question names a year this filing has no column for, but the answer gives figures and no quote
    names that year. Models give 2024's figure for 2014 under every prompt tried, with a genuine quote beside it."""
    if not FIGURE.search(" ".join(p["text"] for p in parts)):
        return None
    quoted = " ".join(q for p in parts for q in p["quotes"])
    missing = [y for y in missing_years(question, filing) if y not in YEAR.findall(quoted)]
    if not missing:
        return None
    return (f"This 10-K's yearly figures don't include {' or '.join(missing)}, and no quote mentions "
            f"{'it' if len(missing) == 1 else 'them'}. The figures above are probably for another year.")


def ask(filing: dict, question: str, client=None, history: list[dict] = ()) -> dict:
    """One question about one filing. Returns the answer as text pieces, each with the passages it cites.
    `history` is the earlier exchanges, oldest first, as {"q": question, "a": the answer's text}."""
    answer = (_ask_gemini if provider() == "gemini" else _ask_claude)(filing, question, client, history)
    return {**answer, "provider": provider(), "year_note": year_note(question, answer["parts"], filing)}


def _ask_claude(filing: dict, question: str, client=None, history: list[dict] = ()) -> dict:
    # Why the whole filing instead of retrieval (chunk, embed, search): a 10-K is ~100-150K tokens, well
    # inside the 1M context, so nothing can be missed by a bad search. Caching the filing makes follow-up
    # questions ~20x cheaper on input. Retrieval would matter across many filings at once.
    # The filing stays at the start of the conversation, so follow-ups still find it in the cache.
    client = client or anthropic.Anthropic()
    turns = [turn for h in history for turn in (("user", h["q"]), ("assistant", h["a"]))] + [("user", question)]
    messages = [{"role": role, "content": [{"type": "text", "text": text}]} for role, text in turns]
    beside = (FOLLOW_UP if history else "") + year_hint(question, filing)
    if beside:  # not in the system prompt, where it would change the cached part
        messages[-1]["content"].append({"type": "text", "text": beside.strip()})
    messages[0]["content"].insert(0, {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": filing["text"]},
        "title": f"{filing['name']} 10-K filed {filing['filed']}",
        "citations": {"enabled": True},
        "cache_control": {"type": "ephemeral"}})
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a safety check declines, the API retries on a fallback model
        system=SYSTEM,
        messages=messages,
    )
    if response.stop_reason == "refusal":
        raise SystemExit("Claude declined to answer that question.")
    parts = [{"text": b.text, "quotes": [c.cited_text.strip() for c in (b.citations or [])]}
             for b in response.content if b.type == "text"]
    return {"parts": parts, "usage": {"input": response.usage.input_tokens,
                                      "cache_read": response.usage.cache_read_input_tokens or 0,
                                      "cache_write": response.usage.cache_creation_input_tokens or 0}}


def _normalise(t: str) -> str:
    t = t.replace("|", " ").replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
    return re.sub(r"\s+", " ", t).strip().lower()


def verified_quotes(quotes: list[str], text: str) -> list[str]:
    """Only quotes that really appear in the filing (ignoring case, spacing, table separators and curly quotes).
    Claude ties quotes to the source itself; other models just write them, so they can misquote or invent one."""
    haystack = _normalise(text)
    return [q for q in quotes if len(_normalise(q)) >= 12 and _normalise(q) in haystack]


GEMINI_SCHEMA = {"type": "object", "properties": {"parts": {"type": "array", "items": {
    "type": "object", "properties": {"text": {"type": "string"},
                                     "quotes": {"type": "array", "items": {"type": "string"}}},
    "required": ["text", "quotes"]}}}, "required": ["parts"]}


def _ask_gemini(filing: dict, question: str, client=None, history: list[dict] = ()) -> dict:
    """Same answer shape as Claude's. Gemini has no citation feature, so it's asked to copy the supporting
    passages word for word, and the code keeps only those it can find in the filing."""
    from google import genai  # imported here so the Claude path doesn't need Google's SDK
    if client is None:
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise SystemExit("No Gemini API key: set GEMINI_API_KEY, then restart the app and the server.")
        # By default the SDK retries rate-limit and overload errors 4 times, waiting up to a minute each, so the
        # page looks hung. Instead: retry a brief overload (5xx) twice, quickly; a used-up free tier (429) fails
        # at once, and the page tells the user to wait.
        client = genai.Client(http_options={"timeout": 180_000, "retry_options": {
            "attempts": 3, "max_delay": 10, "http_status_codes": [500, 502, 503, 504]}})
    turns = [turn for h in history for turn in (("user", h["q"]), ("model", h["a"]))] + [("user", question)]
    contents = [{"role": role, "parts": [{"text": text}]} for role, text in turns]
    contents[0]["parts"].insert(0, {"text": f"{filing['name']} 10-K filed {filing['filed']}:\n\n{filing['text']}"})
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config={"system_instruction": SYSTEM + (FOLLOW_UP if history else "") + year_hint(question, filing) + " Split the answer into short pieces. For each piece, copy the "
                "sentences or table rows from the filing that support it, word for word, into its quotes.",
                "response_mime_type": "application/json", "response_json_schema": GEMINI_SCHEMA},
    )
    parts = []
    for p in json.loads(response.text)["parts"]:
        kept = verified_quotes(p["quotes"], filing["text"])
        # Dropped quotes are kept for measurement (eval_quotes.py); the page shows only verified ones.
        parts.append({"text": p["text"], "quotes": kept, "dropped": [q for q in p["quotes"] if q not in kept]})
    u = response.usage_metadata
    return {"parts": parts, "usage": {"input": u.prompt_token_count or 0,
                                      "cache_read": u.cached_content_token_count or 0, "cache_write": 0}}


BRIEF_PROMPT = (
    "Write three short sections with exactly these headings, each on its own line:\n"
    "## Overview\nHow the company makes money and what its advantage is (3-4 sentences).\n"
    "## Bull case\nThe strongest case for the business, from facts in the filing (3-5 sentences).\n"
    "## Bear case\nThe strongest case against it: risks, weak spots, costs the filing discloses (3-5 sentences).\n"
    "Use specific figures from the filing. No other headings, no lists."
)
SECTIONS = {"Overview": "overview", "Bull case": "bull", "Bear case": "bear"}


def brief_version() -> str:
    """Identifies what an overview is written with. A saved one from another model or prompt is out of date."""
    model = GEMINI_MODEL if provider() == "gemini" else MODEL
    return f"{model} {hashlib.sha256((SYSTEM + BRIEF_PROMPT).encode()).hexdigest()[:12]}"


def brief(filing: dict, answer=None) -> dict:
    """Overview, bull case and bear case from the filing, each as text pieces with the passages they cite."""
    result = (answer or ask)(filing, BRIEF_PROMPT)
    out, section = {"overview": [], "bull": [], "bear": [], "provider": result.get("provider", "claude")}, "overview"
    for part in result["parts"]:
        # A heading can arrive inside any text piece; the piece's quotes belong to the text after its last heading.
        pieces = re.split(r"^## (Overview|Bull case|Bear case)[ \t]*$", part["text"], flags=re.M)
        for i, piece in enumerate(pieces):
            if i % 2:
                section = SECTIONS[piece]
                continue
            text = piece.strip("\n")
            last = i == len(pieces) - 1
            if text or (last and part["quotes"]):
                out[section].append({"text": text, "quotes": part["quotes"] if last else []})
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # filings contain characters the Windows console code page lacks
    f = latest_10k(sys.argv[1])
    print(f"{f['name']} 10-K filed {f['filed']}: {len(f['text']):,} characters\n")
    result = ask(f, " ".join(sys.argv[2:]))
    for p in result["parts"]:
        print(p["text"], end="")
        for q in p["quotes"]:
            print(f'\n    > "{q[:200]}"', end="")
    print(f"\n\n{result['usage']}")
