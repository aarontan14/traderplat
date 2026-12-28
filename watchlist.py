"""Named watchlists the user edits on the Insights page, kept in watchlists.json beside the app.

A file, not a database or the browser's storage: one person runs this app, the file survives clearing the
browser, and it can be read, backed up or edited by hand. It's in .gitignore, so each copy keeps its own lists."""
import json
import os
import re
import threading
from pathlib import Path

import storage

PATH = storage.FOLDER / "watchlists.json"
TICKER = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")  # tickers go into URLs, so nothing else is let in
_lock = threading.Lock()
MAX_LISTS, MAX_TICKERS, MAX_NAME = 20, 50, 40  # a list of 50 already means 50 SEC and price requests


def clean(data) -> dict[str, list[str]]:
    """Trimmed names, upper-case tickers without repeats, in the user's order. ValueError says what's wrong.
    Share classes are kept the way the SEC and Yahoo write them, BRK.B as BRK-B, so one stock can't be listed twice."""
    if not isinstance(data, dict):
        raise ValueError("Watchlists must be a JSON object of list name -> tickers.")
    if len(data) > MAX_LISTS:
        raise ValueError(f"At most {MAX_LISTS} lists.")
    out: dict[str, list[str]] = {}
    for raw_name, tickers in data.items():
        name = raw_name.strip()
        if not 0 < len(name) <= MAX_NAME:
            raise ValueError(f"A list name must be 1 to {MAX_NAME} characters.")
        if name in out:
            raise ValueError(f"The name {name!r} is used twice.")
        if not isinstance(tickers, list):
            raise ValueError(f"{name}: expected a list of tickers.")
        seen: list[str] = []
        for raw in tickers:
            t = raw.strip().upper().replace(".", "-") if isinstance(raw, str) else None
            if t is None or not TICKER.fullmatch(t):
                raise ValueError(f"{raw!r} isn't a ticker.")
            if t not in seen:
                seen.append(t)
        if len(seen) > MAX_TICKERS:
            raise ValueError(f"{name}: at most {MAX_TICKERS} tickers.")
        out[name] = seen
    return out


def load(path: Path = PATH) -> dict[str, list[str]]:
    """No file yet means no lists. A broken file is an error: read as empty, the next save would wipe it."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        return clean(json.loads(text))
    except ValueError as e:  # json.JSONDecodeError is a ValueError too
        raise ValueError(f"{path.name} can't be read ({e}). Fix or delete the file.") from e


def save(data, path: Path = PATH) -> dict[str, list[str]]:
    """Replace every list at once. Written to a temporary file, then swapped in, so a crash can't leave half a file."""
    lists = clean(data)
    with _lock:  # two saves at once would share the temporary file
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(lists, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    return lists
