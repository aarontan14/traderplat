"""AI overviews saved to disk, one file per company, so restarting the server doesn't mean paying for them again.

Only a cache: every file can be written again from the 10-K, so one that's damaged is ignored, not reported.
The folder is in .gitignore."""
import json
import os
import threading
from pathlib import Path

import storage

FOLDER = storage.FOLDER / "overviews"
SECTIONS = ("overview", "bull", "bear")
_lock = threading.Lock()  # Windows won't replace a file while another request is reading it


def _path(ticker: str, folder: Path) -> Path:
    # The prefix matters: CON is a real ticker, and Windows doesn't allow a file called CON.json.
    return folder / f"10k-{ticker}.json"


def complete(body: dict) -> bool:
    """Every section has some text. A model that skips a heading leaves one empty."""
    return all(any(p["text"].strip() for p in body[s]) for s in SECTIONS)


def load(ticker: str, folder: Path = FOLDER) -> dict | None:
    """{"version": ..., "body": ...} as saved, or None if there's no usable file."""
    try:
        with _lock:
            record = json.loads(_path(ticker, folder).read_text(encoding="utf-8"))
        return record if record["version"] and record["body"]["url"] and complete(record["body"]) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def save(ticker: str, record: dict, folder: Path = FOLDER) -> None:
    """Keep a complete overview. A full or read-only disk isn't worth losing the overview on screen for."""
    if not complete(record["body"]):
        return
    path = _path(ticker, folder)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with _lock:
            folder.mkdir(exist_ok=True)
            tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
            os.replace(tmp, path)  # swapped in whole, so a crash can't leave half a file
    except OSError as e:
        print(f"Couldn't save the {ticker} overview: {e}")
