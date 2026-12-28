"""The screener's rows saved to disk, so only the first start ever waits half a minute for SEC's ~260 answers.

A saved screen is shown at once. After 12 hours it's still shown, while a new one is built in the background; after a
week it's too old to show without trying for a new one first. Like the AI overviews it's only a cache: a damaged file,
or one built by other code, is ignored. The file is in .gitignore."""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import storage

HERE = Path(__file__).parent
PATH = storage.FOLDER / "screen.json"
FRESH, USABLE = 12 * 3600, 7 * 86400


def code_version() -> str:
    """Changes with the code that works the figures out, so a fix isn't hidden behind rows saved before it."""
    return hashlib.sha256(b"".join((HERE / f).read_bytes() for f in ("screener.py", "edgar.py"))).hexdigest()[:12]


def load(path: Path, version: str) -> dict | None:
    """{"version", "at", "screen"} as saved, or None if there's no usable file."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        usable = record["version"] == version and record["at"] > 0 and record["screen"]["rows"] and record["screen"]["balance_date"]
        return record if usable else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save(record: dict, path: Path) -> None:
    """A full or read-only disk isn't worth losing the screen for."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(record), encoding="utf-8")
        os.replace(tmp, path)  # swapped in whole, so a crash can't leave half a file
    except OSError as e:
        print(f"Couldn't save the screen: {e}")


def _in_background(work) -> None:
    threading.Thread(target=work, daemon=True).start()


class SavedScreen:
    def __init__(self, path: Path = PATH, version: str | None = None, clock=time.time, background=_in_background):
        self.path, self.clock, self.background = path, clock, background
        self.version = version or code_version()  # read once, at the start: it's the code this process runs
        self.record = None
        self.lock = threading.Lock()  # one build at a time while there's nothing to show
        self.refreshing = False

    def get(self, build) -> dict:
        """The screen, with "updated" (seconds since 1970) and whether a newer one is on its way. Raises what `build`
        raises only if there's nothing saved to show instead."""
        with self.lock:
            self.record = self.record or load(self.path, self.version)
            age = self.clock() - self.record["at"] if self.record else None
            if age is None or not 0 <= age < USABLE:  # below zero: the computer's clock was put back
                try:
                    self._build(build)
                except Exception:
                    if not self.record:
                        raise
            elif age >= FRESH and not self.refreshing:
                self.refreshing = True
                self.background(lambda: self._refresh(build))
            return {**self.record["screen"], "updated": self.record["at"], "refreshing": self.refreshing}

    def _build(self, build) -> None:
        screen = build()
        self.record = {"version": self.version, "at": self.clock(), "screen": screen}
        save(self.record, self.path)

    def _refresh(self, build) -> None:
        try:
            self._build(build)
        except Exception as e:  # the old one stays up, and the next visit tries again
            print(f"Couldn't refresh the screen: {e}")
        finally:
            self.refreshing = False
