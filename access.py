"""Who may use the app when it's on the internet.

On your own computer there's no login: only that computer can reach the server. To listen to anything else, the server
needs ACCESS_KEY, and then every page and request needs a cookie. The owner gets one by entering the key. Guests get one
from a link made on the Share page: they can look at everything and ask the AI a limited number of questions, but don't
see the owner's watchlists and can't change anything.

Links keep their secret after the #, which browsers never send. So it isn't in the host's logs, and a chat app that
fetches a link to preview it learns nothing."""
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from http.cookies import CookieError, SimpleCookie
from pathlib import Path

import storage

OWNER, GUEST = "owner", "guest"
COOKIE = "access"
COOKIE_DAYS = 180
SHORTEST_KEY = 20
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class Access:
    def __init__(self, key: str = "", path: Path | None = None):
        self.key, self.path = key.strip(), path or storage.FOLDER / "share.json"
        self._lock = threading.Lock()
        self._link = self._load() if self.key else ""

    @property
    def locked(self) -> bool:
        return bool(self.key)

    def _load(self) -> str:
        """Which guest link is current. No file means the first one. A damaged file gets a new link, because going back to
        the first could bring one back that the owner had replaced."""
        try:
            link = json.loads(self.path.read_text(encoding="utf-8"))["link"]
            if isinstance(link, str) and link:
                return link
        except FileNotFoundError:
            return "first"
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return secrets.token_hex(8)

    def _sign(self, what: str) -> str:
        return hmac.new(self.key.encode(), what.encode(), hashlib.sha256).hexdigest()

    def guest_code(self) -> str:
        """The secret in the guest link. It's worked out from the owner's key, which can't be worked out from it."""
        return self._sign(f"guest link {self._link}")[:40]

    def replace_link(self) -> str:
        """A new guest link. The old one, and everyone who came in by it, stops working."""
        with self._lock:
            link, tmp = secrets.token_hex(8), self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps({"link": link}), encoding="utf-8")
            os.replace(tmp, self.path)
            self._link = link  # only once it's saved: otherwise a restart would bring the old link back
        return self.guest_code()

    def cookie_value(self, role: str) -> str:
        return f"{role}.{self._sign(f'cookie {role} {self._link if role == GUEST else str()}')}"

    def enter(self, code) -> str | None:
        """The role a key or guest code gives, if any."""
        code = code.strip().encode() if isinstance(code, str) else b""
        if not self.locked or not code:
            return None
        if hmac.compare_digest(code, self.key.encode()):
            return OWNER
        return GUEST if hmac.compare_digest(code, self.guest_code().encode()) else None

    def role(self, cookies: str | None) -> str | None:
        """Who a request is from, going by its Cookie header. Without a key there's no lock: everyone is the owner."""
        if not self.locked:
            return OWNER
        try:
            given = SimpleCookie(cookies or "").get(COOKIE)
        except CookieError:
            return None
        value = given.value.encode("utf-8", "replace") if given else b""
        return next((r for r in (OWNER, GUEST) if hmac.compare_digest(value, self.cookie_value(r).encode())), None)


def problem(host: str, key: str) -> str | None:
    """Why the server mustn't start like this, if there's a reason."""
    if key.strip() and len(key.strip()) < SHORTEST_KEY:
        return (f"ACCESS_KEY is too short: use at least {SHORTEST_KEY} characters, such as the output of\n"
                '  python -c "import secrets; print(secrets.token_urlsafe(32))"')
    if host not in LOOPBACK and not key.strip():
        return (f"BIND_HOST={host} lets other devices in, so ACCESS_KEY must be set too. Make one with\n"
                '  python -c "import secrets; print(secrets.token_urlsafe(32))"')
    return None


class DailyLimit:
    """Counts AI requests per UTC day, so a link that spreads can't use up the owner's whole allowance. `guests` is the
    share of `total` that guests can use between them. Kept in memory: a restart starts the count again."""

    def __init__(self, total: int, guests: int, today=lambda: datetime.now(timezone.utc).date()):
        self.total, self.guests, self.today = total, guests, today
        self.day, self.used = None, {OWNER: 0, GUEST: 0}
        self._lock = threading.Lock()

    def spend(self, role: str) -> None:
        """Counts one request, or stops with a message for the page."""
        with self._lock:
            if self.day != self.today():
                self.day, self.used = self.today(), {OWNER: 0, GUEST: 0}
            if role == GUEST and self.used[GUEST] >= self.guests:
                raise SystemExit("Today's AI limit for guests is used up. It starts again at midnight UTC; everything else still works.")
            if sum(self.used.values()) >= self.total:
                raise SystemExit("Today's AI limit is used up. It starts again at midnight UTC; everything else still works.")
            self.used[role] += 1


class PerMinute:
    """Holds guests to `most` requests a minute between them: each can mean one to the SEC or Yahoo."""

    def __init__(self, most: int):
        self.most, self.minute, self.count = most, None, 0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            minute = int(time.monotonic() // 60)
            if minute != self.minute:
                self.minute, self.count = minute, 0
            self.count += 1
            return self.count <= self.most
