"""A cache with a size limit and an age limit, so a server that stays up for months neither fills its memory nor shows
last quarter's figures."""
import threading
import time
from collections import OrderedDict
from collections.abc import MutableMapping

import requests


class Recent(MutableMapping):
    """Behaves like a dict that forgets the least recently used entry beyond `most`, and any older than `age` seconds.
    With `stale`, an entry up to that old is still used if fetching a new one fails because the source can't be reached."""

    def __init__(self, most: int, age: float, stale: float = 0):
        self.most, self.age, self.stale = most, age, stale
        self._items: OrderedDict = OrderedDict()  # key -> (stored at, value)
        self._lock = threading.Lock()
        self._making = [threading.Lock() for _ in range(64)]  # one of these per key, so a value is fetched once, not twice

    def _find(self, key, age: float):
        with self._lock:
            at, value = self._items[key]
            if time.monotonic() - at > age:
                raise KeyError(key)
            self._items.move_to_end(key)
            return value

    def __getitem__(self, key):
        return self._find(key, self.age)

    def __setitem__(self, key, value):
        with self._lock:
            self._items[key] = (time.monotonic(), value)
            self._items.move_to_end(key)
            while len(self._items) > self.most:
                self._items.popitem(last=False)

    def __delitem__(self, key):
        with self._lock:
            del self._items[key]

    def __iter__(self):
        with self._lock:
            return iter(list(self._items))

    def __len__(self):
        return len(self._items)

    def fetch(self, key, make):
        """The value for `key`, from `make()` if there's no recent one. Requests for the same key at once share one call."""
        try:
            return self[key]
        except KeyError:
            pass
        with self._making[hash(key) % len(self._making)]:
            try:
                return self[key]  # another request fetched it while this one waited
            except KeyError:
                pass
            try:
                value = make()
            except requests.RequestException:
                try:
                    return self._find(key, max(self.age, self.stale))
                except KeyError:
                    pass
                raise
            self[key] = value
            return value
