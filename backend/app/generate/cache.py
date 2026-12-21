"""Response cache and generation queue (docs/07 "Cache layers" and "Sharing two cores"; Phase 6, step 6.4).

ResponseCache: checked Qwen text keyed by task + sorted product ids + normalised need (+ question), LRU, 2k entries.
Only checked text is stored, so a hit is as true as a fresh answer.

Gate: one generation at a time; at most `limit` (2) wait behind it. A further request raises QueueFull at once and
that user gets the code-built headline only (docs/12 degradation level 1). A waiter that has not got the slot within
`max_wait_s` gives up the same way, so a note never arrives long after its cards.
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager

from backend.app.understand.text import normalize


class QueueFull(RuntimeError):
    pass


def cache_key(task: str, asins: list[str], need: str = "", question: str | None = None) -> tuple:
    return task, tuple(sorted(a for a in asins if a)), normalize(need or ""), normalize(question or "")


class ResponseCache:
    def __init__(self, cap: int = 2000):
        self.cap = cap
        self._d: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: tuple) -> dict | None:
        with self._lock:
            v = self._d.get(key)
            if v is None:
                self.misses += 1
                return None
            self._d.move_to_end(key)
            self.hits += 1
            return v

    def put(self, key: tuple, value: dict) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.cap:
                self._d.popitem(last=False)

    def __len__(self) -> int:
        return len(self._d)


class Gate:
    def __init__(self, limit: int = 2, max_wait_s: float = 12.0):
        self.limit, self.max_wait_s = limit, max_wait_s
        self._lock = asyncio.Lock()
        self.waiting = 0
        self.shed = 0          # requests turned away, for the done-event counters

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    @asynccontextmanager
    async def slot(self):
        if self._lock.locked():
            if self.waiting >= self.limit:
                self.shed += 1
                raise QueueFull(f"{self.waiting} generations already waiting")
            self.waiting += 1
            try:
                await asyncio.wait_for(self._lock.acquire(), self.max_wait_s)
            except asyncio.TimeoutError:
                self.shed += 1
                raise QueueFull(f"waited {self.max_wait_s} s for the generation slot") from None
            finally:
                self.waiting -= 1
        else:
            await self._lock.acquire()
        try:
            yield
        finally:
            self._lock.release()
