"""In-process session state (Phase 5, step 5.7; docs/01: follow-ups must not wait on a remote database).

One `Session` per conversation, small and serialisable. `Session.context()` is the only way the screen reaches Laya:
it returns exactly `state.CONTEXT_KEYS`, as the training rows carry them.

`SessionStore` keeps sessions in a dict with LRU eviction (a cap) and a TTL, behind a lock. Persistence is the local SQLite
file in `store.py` (Phase 7), written after each turn and read back once after a restart.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict

from pydantic import BaseModel, Field

from backend.app.retrieve.plan import QueryPlan

FOCUS_WORDS = 6


def short_title(title: str | None, n: int = FOCUS_WORDS) -> str | None:
    """The first words of a title, cut at a bracket, comma or bar (as the Laya training rows show products)."""
    if not title:
        return None
    for sep in "(|,[":
        title = title.split(sep)[0]
    return " ".join(title.split()[:n]) or None


class Session(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    updated_at: float = Field(default_factory=time.time)
    last_plan: QueryPlan | None = None
    last_query: str | None = None          # the search text a person would recognise
    last_intent: str | None = None
    shown: list[str] = Field(default_factory=list)            # ASINs on screen, in order
    shown_titles: list[str | None] = Field(default_factory=list)
    shown_prices: list[float | None] = Field(default_factory=list)
    result_ids: list[str] = Field(default_factory=list)       # the full ranked set, for paging
    page: int = 1
    focus_asin: str | None = None          # the product open or last referred to
    focus_title: str | None = None
    image_vec: list[float] | None = None   # the uploaded photo's SigLIP2 vector
    turns: int = 0
    messages: list[str] = Field(default_factory=list)         # the last few, for Phase 7

    @property
    def has_image(self) -> bool:
        return self.image_vec is not None

    def context(self) -> dict:
        return {"has_results": bool(self.shown), "last_query": self.last_query, "focus_product": self.focus_title,
                "has_image": self.has_image, "last_intent": self.last_intent}

    def set_results(self, items: list[dict], order: list[str] | None, page: int = 1) -> None:
        """Store a page of ranked items (engine `items`) and the full order behind it."""
        self.shown = [r["asin"] for r in items]
        self.shown_titles = [(r.get("payload") or {}).get("title") for r in items]
        self.shown_prices = [(r.get("payload") or {}).get("price_inr") for r in items]
        self.result_ids = list(order) if order else list(self.shown)
        self.page = page

    def set_focus(self, asin: str | None) -> None:
        self.focus_asin = asin
        title = None
        if asin and asin in self.shown:
            title = self.shown_titles[self.shown.index(asin)]
        self.focus_title = short_title(title) if asin else None

    def note_message(self, message: str, keep: int = 6) -> None:
        self.turns += 1
        self.messages = (self.messages + [message])[-keep:]
        self.updated_at = time.time()

    def reset(self) -> None:
        keep = {"id": self.id, "turns": self.turns, "messages": self.messages}
        for k, v in Session(**keep).__dict__.items():
            setattr(self, k, v)


class SessionStore:
    def __init__(self, cap: int = 2000, ttl_s: float = 2 * 3600):
        self.cap, self.ttl_s = cap, ttl_s
        self._d: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, sid: str | None) -> Session:
        """The live session with this id, or a new one (an unknown or expired id starts fresh under that id)."""
        now = time.time()
        with self._lock:
            s = self._d.get(sid) if sid else None
            if s is not None and now - s.updated_at > self.ttl_s:
                del self._d[sid]
                s = None
            if s is None:
                s = Session(id=sid) if sid else Session()
                self._d[s.id] = s
            self._d.move_to_end(s.id)
            while len(self._d) > self.cap:
                self._d.popitem(last=False)
            return s

    def put(self, s: Session) -> None:
        with self._lock:
            s.updated_at = time.time()
            self._d[s.id] = s
            self._d.move_to_end(s.id)
            while len(self._d) > self.cap:
                self._d.popitem(last=False)

    def drop(self, sid: str) -> None:
        with self._lock:
            self._d.pop(sid, None)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()

    def __len__(self) -> int:
        return len(self._d)
