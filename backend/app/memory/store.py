"""Local SQLite store: conversations, preferences, feedback (Phase 7, steps 7.3 and 7.5; docs/08 "Accounts and memory").

One file, `data/app/cartly.db` by default (config `app.db`). No login and no outside service: the data never leaves the
machine, and clearing history deletes the rows (or the user deletes the file).

Writes never sit on the hot path (docs/01 invariant 3). `Store.submit` puts a write on a queue that one background
thread drains, so the API calls it after the last event has been streamed. Reads (the history list, a restored
session after a restart) open their own short connection; the file is in WAL mode, so they do not wait on the writer.

Tables:
  sessions     id, created, updated, title (the first message), state (Session JSON without the photo vector)
  turns        id, session_id, ts, text, kind, route, asins (JSON), note, timings (JSON)
  feedback     id, session_id, turn_id, asin, value (+1 / -1), ts
  preferences  key, value (JSON), updated
"""

from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
from pathlib import Path

from backend.app.memory.session import Session

log = logging.getLogger("cartly.store")

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB = ROOT / "data" / "app" / "cartly.db"
TITLE_CHARS = 80

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, created REAL NOT NULL, updated REAL NOT NULL, title TEXT, state TEXT);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ts REAL NOT NULL, text TEXT NOT NULL, kind TEXT, route TEXT, asins TEXT, note TEXT, timings TEXT);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, id);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, turn_id INTEGER, asin TEXT NOT NULL,
    value INTEGER NOT NULL CHECK (value IN (-1, 1)), ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated REAL NOT NULL);
"""


def _connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _connect(self.path) as con:
            con.executescript(SCHEMA)
        self._q: queue.Queue = queue.Queue()
        self._t = threading.Thread(target=self._drain, name="cartly-store", daemon=True)
        self._t.start()

    # ------------------------------------------------------------ writes (background thread)

    def _drain(self) -> None:
        con = _connect(self.path)
        while True:
            job = self._q.get()
            try:
                if job is None:
                    return
                fn, args = job
                with con:
                    fn(con, *args)
            except Exception:
                log.exception("store write failed")
            finally:
                self._q.task_done()

    def submit(self, fn, *args) -> None:
        """Queue fn(con, *args); it runs on the writer thread inside one transaction."""
        self._q.put((fn, args))

    def flush(self) -> None:
        """Wait for queued writes (tests, shutdown)."""
        self._q.join()

    def close(self) -> None:
        self._q.put(None)
        self._t.join(timeout=5)

    def save_turn(self, s: Session, text: str, kind: str | None, route: str | None, asins: list[str],
                  note: str | None, timings: dict) -> None:
        state = s.model_dump_json(exclude={"image_vec"})
        self.submit(_save_turn, s.id, time.time(), text, kind, route, asins, note, timings, state)

    def add_feedback(self, asin: str, value: int, session_id: str | None = None, turn_id: int | None = None) -> None:
        self.submit(_add_feedback, session_id, turn_id, asin, 1 if value > 0 else -1, time.time())

    def set_preference(self, key: str, value) -> None:
        self.submit(_set_preference, key, json.dumps(value, ensure_ascii=False), time.time())

    def clear(self, session_id: str | None = None) -> None:
        """Delete one conversation, or all history (conversations and feedback; preferences stay)."""
        self.submit(_clear, session_id)

    # ------------------------------------------------------------ reads (caller's thread)

    def _read(self, sql: str, args=()) -> list[sqlite3.Row]:
        con = _connect(self.path)
        try:
            return con.execute(sql, args).fetchall()
        finally:
            con.close()

    def conversations(self, limit: int = 50) -> list[dict]:
        rows = self._read("SELECT s.id, s.created, s.updated, s.title, COUNT(t.id) AS turns FROM sessions s "
                          "LEFT JOIN turns t ON t.session_id = s.id GROUP BY s.id ORDER BY s.updated DESC LIMIT ?",
                          (limit,))
        return [dict(r) for r in rows]

    def turns(self, session_id: str) -> list[dict]:
        rows = self._read("SELECT id, ts, text, kind, route, asins, note, timings FROM turns "
                          "WHERE session_id = ? ORDER BY id", (session_id,))
        out = []
        for r in rows:
            d = dict(r)
            d["asins"] = json.loads(d["asins"] or "[]")
            d["timings"] = json.loads(d["timings"] or "{}")
            out.append(d)
        return out

    def load_session(self, session_id: str) -> Session | None:
        rows = self._read("SELECT state FROM sessions WHERE id = ?", (session_id,))
        if not rows or not rows[0]["state"]:
            return None
        try:
            return Session.model_validate_json(rows[0]["state"])
        except Exception:
            log.warning("saved session %s does not load; starting fresh", session_id)
            return None

    def feedback(self, session_id: str | None = None) -> list[dict]:
        if session_id:
            rows = self._read("SELECT * FROM feedback WHERE session_id = ? ORDER BY id", (session_id,))
        else:
            rows = self._read("SELECT * FROM feedback ORDER BY id")
        return [dict(r) for r in rows]

    def preferences(self) -> dict:
        return {r["key"]: json.loads(r["value"]) for r in self._read("SELECT key, value FROM preferences")}


def _save_turn(con, sid, ts, text, kind, route, asins, note, timings, state) -> None:
    con.execute("INSERT INTO sessions (id, created, updated, title, state) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET updated = excluded.updated, state = excluded.state",
                (sid, ts, ts, text[:TITLE_CHARS], state))
    con.execute("INSERT INTO turns (session_id, ts, text, kind, route, asins, note, timings) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (sid, ts, text, kind, route, json.dumps(asins), note, json.dumps(timings)))


def _add_feedback(con, sid, turn_id, asin, value, ts) -> None:
    if turn_id is None and sid:        # the turn whose cards were on screen: the session's latest saved turn
        turn_id = con.execute("SELECT MAX(id) FROM turns WHERE session_id = ?", (sid,)).fetchone()[0]
    con.execute("INSERT INTO feedback (session_id, turn_id, asin, value, ts) VALUES (?, ?, ?, ?, ?)",
                (sid, turn_id, asin, value, ts))


def _set_preference(con, key, value, ts) -> None:
    con.execute("INSERT INTO preferences (key, value, updated) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated = excluded.updated", (key, value, ts))


def _clear(con, sid) -> None:
    if sid:
        con.execute("DELETE FROM feedback WHERE session_id = ?", (sid,))
        con.execute("DELETE FROM sessions WHERE id = ?", (sid,))
    else:
        con.execute("DELETE FROM feedback")
        con.execute("DELETE FROM turns")
        con.execute("DELETE FROM sessions")
