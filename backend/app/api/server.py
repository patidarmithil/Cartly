"""The local API: one address for the page, the turn stream, uploads and history (Phase 7; docs/01, docs/08).

    python -X utf8 -m uvicorn backend.app.api.server:app --host 127.0.0.1 --port 8000
    open http://127.0.0.1:8000

POST /turn {text, session_id?, more_like?} returns a server-sent event stream shaped like docs/01:

  session      {"id"}
  notice       {"text"}                              the message was cut, or the session hit its turn cap
  status       {"stage": "understanding" | "searching" | "writing"}
  filters      {"chips": [{"label", "kind"}], "relaxed": str | None, "sort": str}
  cards        {"items": [card], "keep": bool}      keep: the page leaves the grid as it is
  note         {"text"} replaces the note, {"delta"} appends a checked sentence, {"muted"} says why it is short
  suggestions  {"chips": [str]}
  done         {"understood_ms", "searched_ms", "wrote_ms", "total_ms", "kind", "route"}
  error        {"message"}                          fixed text; the detail goes to the log

more_like: an ASIN from a card's "more like this" button; the turn becomes a similar-to search anchored on it.

POST /turn/image (multipart: file, text?, session_id?) checks the photo (2 MB cap, JPEG, PNG or WebP by its first
bytes), resizes it in memory, encodes it with SigLIP2 and streams the same events. The photo is never written to disk.

History lives in the local SQLite file (backend/app/memory/store.py), written after the stream ends:

  GET    /history                    conversations, newest first
  GET    /history/{session_id}       one conversation's turns
  DELETE /history[?session_id=...]   clear one conversation, or all history and feedback
  POST   /feedback {asin, value, session_id?}      value +1 or -1
  GET    /preferences, PUT /preferences {key: value, ...}

Sessions are read from memory on the hot path; after a restart a known session id is restored from the file once.
No new dependencies: FastAPI, uvicorn, python-multipart and Pillow are already installed, and the stream is written
by hand.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pydantic import BaseModel

from backend.app import config
from backend.app.memory.session import Session, SessionStore
from backend.app.memory.store import Store

log = logging.getLogger("cartly.api")

ROOT = Path(__file__).resolve().parents[3]
WEB = ROOT / "frontend"
CARD_FIELDS = ["title", "brand", "author", "image_url", "url", "price_inr", "mrp_inr", "discount_pct", "rating",
               "rating_count", "category_l1", "category_l2"]
SKIP_TEXT = {"qwen unavailable": "writer offline, headline only", "queue full": "writer busy, headline only"}
IMAGE_MAGIC = {b"\xff\xd8\xff": "jpeg", b"\x89PNG\r\n\x1a\n": "png"}
MORE_LIKE_TEXT = "more like this one"
PHOTO_TEXT = "more like this photo"


def app_cfg() -> dict:
    return {"db": "data/app/cartly.db", "message_chars": 300, "image_max_bytes": 2 * 1024 * 1024, "image_side": 512,
            "turns_per_minute": 20, "turns_per_day": 500, "log_text": False,
            "allowed_hosts": ["127.0.0.1", "localhost"], **(config.settings().get("app") or {})}


CFG = app_cfg()
sessions = SessionStore()
store: Store | None = None


def get_store() -> Store:
    global store
    if store is None:
        p = Path(CFG["db"])
        store = Store(p if p.is_absolute() else ROOT / p)
    return store


class RateLimit:
    """Turns per session per minute and per day (docs/12 section 5), in memory."""

    def __init__(self, per_minute: int, per_day: int):
        self.per_minute, self.per_day = per_minute, per_day
        self._t: dict[str, deque] = defaultdict(deque)

    def allow(self, sid: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        q = self._t[sid]
        while q and now - q[0] > 86400:
            q.popleft()
        if len(q) >= self.per_day or sum(1 for x in q if now - x < 60) >= self.per_minute:
            return False
        q.append(now)
        return True


limits = RateLimit(CFG["turns_per_minute"], CFG["turns_per_day"])


def get_session(sid: str | None) -> Session:
    """The live session, or the saved one after a restart, or a new one."""
    s = sessions.get(sid)
    if sid and s.turns == 0 and not s.shown:
        saved = get_store().load_session(sid)
        if saved is not None:
            sessions.put(saved)
            return saved
    return s


def warm() -> None:
    """Load Laya, the encoders and the payload cache once, so the first real query does not pay a minute of start-up."""
    from backend.app.understand.router import route
    t = time.perf_counter()
    try:
        route("running shoes", Session())
        log.warning("warm-up done in %.1f s", time.perf_counter() - t)
    except Exception:
        log.exception("warm-up failed (is Qdrant running?)")


@asynccontextmanager
async def lifespan(_app):
    get_store()
    asyncio.get_running_loop().run_in_executor(None, warm)     # the page is served at once while this runs
    yield
    get_store().flush()


app = FastAPI(title="cartly local", lifespan=lifespan)
# Local only, and safe from other websites in the same browser: a Host other than this machine's name is refused
# (DNS rebinding: evil.example resolving to 127.0.0.1 would otherwise read and clear the history), and a write
# whose Origin is another site is refused (a cross-site form post to /turn/image or /feedback). Requests without
# an Origin, such as curl, are allowed.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(CFG["allowed_hosts"]))


@app.middleware("http")
async def same_origin_writes(request: Request, call_next):
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD", "OPTIONS") and origin is not None:
        host = origin.split("://", 1)[-1].split(":", 1)[0].strip("[]")
        if host not in CFG["allowed_hosts"]:
            return JSONResponse({"error": "cross-site request refused"}, status_code=403)
    return await call_next(request)


class Turn(BaseModel):
    text: str
    session_id: str | None = None
    more_like: str | None = None


class Feedback(BaseModel):
    asin: str
    value: int
    session_id: str | None = None


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def label(v) -> str:
    return str(v).replace("_", " ")


def chips(plan) -> list[dict]:
    """The plan's constraints as removable chips: what the system understood from the sentence."""
    if plan is None:
        return []
    out = []
    if plan.profile:
        out.append({"label": label(plan.profile), "kind": "category"})
    for kind, d in (("hard", plan.hard_filters), ("soft", plan.soft_filters), ("boost", plan.boosts)):
        for f, vals in d.items():
            for v in vals:
                out.append({"label": label(v), "kind": f, "strength": kind})
    for f, vals in plan.exclude.items():
        for v in vals:
            out.append({"label": "not " + label(v), "kind": "exclude"})
    p = plan.price
    if p.max_inr and p.min_inr:
        out.append({"label": f"₹{p.min_inr:,.0f}–₹{p.max_inr:,.0f}", "kind": "price"})
    elif p.max_inr:
        out.append({"label": f"under ₹{p.max_inr:,.0f}", "kind": "price"})
    elif p.min_inr:
        out.append({"label": f"above ₹{p.min_inr:,.0f}", "kind": "price"})
    seen, uniq = set(), []
    for c in out:
        if c["label"].lower() not in seen:
            seen.add(c["label"].lower())
            uniq.append(c)
    return uniq


def card(asin: str, payload: dict, reasons=None) -> dict:
    return {"asin": asin, **{k: payload.get(k) for k in CARD_FIELDS}, "reasons": reasons or []}


def suggestions(items: list[dict], plan) -> list[str]:
    if not items:
        return []
    out = ["cheaper ones", "sort by rating", "show more"]
    brands = [c.get("brand") for c in items if c.get("brand")]
    if brands and not (plan and (plan.hard_filters.get("brand_key") or plan.soft_filters.get("brand_key"))):
        top = max(set(brands), key=brands.count)
        out.insert(1, f"only {top}")
    if len(items) >= 2:
        out.append("compare the first two")
    return out


def check_image(data: bytes) -> str | None:
    """The photo's type from its first bytes, or None. Checked before anything decodes it."""
    for magic, kind in IMAGE_MAGIC.items():
        if data.startswith(magic):
            return kind
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def open_image(data: bytes, side: int):
    """Decode and shrink in memory. Raises ValueError for anything Pillow cannot read."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data))
        im.verify()
        im = Image.open(io.BytesIO(data))
        im = im.convert("RGB")
    except Exception as e:
        raise ValueError(str(e)) from e
    im.thumbnail((side, side))
    return im


def encode_photo(data: bytes):
    from backend.app.retrieve.encoders import get_image_encoder
    return get_image_encoder().encode_image(open_image(data, CFG["image_side"]))


async def run_turn(t: Turn, image_vec=None):
    from backend.app.generate.writer import get_writer
    from backend.app.understand.router import route

    t0 = time.perf_counter()
    s = get_session(t.session_id)
    yield sse("session", {"id": s.id})
    if not limits.allow(s.id):
        yield sse("notice", {"text": "That's a lot of messages in a short time. Wait a minute and try again."})
        yield sse("done", {"total_ms": 0, "kind": "limited", "route": "rate_limit"})
        return
    text = (t.text or "").strip()
    if len(text) > CFG["message_chars"]:
        text = text[:CFG["message_chars"]]
        yield sse("notice", {"text": f"Your message was cut to {CFG['message_chars']} characters."})
    if t.more_like:
        s.set_focus(t.more_like)
        text = text or MORE_LIKE_TEXT
    if not text:
        text = PHOTO_TEXT if image_vec is not None else ""
    if not text:
        yield sse("error", {"message": "Type what you are looking for."})
        return
    if CFG["log_text"]:
        log.info("turn %s: %s", s.id, text)

    yield sse("status", {"stage": "understanding"})
    try:
        d = await asyncio.to_thread(route, text, s, image_vec)
    except Exception:
        log.exception("route failed")
        yield sse("error", {"message": "Couldn't reach the catalog. Is Qdrant running?"})
        return
    sessions.put(s)
    t_route = time.perf_counter()
    searched = float(d.timings_ms.get("search") or 0)

    items: list[dict] = []
    if d.result is not None:
        items = [card(r["asin"], r.get("payload") or {}, r.get("reasons")) for r in d.result.get("items", [])[:12]]
    elif d.kind == "reorder" and d.targets:
        looked = await asyncio.to_thread(get_writer().lookup, d.targets)
        items = [card(a, p or {}) for a, p in zip(d.targets, looked)]

    if d.plan is not None or d.result is not None:
        relaxed = (d.result or {}).get("message")
        yield sse("filters", {"chips": chips(d.plan), "relaxed": relaxed, "sort": d.plan.sort if d.plan else None})
    if d.result is not None or d.kind == "reorder":
        yield sse("status", {"stage": "searching"})
        yield sse("cards", {"items": items, "keep": False})
    else:
        yield sse("cards", {"items": [], "keep": True})

    note: list[str] = []
    if d.reply or d.notice:
        note = [d.reply or d.notice]
        yield sse("note", {"text": note[0]})
    if d.kind == "clarify" and not d.reply and d.result is None:
        note = ["Tell me a little more: what kind of product, and for whom?"]
        yield sse("note", {"text": note[0]})
    if d.kind == "ask_which":
        note = ["Which one do you mean? Say “the first one” or “the third one”."]
        yield sse("note", {"text": note[0]})

    t_w = time.perf_counter()
    if d.kind in ("search", "clarify", "answer_needed", "reorder") and not d.reply:
        yield sse("status", {"stage": "writing"})
        try:
            async for ev in get_writer().for_decision(d, s):
                if ev["event"] == "headline":
                    note = [ev["text"]]
                    yield sse("note", {"text": ev["text"]})
                elif ev["event"] == "note":
                    note.append(ev["delta"])
                    yield sse("note", {"delta": ev["delta"]})
                elif ev["event"] == "note_end" and ev.get("skipped"):
                    sk = ev["skipped"]
                    if sk in SKIP_TEXT:
                        yield sse("note", {"muted": SKIP_TEXT[sk]})
        except Exception:
            log.exception("writer failed")
            yield sse("note", {"muted": "writer failed, headline only"})
    t_end = time.perf_counter()

    sugg = [c["label"] for c in d.chips] if d.chips else suggestions(items, d.plan)
    yield sse("suggestions", {"chips": sugg})
    route_ms = (t_route - t0) * 1000
    timings = {"understood_ms": round(route_ms - searched), "searched_ms": round(searched),
               "wrote_ms": round((t_end - t_w) * 1000), "total_ms": round((t_end - t0) * 1000)}
    yield sse("done", {**timings, "kind": d.kind, "route": d.route, "degraded": d.degraded})
    # after the last event: the write is queued, and the writer thread does it off the hot path (step 7.5)
    get_store().save_turn(s, text, d.kind, d.route, [c["asin"] for c in items], "".join(note).strip() or None,
                          timings)


def stream(gen) -> StreamingResponse:
    return StreamingResponse(gen, media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/turn")
async def turn(t: Turn):
    return stream(run_turn(t))


@app.post("/turn/image")
async def turn_image(file: UploadFile = File(...), text: str = Form(""), session_id: str | None = Form(None)):
    cap = CFG["image_max_bytes"]
    data = await file.read(cap + 1)
    if len(data) > cap:
        return JSONResponse({"error": f"That photo is over {cap // (1024 * 1024)} MB. Try a smaller one."}, 413)
    if check_image(data) is None:
        return JSONResponse({"error": "Send a JPEG, PNG or WebP photo."}, 415)
    try:
        vec = await asyncio.to_thread(encode_photo, data)
    except ValueError:
        return JSONResponse({"error": "That photo could not be read. Try another one."}, 400)
    finally:
        del data
    return stream(run_turn(Turn(text=text, session_id=session_id), image_vec=vec))


@app.get("/history")
async def history():
    return {"conversations": await asyncio.to_thread(get_store().conversations)}


@app.get("/history/{session_id}")
async def history_one(session_id: str):
    return {"id": session_id, "turns": await asyncio.to_thread(get_store().turns, session_id)}


@app.delete("/history")
async def clear_history(session_id: str | None = None):
    get_store().clear(session_id)
    await asyncio.to_thread(get_store().flush)     # a restore right after must not find the cleared rows
    if session_id:
        sessions.drop(session_id)
    else:
        sessions.clear()
    return {"cleared": session_id or "all"}


@app.post("/feedback")
async def feedback(f: Feedback):
    if f.value not in (-1, 1):
        return JSONResponse({"error": "value must be 1 or -1"}, 422)
    get_store().add_feedback(f.asin, f.value, f.session_id)
    return {"ok": True}


@app.get("/preferences")
async def preferences():
    return await asyncio.to_thread(get_store().preferences)


@app.put("/preferences")
async def set_preferences(prefs: dict):
    for k, v in prefs.items():
        get_store().set_preference(str(k), v)
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
