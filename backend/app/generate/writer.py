"""The language layer's entry point (docs/06; Phase 6, steps 6.2 to 6.4).

    w = get_writer()
    async for ev in w.for_decision(decision, session):      # after the router, once the cards are sent
        ...
    python -X utf8 -m backend.app.generate.writer "jeans for men under 2000" [--session s.json] [--no-laya]

Events, in order (Phase 7 maps them onto the /turn stream of docs/01):

  {"event": "headline", "text": str}                      code-built, before any model call (may be absent)
  {"event": "note", "delta": str}                         a checked sentence (or compare line), as soon as complete
  {"event": "note_end", "task", "text", "cached", "skipped", "check", "usage", "degraded"}

Events are safe to forward to the browser: errors carry a fixed `skipped` code, and `check` holds verdicts and
reasons only (client_check). Server details, the raw output and the dropped sentences go to the log.

Streaming is gated by sentence: tokens are held until a sentence (or a "- " line) is complete, the check runs on
it, and only a passing one is sent. So nothing the check would drop ever reaches the screen, at the price of the
first words arriving with the first full sentence rather than the first token.

Three tasks: `note` for searches, `answer` for a product question, `compare` for a comparison. Qwen is skipped
(docs/06 "When Qwen is skipped") for canned replies, sort and page, "more like this", and a specific search Laya
says needs no explanation; the queue sheds a third waiting note (level 1); a down or slow server falls back the
same way. In each case `note_end` says why in `skipped` and the headline stands alone.

`rewrite(message, parse, session)` is the router's slow-path hook: one schema-constrained call that can return a
search string and nothing else (docs/12); any failure returns None and the router shows chips.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from typing import AsyncIterator, Callable

from backend.app import config
from backend.app.generate import facts as F, headline as H, prompts
from backend.app.generate.cache import Gate, QueueFull, ResponseCache, cache_key
from backend.app.generate.check import FactsIndex, check, split_units, strip_thinking, unit_issues
from backend.app.generate.llm import LlamaClient, QwenUnavailable, get_client
from backend.app.memory.session import Session

log = logging.getLogger("cartly.writer")

TASK_FOR_ROUTE = {"product_question": "answer", "compare": "compare"}
SPECIFIC = 2           # Laya's specificity choice at which a search is specific enough to skip the note


def client_check(c) -> dict:
    """The check as the browser may see it: verdicts and reasons, never the dropped text or the raw output, which
    may hold the very claims the check removed. The full detail goes to the log."""
    return {"faithful": c.faithful, "format_ok": c.format_ok, "format_issues": c.format_issues,
            "dropped": [w for _, w in c.dropped]}


def skip_reason(d) -> str | None:
    """Why this decision gets no Qwen call, or None when it gets one (docs/06 "When Qwen is skipped")."""
    if d.kind in ("canned", "ask_which", "reorder"):
        return {"reorder": "sort or page"}.get(d.kind, d.kind)
    if d.kind == "answer_needed":
        return None if d.targets else "no product"
    if d.kind not in ("search", "clarify") or not d.result or not d.result.get("items"):
        return "no results"
    if d.route == "similar_to":
        return "more like this"
    a = d.answers or {}
    spec = (a.get("specificity") or {}).get("choice")
    if a and not d.needs_explanation and spec is not None and int(spec) >= SPECIFIC:
        return "specific search"
    return None


class Writer:
    def __init__(self, client: LlamaClient | None = None, cache: ResponseCache | None = None,
                 gate: Gate | None = None, lookup: Callable | None = None, profile: str | None = None):
        cfg = config.settings()["qwen"]
        self.client = client or get_client()
        self.cache = cache or ResponseCache(cfg["cache_size"])
        self.gate = gate or Gate(cfg["queue_limit"], cfg["timeouts"]["total_s"])
        self.profile = profile
        self._lookup = lookup

    def lookup(self, asins: list[str]) -> list[dict]:
        if self._lookup is None:
            from backend.app.understand.router import _default_lookup
            self._lookup = _default_lookup(self.profile)
        return [(r[0] if isinstance(r, tuple) else r) for r in self._lookup(asins)]

    # ---- from a router decision

    async def for_decision(self, d, session: Session | None = None) -> AsyncIterator[dict]:
        why = skip_reason(d)
        task = TASK_FOR_ROUTE.get(d.route, "note") if d.kind == "answer_needed" else "note"
        if task == "note":
            items = (d.result or {}).get("items") or []
            payloads = [r.get("payload") or {} for r in items]
            head = H.search(items)
            question = None
        else:
            payloads = [p for p in self.lookup(d.targets) if p]
            head = H.product(payloads[0]) if task == "answer" and payloads else H.compare(payloads)
            question = session.messages[-1] if session and session.messages else None
        if head:
            yield {"event": "headline", "text": head}
        if why:
            yield self._end(task, skipped=why)
            return
        async for ev in self.explain(task, payloads, d.plan, question=question):
            yield ev

    # ---- one task on given products

    async def explain(self, task: str, payloads: list[dict], plan=None, question: str | None = None,
                      profile: str | None = None) -> AsyncIterator[dict]:
        f = F.build(payloads, plan, profile=profile, question=question if task == "answer" else None,
                    data_profile=self.profile)
        if not f.lines:
            yield self._end(task, skipped="no products")
            return
        key = cache_key(task, f.asins, f.need, f.question)
        hit = self.cache.get(key)
        if hit is not None:
            for u in hit["kept"]:
                yield {"event": "note", "delta": u}
            yield self._end(task, text=hit["text"], cached=True, check=hit["check"])
            return
        idx = FactsIndex(f)
        msgs = prompts.messages(task, f.need, f.lines, f.style, f.question)
        raw, sent, usage = "", 0, None
        try:
            async with self.gate.slot():
                async for ev in self.client.stream(msgs, task):
                    if "done" in ev:
                        usage = ev["done"]
                        continue
                    raw += ev["token"]
                    if "<think" in raw and "</think>" not in raw:
                        continue
                    units = split_units(strip_thinking(raw), task)[:-1]     # the last may still grow
                    for u in units[sent:]:
                        if not unit_issues(u, idx):
                            yield {"event": "note", "delta": u}
                    sent = max(sent, len(units))
        except QueueFull as e:
            log.info("note shed: %s", e)
            yield self._end(task, skipped="queue full", degraded=1)
            return
        except QwenUnavailable as e:
            log.warning("Qwen unavailable: %s", e)       # the detail (URL, server reply) stays in the log
            yield self._end(task, skipped="qwen unavailable", degraded=1)
            return
        c = check(raw, idx, task, usage.finish_reason if usage else None)
        units = split_units(strip_thinking(raw), task)
        for u in units[sent:]:
            if u in c.kept:
                yield {"event": "note", "delta": u}
        if c.dropped:
            log.info("check dropped %s; raw: %r", c.to_dict()["dropped"], raw)
        summary = client_check(c)
        if c.text:
            self.cache.put(key, {"text": c.text, "kept": c.kept, "check": summary})
        yield self._end(task, text=c.text, check=summary, usage=usage.to_dict() if usage else None)

    @staticmethod
    def _end(task, text="", cached=False, skipped=None, check=None, usage=None, degraded=0) -> dict:
        return {"event": "note_end", "task": task, "text": text, "cached": cached, "skipped": skipped,
                "check": check, "usage": usage, "degraded": degraded}

    # ---- the slow path

    def rewrite(self, message: str, parse=None, session: Session | None = None) -> str | None:
        try:
            text, _ = self.client.complete(prompts.rewrite_messages(message), "rewrite",
                                           schema=prompts.REWRITE_SCHEMA,
                                           timeout_s=config.settings()["qwen"]["timeouts"]["rewrite_s"])
            out = json.loads(strip_thinking(text))
        except (QwenUnavailable, ValueError) as e:
            log.info("rewrite failed: %s", e)
            return None
        s = out.get("search") if isinstance(out, dict) and set(out) == {"search"} else None
        if not isinstance(s, str):
            return None
        s = " ".join(s.split())[:80]
        return s if any(ch.isalpha() for ch in s) else None


def collect(agen) -> list[dict]:
    """Run an event stream to the end (CLI, evaluations, tests)."""
    async def run():
        return [ev async for ev in agen]
    return asyncio.run(run())


_WRITER: Writer | None = None


def get_writer() -> Writer:
    global _WRITER
    if _WRITER is None:
        _WRITER = Writer(profile=config.profile_name())
    return _WRITER


def main():
    ap = argparse.ArgumentParser(description="Route one message, then write its note, answer or comparison.")
    ap.add_argument("message")
    ap.add_argument("--session", help="JSON file holding the session (created if missing)")
    ap.add_argument("--no-laya", action="store_true", help="rules only (degradation level 2)")
    ap.add_argument("--profile", default=None, help="data profile: lite or full")
    a = ap.parse_args()
    import os
    from backend.app.understand.router import Router
    s = Session()
    if a.session and os.path.exists(a.session):
        s = Session.model_validate_json(open(a.session, encoding="utf-8").read())
    w = Writer(profile=a.profile or config.profile_name())
    r = Router(laya=False if a.no_laya else None, profile=a.profile or config.profile_name(), slow_path=w.rewrite)
    d = r.route(a.message, s)
    print(json.dumps({"kind": d.kind, "route": d.route, "reason": d.reason, "reply": d.reply,
                      "items": [i["title"] for i in d.to_dict().get("items", [])[:4]]}, indent=1, ensure_ascii=False))
    for ev in collect(w.for_decision(d, s)):
        print(json.dumps(ev, ensure_ascii=False, default=str))
    if a.session:
        with open(a.session, "w", encoding="utf-8") as fh:
            fh.write(s.model_dump_json(exclude={"image_vec"}, indent=1))


if __name__ == "__main__":
    main()
