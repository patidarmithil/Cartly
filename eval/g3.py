"""G3 conversation scripts through the API, end to end (Phase 7, step 7.6; docs/09 "Conversation (G3)").

    python -X utf8 eval/g3.py                          # in-process: the real router, engine and writer
    python -X utf8 eval/g3.py --url http://127.0.0.1:8000   # a server that is already running
    python -X utf8 eval/g3.py --only ex03 --verbose

Needs Qdrant running (python phase4/run.py up); Qwen is optional (a down writer gives the headline only, which the
checks accept unless a turn asks for `note_words`).

Scripts: eval/g3/g3.jsonl, one conversation per line:

  {"id": "c01", "about": "...", "turns": [
     {"text": "blue running shoes under 3000",
      "expect": {"route": "new_search", "kind": "search", "cards": true, "chips": ["blue", "under ₹3,000"]}},
     {"more_like": 2, "expect": {"route": "similar_to"}},              # the "more like this" button on card 2
     ...]}

Checks per turn (each optional): route (one name or a list), kind, cards (true: at least one card; false: none;
an int: at least that many), chips (labels that must appear in the filter chips, case-insensitive), no_chips
(labels that must not), note (true: a non-empty note), note_words (words the note must contain), max_price (every
card at or under it), brand (every card's brand, case-insensitive). A script passes when every turn passes.

Writes data/eval/g3/run.json and prints the two numbers docs/09 asks for: turns routed correctly (target >= 90%)
and scripts passing end to end (Phase 7 exit: all of them).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCRIPTS = ROOT / "eval" / "g3" / "g3.jsonl"
OUT = ROOT / "data" / "eval" / "g3" / "run.json"


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            out.append((lines["event"], json.loads(lines.get("data") or "{}")))
    return out


def summarise(events: list[tuple[str, dict]]) -> dict:
    """One turn's stream as the facts the checks look at."""
    r = {"route": None, "kind": None, "cards": [], "chips": [], "note": "", "error": None, "session": None}
    for name, d in events:
        if name == "session":
            r["session"] = d["id"]
        elif name == "filters":
            r["chips"] = [c["label"] for c in d.get("chips") or []]
        elif name == "cards" and not d.get("keep"):
            r["cards"] = d.get("items") or []
        elif name == "note":
            if "text" in d:
                r["note"] = d["text"]
            elif "delta" in d:
                r["note"] += d["delta"]
        elif name == "done":
            r["route"], r["kind"] = d.get("route"), d.get("kind")
        elif name == "error":
            r["error"] = d.get("message")
    return r


def check(expect: dict, got: dict) -> list[str]:
    """The failed checks, as short readable lines (empty: the turn passed)."""
    bad = []
    if got["error"]:
        return [f"error: {got['error']}"]
    if "route" in expect:
        want = expect["route"] if isinstance(expect["route"], list) else [expect["route"]]
        if got["route"] not in want:
            bad.append(f"route {got['route']} not in {want}")
    if "kind" in expect and got["kind"] != expect["kind"]:
        bad.append(f"kind {got['kind']} != {expect['kind']}")
    if "cards" in expect:
        n, want = len(got["cards"]), expect["cards"]
        if want is True and n == 0 or want is False and n > 0 or (type(want) is int and n < want):
            bad.append(f"cards {n} (want {want})")
    chips = [c.lower() for c in got["chips"]]
    for c in expect.get("chips", []):
        if c.lower() not in chips:
            bad.append(f"chip '{c}' missing from {got['chips']}")
    for c in expect.get("no_chips", []):
        if c.lower() in chips:
            bad.append(f"chip '{c}' should be gone")
    if expect.get("note") and not got["note"].strip():
        bad.append("no note")
    for w in expect.get("note_words", []):
        if w.lower() not in got["note"].lower():
            bad.append(f"note lacks '{w}'")
    if "max_price" in expect:
        over = [c["asin"] for c in got["cards"] if (c.get("price_inr") or 0) > expect["max_price"]]
        if over:
            bad.append(f"{len(over)} cards over ₹{expect['max_price']}")
    if "brand" in expect:
        other = {c.get("brand") for c in got["cards"] if (c.get("brand") or "").lower() != expect["brand"].lower()}
        if other:
            bad.append(f"other brands {sorted(map(str, other))[:3]}")
    return bad


class InProcess:
    """The API app in this process, with a throwaway history file."""

    def __init__(self):
        from fastapi.testclient import TestClient

        from backend.app.api import server
        from backend.app.memory.store import Store
        self._tmp = tempfile.TemporaryDirectory()
        server.store = Store(Path(self._tmp.name) / "g3.db")
        server.limits = server.RateLimit(10 ** 6, 10 ** 6)
        self.c = TestClient(server.app, base_url="http://127.0.0.1")

    def turn(self, body: dict) -> str:
        return self.c.post("/turn", json=body).text


class Remote:
    def __init__(self, url: str):
        import httpx
        self.c, self.url = httpx.Client(timeout=120), url.rstrip("/")

    def turn(self, body: dict) -> str:
        return self.c.post(self.url + "/turn", json=body).text


def run_script(api, script: dict, verbose: bool = False) -> dict:
    sid, shown, turns = None, [], []
    for i, t in enumerate(script["turns"]):
        body = {"text": t.get("text", ""), "session_id": sid}
        if "more_like" in t:
            k = int(t["more_like"])
            body["more_like"] = shown[k - 1]["asin"] if 0 < k <= len(shown) else None
        got = summarise(parse_sse(api.turn(body)))
        sid = got["session"] or sid
        if got["cards"]:
            shown = got["cards"]
        bad = check(t.get("expect") or {}, got)
        turns.append({"i": i + 1, "text": t.get("text") or f"[more like {t.get('more_like')}]", "route": got["route"],
                      "kind": got["kind"], "cards": len(got["cards"]), "chips": got["chips"],
                      "note": got["note"][:200], "failed": bad,
                      "route_ok": not any(b.startswith("route") or b.startswith("error") for b in bad)})
        if verbose:
            mark = "ok " if not bad else "BAD"
            print(f"  {mark} {i + 1}. {turns[-1]['text'][:50]:50} {got['route']}/{got['kind']} "
                  f"cards={len(got['cards'])} {'; '.join(bad)}")
    return {"id": script["id"], "about": script.get("about", ""), "passed": all(not x["failed"] for x in turns),
            "turns": turns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", default=str(SCRIPTS))
    ap.add_argument("--url", default=None, help="a running server; default: the app in this process")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    scripts = [json.loads(x) for x in Path(a.scripts).read_text(encoding="utf-8").splitlines() if x.strip()]
    if a.only:
        scripts = [s for s in scripts if s["id"] in a.only]
    api = Remote(a.url) if a.url else InProcess()
    res = []
    for s in scripts:
        if a.verbose:
            print(f"{s['id']}: {s.get('about', '')}")
        res.append(run_script(api, s, a.verbose))
    turns = [t for r in res for t in r["turns"]]
    summary = {"scripts": len(res), "passed": sum(r["passed"] for r in res), "turns": len(turns),
               "routed_ok": sum(t["route_ok"] for t in turns),
               "examples_only": all(s.get("example") for s in scripts)}
    summary["routed_pct"] = round(100 * summary["routed_ok"] / max(1, summary["turns"]), 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "results": res}, indent=1, ensure_ascii=False),
                           encoding="utf-8")
    print(json.dumps(summary))
    for r in res:
        if not r["passed"]:
            first = next(t for t in r["turns"] if t["failed"])
            print(f"FAIL {r['id']} turn {first['i']}: {'; '.join(first['failed'])}")


if __name__ == "__main__":
    main()
