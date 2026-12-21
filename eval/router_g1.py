"""The router end to end on G1 (Phase 5, steps 5.6 end-to-end check, 5.7 timings, 5.8).

    python -X utf8 eval/router_g1.py --laya heads|en-base|live|none [--lang en|hi|all] [--limit N] [--name X]

Every G1 turn goes through `router.Router.route` against Qdrant (data profile full). Laya's answers come from:
  live     the shipped agent (laya_agent.py), timed per stage
  heads, en-base
           replayed from the saved G1 logits (data/eval/laya/<heads_onnx|en-base>_g1_preds.jsonl) with that
           candidate's temperatures: the plan each model would give, without running full en-base Laya (4.6 s a turn).
           Only labelled questions were saved, so an unlabelled one (specificity on some turns) is not answered
  none     rules only (degradation level 2)
Turns with a screen (`ctx`) start from a session seeded by routing `last_query` rules-only.

nDCG@10 is graded (G1 `rel`: gain 3 for grade 2, 1 for grade 1) over the turns that run a search and carry `rel`,
with the ideal from the catalog match counts in g1.jsonl. A turn the router does not search scores 0.

Output: data/eval/router/<name>.json (per turn and summary).
"""
import argparse, json, math, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
os.environ.setdefault("CARTLY_PROFILE", "full")

import numpy as np

import g1 as G
from backend.app.memory.session import Session
from backend.app.understand import router as R
from backend.app.understand.laya_agent import LayaUnavailable, to_answer

OUT = os.path.join(ROOT, "data", "eval", "router")
REPLAY = {"heads": ("heads_onnx", "heads"), "en-base": ("en-base", "en-base")}


class Replay:
    def __init__(self, preds, cal, rows):
        self.z = {}
        for line in open(os.path.join(ROOT, "data", "eval", "laya", f"{preds}_g1_preds.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            self.z.setdefault(r["id"], {})[r["qid"]] = (r["t"], r["opts"], r["z"])
        self.temps = json.load(open(os.path.join(ROOT, "config", "laya_calibration", f"{cal}.json"),
                                    encoding="utf-8"))["temperatures"]
        self.ids = {r["message"].strip(): r["id"] for r in rows}

    def predict(self, state, qs):
        rid = self.ids.get(state["message"])
        if rid is None:
            raise LayaUnavailable("not a G1 turn")
        out = {}
        for q in qs:
            if q in self.z[rid]:
                t, opts, z = self.z[rid][q]
                out[q] = to_answer(t, opts, z, self.temps.get(q, self.temps.get(t, 1.0)))
        return out


def ndcg10(items, row):
    rel, cm = row["rel"], row.get("catalog_matches") or {}
    gains = [(3 if g == 2 else g) for g in (G.grade(it["payload"], rel) for it in items[:10])]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    full, hard = cm.get("full", 0), cm.get("hard", 0)
    ideal = [3] * min(10, full) + [1] * min(10 - min(10, full), max(0, hard - full))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laya", default="live", choices=["live", "heads", "en-base", "none"])
    ap.add_argument("--lang", default="all", choices=["en", "hi", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(G.OUT, "g1.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if a.lang == "all" or r["lang"] == a.lang][: a.limit or None]

    from backend.app.retrieve.engine import warmup
    warmup("full", encoders=True)
    if a.laya == "live":
        from backend.app.understand.laya_agent import load_agent
        laya = load_agent()
    elif a.laya == "none":
        laya = False
    else:
        laya = Replay(*REPLAY[a.laya], [json.loads(l) for l in open(os.path.join(G.OUT, "g1.jsonl"), encoding="utf-8")])
    router = R.Router(laya=laya, profile="full")
    seeder = R.Router(laya=False, profile="full")

    out = []
    for r in rows:
        s = Session()
        ctx = r.get("context") or {}
        if ctx.get("last_query"):
            seeder.route(ctx["last_query"], s)
            s.last_intent = ctx.get("last_intent", s.last_intent)
        if ctx.get("focus_product"):
            s.focus_title = ctx["focus_product"]
        t0 = time.perf_counter()
        d = router.route(r["message"], s)
        ms = (time.perf_counter() - t0) * 1000
        rec = {"id": r["id"], "lang": r["lang"], "message": r["message"], "expected_intent": r["expected"]["intent"],
               "kind": d.kind, "route": d.route, "reason": d.reason, "degraded": d.degraded,
               "timings_ms": {**d.timings_ms, "wall": round(ms, 2)},
               "engine_ms": {k: v for k, v in ((d.result or {}).get("timings_ms") or {}).items()}}
        if r.get("rel") is not None:
            items = (d.result or {}).get("items", []) if d.kind in ("search", "clarify") else []
            rec["ndcg10"] = round(ndcg10(items, r), 4)
            rec["absent"] = bool(r.get("absent"))
            rec["top"] = [(it["payload"].get("title") or "")[:70] for it in items[:3]]
        out.append(rec)

    scored = [x for x in out if "ndcg10" in x]
    present = [x for x in scored if not x["absent"]]
    t = {k: [x["timings_ms"].get(k, 0.0) for x in out if k in x["timings_ms"]] for k in ("rules", "laya", "search", "total")}
    for k in ("encode_txt", "encode_img", "search_total"):
        t["engine_" + k] = [x["engine_ms"][k] for x in out if k in x["engine_ms"]]
    summary = {"laya": a.laya, "lang": a.lang, "turns": len(out), "searches_with_rel": len(scored),
               "ndcg10": round(float(np.mean([x["ndcg10"] for x in scored])), 4) if scored else None,
               "ndcg10_present": round(float(np.mean([x["ndcg10"] for x in present])), 4) if present else None,
               "degraded": sum(x["degraded"] > 0 for x in out),
               "timings_ms": {k: {"n": len(v), "median": round(float(np.median(v)), 1),
                                  "p95": round(float(np.percentile(v, 95)), 1)} for k, v in t.items() if v}}
    name = a.name or f"{a.laya}_{a.lang}"
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "turns": out}, fh, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
