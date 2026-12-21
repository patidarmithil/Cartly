"""Tune the ranker weights against G1 and G2 together (Phase 8, step 8.2; docs/09 "Tune fusion and ranker weights").

    python -X utf8 eval/tune_ranker.py [--samples 200] [--g2-n 2000] [--seed 7]

The ranker only reorders the fused candidates, so the searches run once: every G1 turn through the row 8 router and
every G2 query with its row 8 plan (as eval/ablation_g1.py and eval/ablation_g2_laya.py), recording what the
engine handed to `rank` and `diversify`. Each weight setting is then replayed on those records in memory.

G1 is the final judge and is never used for training (docs/09). Tuning six weights on it would still fit them to it,
so G1 is split by turn id: the even half is tuned on together with G2, the odd half is only reported. A setting is
adopted only if it holds up on the held-out half.

Objective: mean of G1-tune nDCG@10 and G2 nDCG@10, among settings whose G1-tune Constraints@10 is no lower than the
current setting's. Output: data/eval/tune/ranker.json and eval/tune_ranker.md.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
os.environ.setdefault("CARTLY_PROFILE", "full")

OUT = ROOT / "data" / "eval" / "tune" / "ranker.json"
MD = ROOT / "eval" / "tune_ranker.md"
KEYS = ("relevance", "attribute_match", "quality", "popularity", "price_fit")
K10, K50 = 10, 50


class Recorder:
    """Wraps engine.rank and engine.diversify; keeps the inputs of the last ranked search."""

    def __init__(self, engine):
        self.engine, self.last = engine, None
        self._rank, self._div = engine.rank, engine.diversify

        def rank(cands, plan, cfg=None, prefs=None):
            self.last = {"cands": cands, "plan": plan, "prefs": prefs}
            return self._rank(cands, plan, cfg, prefs)

        def diversify(ranked, cfg, profile, img_vecs=None, shown=None):
            if self.last is not None and "profile" not in self.last:
                self.last.update(profile=profile, shown=shown)
            return self._div(ranked, cfg, profile, img_vecs=img_vecs, shown=shown)

        engine.rank, engine.diversify = rank, diversify

    def take(self, res) -> dict | None:
        rec, self.last = self.last, None
        if rec is None or res is None or "profile" not in rec:
            return None
        rec["known"] = res.get("known_item")
        rec["img_vecs"] = {c["asin"]: c["img_vec"] for c in rec["cands"]}
        return rec


def replay(rec: dict, cfg: dict) -> list[dict]:
    from backend.app.retrieve.rank import diversify, rank
    ranked = rank(rec["cands"], rec["plan"], cfg, rec["prefs"])
    if rec["known"]:
        i = next((i for i, r in enumerate(ranked) if r["asin"] == rec["known"]), None)
        if i is not None:
            ranked.insert(0, ranked.pop(i))
    return diversify(ranked, cfg, rec["profile"], img_vecs=rec["img_vecs"], shown=rec["shown"])


def record_g1(rec: Recorder) -> list[dict]:
    import ablation_g1 as A
    import g1 as G
    from backend.app.understand.laya_agent import load_agent
    rows = [json.loads(x) for x in open(os.path.join(G.OUT, "g1.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if r.get("rel") is not None]
    h = A.Harness(load_agent())
    out = []
    for row in rows:
        res, _laya, _d = h.turn("8", row)      # screen-building searches come first; the turn's own is the last
        r = rec.take(res)
        if r is not None:
            r.update(row=row, half="tune" if zlib.crc32(row["id"].encode()) % 2 == 0 else "held")
            out.append(r)
    return out


def record_g2(rec: Recorder, n: int) -> list[dict]:
    from backend.app.retrieve.engine import search
    from eval.ablation import load_rows, query_vectors
    from eval.ablation_g2_laya import laya_answers, plans_for
    rows = load_rows()
    qt, qi, _ = query_vectors(rows)
    if n:
        rows, qt, qi = rows[:n], qt[:n], qi[:n]
    answers = laya_answers(rows)
    out = []
    for i, row in enumerate(rows):
        plan = plans_for(row, answers[row["query"]])["8"]
        res = search(plan, profile="full", txt_vec=qt[i], img_vec=qi[i],
                     stages={"rank": True, "variety": True, "relax": False})
        r = rec.take(res)
        if r is not None:
            r["row"] = row
            out.append(r)
    return out


def score_g1(recs: list[dict], cfg: dict) -> dict:
    import ablation_g1 as A
    import g1 as G
    by = {"tune": [], "held": []}
    for r in recs:
        top = [x["payload"] for x in replay(r, cfg)[:K10]]
        grades = [G.grade(p, r["row"]["rel"]) for p in top]
        by[r["half"]].append((A.ndcg(grades, r["row"].get("catalog_matches") or {}),
                              float(np.mean([g > 0 for g in grades])) if grades else 0.0))
    return {h: {"n": len(v), "ndcg10": round(float(np.mean([x[0] for x in v])), 4),
                "constraints10": round(float(np.mean([x[1] for x in v])), 4)} for h, v in by.items()}


def score_g2(recs: list[dict], cfg: dict) -> dict:
    from eval.ablation import satisfies
    nd, mrr, c10 = [], [], []
    for r in recs:
        ranked = replay(r, cfg)
        order = [x["asin"] for x in ranked]
        pos = order.index(r["row"]["asin"]) + 1 if r["row"]["asin"] in order else None
        nd.append(1 / math.log2(pos + 1) if pos and pos <= K10 else 0.0)
        mrr.append(1 / pos if pos and pos <= K50 else 0.0)
        top = ranked[:K10]
        c10.append(sum(satisfies(x["payload"], r["row"]) for x in top) / len(top) if top else 0.0)
    return {"n": len(recs), "ndcg10": round(float(np.mean(nd)), 4), "mrr50": round(float(np.mean(mrr)), 4),
            "constraints10": round(float(np.mean(c10)), 4)}


def with_weights(base: dict, w: dict, max_per_brand: int | None = None, accessory: float | None = None) -> dict:
    cfg = copy.deepcopy(base)
    cfg["ranker"]["weights"].update(w)
    if max_per_brand is not None:
        cfg["variety"]["max_per_brand"] = max_per_brand
    if accessory is not None:
        cfg["ranker"]["penalties"]["accessory_for_device"] = accessory
    return cfg


def samples(base_w: dict, n: int, seed: int) -> list[dict]:
    """The current weights, each weight alone pushed up and down, then random points on the simplex.
    The preference weight stays as it is (no preferences in either set) and the five others share the rest."""
    rng = np.random.default_rng(seed)
    total = sum(base_w[k] for k in KEYS)
    cur = {k: base_w[k] for k in KEYS}
    out = [cur]
    for k in KEYS:
        for f in (0.5, 1.5, 2.0):
            w = {**cur, k: cur[k] * f}
            s = sum(w.values())
            out.append({x: round(v * total / s, 4) for x, v in w.items()})
    while len(out) < n:
        v = rng.dirichlet(np.ones(len(KEYS)))
        out.append({k: round(float(x) * total, 4) for k, x in zip(KEYS, v)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--g2-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    from backend.app import config
    from backend.app.retrieve import engine
    engine.warmup("full", encoders=True)
    rec = Recorder(engine)
    t0 = time.perf_counter()
    g1 = record_g1(rec)
    g2 = record_g2(rec, a.g2_n)
    print(f"recorded G1 {len(g1)} turns, G2 {len(g2)} queries ({time.perf_counter() - t0:.0f} s)", flush=True)

    base = config.retrieval()
    brand0 = base["variety"]["max_per_brand"]
    acc0 = base["ranker"]["penalties"].get("accessory_for_device", 0.0)
    ws = samples(base["ranker"]["weights"], a.samples, a.seed)
    # the weights first, then the brand cap and the accessory penalty one at a time with the current weights
    grid = [(w, brand0, acc0) for w in ws] + [(ws[0], b, acc0) for b in (2, 4)] + \
           [(ws[0], brand0, x) for x in (0.0, 0.1, 0.4) if x != acc0]
    res = []
    for w, brand, acc in grid:
        cfg = with_weights(base, w, brand, acc)
        s1, s2 = score_g1(g1, cfg), score_g2(g2, cfg)
        res.append({"weights": w, "max_per_brand": brand, "accessory_for_device": acc, "g1": s1, "g2": s2,
                    "objective": round((s1["tune"]["ndcg10"] + s2["ndcg10"]) / 2, 4)})
        if len(res) % 20 == 0:
            print(f"{len(res)} settings ({time.perf_counter() - t0:.0f} s)", flush=True)
    cur = res[0]
    ok = [r for r in res if r["g1"]["tune"]["constraints10"] >= cur["g1"]["tune"]["constraints10"]]
    best = max(ok, key=lambda r: r["objective"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"current": cur, "best": best, "all": res}, indent=1), encoding="utf-8")
    write_md(cur, best, res)
    print(json.dumps({"current": {k: cur[k] for k in ("g1", "g2", "objective")},
                      "best": {k: best[k] for k in ("weights", "max_per_brand", "g1", "g2", "objective")}}))


def write_md(cur, best, res):
    def line(name, r):
        g = r["g1"]
        return (f"| {name} | {r['max_per_brand']} | {r['accessory_for_device']} | " + " / ".join(f"{r['weights'][k]:.3f}" for k in KEYS) +
                f" | {g['tune']['ndcg10']:.3f} / {g['tune']['constraints10']:.3f} | "
                f"{g['held']['ndcg10']:.3f} / {g['held']['constraints10']:.3f} | "
                f"{r['g2']['ndcg10']:.3f} / {r['g2']['mrr50']:.3f} / {r['g2']['constraints10']:.3f} |")
    top = sorted(res, key=lambda r: -r["objective"])[:10]
    L = ["# Ranker weight tuning (Phase 8, step 8.2)", "",
         "Generated by eval/tune_ranker.py. Searches recorded once (G1 row 8 router, G2 row 8 plans), each setting "
         "replayed on the recorded candidates. G1 is split by turn id: the tune half is used for choosing, the held "
         "half only for checking. Weights in the order " + ", ".join(KEYS) + " (preference unchanged).", "",
         "| Setting | Max per brand | Accessory penalty | Weights | G1 tune nDCG / C@10 | G1 held nDCG / C@10 | G2 nDCG / MRR / C@10 |",
         "|---|---|---|---|---|---|---|", line("current", cur), line("best (C@10 not lower)", best), "",
         "## Top 10 by objective", "",
         "| Setting | Max per brand | Accessory penalty | Weights | G1 tune nDCG / C@10 | G1 held nDCG / C@10 | G2 nDCG / MRR / C@10 |",
         "|---|---|---|---|---|---|---|"] + [line(f"#{i + 1}", r) for i, r in enumerate(top)]
    MD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
