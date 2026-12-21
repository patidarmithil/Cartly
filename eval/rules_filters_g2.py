"""Does the rule parser's plan help search on G2? (Phase 5, step 5.1; a first look at ablation row 6.)

    python -X utf8 eval/rules_filters_g2.py [--n 2000] [--workers 6]

Same lists and weights as ablation row 5 (text + image + keyword, equal weights, no ranker, no relaxation) and the
same cached query vectors (data/eval/g2/qvec_*.npy, made by eval/ablation.py), so only the filters differ:

  none            no filters (row 5)
  rules           the rule plan: hard category, brand, author, diet, gender where hard; soft colour, pattern and
                  gender; budget; exclusions
  rules_no_cat    the same, without the category filter (with the ranker off, a category boost would be the same)
  --extra         also: rules_no_cat without brand, without gender, without soft filters; and the budget alone
  --rank          ranker and variety on (row 8): none, rules_no_cat, and rules_boosts (colour, pattern, gender and
                  category as ranking boosts instead of filters; brand, budget, diet and exclusions still filter)

Needs Qdrant running with the full collection (python phase4/run.py up). Writes data/eval/rules_filters_g2.json.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.ablation import agg, load_rows, query_vectors, score_one  # noqa: E402


def variants_of(row, parse_fn, to_plan):
    from backend.app.retrieve.plan import QueryPlan, Weights
    w = Weights(img=1 / 3, txt=1 / 3, sparse=1 / 3)
    base = QueryPlan(search_text=row["query"], weights=w)
    p = parse_fn(row["query"], "full")
    rp = to_plan(p, "full", modes=FILTERS)
    rp.search_text, rp.weights, rp.sort = row["query"], w, "relevance"   # vectors are cached for the raw query
    nocat = rp.model_copy(deep=True)
    nocat.hard_filters.pop("category_l1", None)
    out = {"none": base, "rules": rp, "rules_no_cat": nocat}
    if RANKED:
        boosted = to_plan(p, "full", modes=BOOSTS)
        boosted.search_text, boosted.weights, boosted.sort = row["query"], w, "relevance"
        return {"none": base, "rules_no_cat": nocat, "rules_boosts": boosted}
    if EXTRA:
        for name, drop in (("no_cat_no_brand", ("brand_key", "author_key")), ("no_cat_no_gender", ("gender",))):
            v = nocat.model_copy(deep=True)
            for f in drop:
                v.hard_filters.pop(f, None)
                v.soft_filters.pop(f, None)
            out[name] = v
        v = nocat.model_copy(deep=True)
        v.soft_filters = {}
        out["no_cat_no_soft"] = v
        v = base.model_copy(deep=True)
        v.price = rp.price
        out["budget_only"] = v
    return out


EXTRA = "--extra" in sys.argv
FILTERS = {"category": "filter", "look": "filter", "gender": "filter"}
BOOSTS = {"category": "boost", "look": "boost", "gender": "boost"}
RANKED = "--rank" in sys.argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--extra", action="store_true", help="also drop one filter kind at a time")
    ap.add_argument("--rank", action="store_true", help="ranker and variety on (row 8); compares filters with boosts")
    a = ap.parse_args()
    from concurrent.futures import ThreadPoolExecutor

    from backend.app.retrieve.engine import search, warmup
    from backend.app.understand.planner import to_plan
    from backend.app.understand.rules import parse

    rows = load_rows()
    qt, qi, _ = query_vectors(rows)
    if a.n:
        rows, qt, qi = rows[:a.n], qt[:a.n], qi[:a.n]
    warmup("full")
    stages = {"rank": a.rank, "variety": a.rank, "relax": False}
    plans = [variants_of(r, parse, to_plan) for r in rows]
    names = list(plans[0])
    scores = {n: {} for n in names}

    def one(i):
        out = {}
        for n in names:
            res = search(plans[i][n], profile="full", txt_vec=qt[i], img_vec=qi[i], stages=stages)
            sc = score_one(rows[i], res, [])
            sc["empty"] = float(not res["items"])
            out[n] = sc
        return i, out

    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, out in ex.map(one, range(len(rows))):
            for n in names:
                scores[n][i] = out[n]
    groups = sorted({r["category_l1"] for r in rows})
    res = {"n": len(rows), "seconds": round(time.perf_counter() - t0), "variants": {}}
    for n in names:
        sc = scores[n]
        res["variants"][n] = {**agg(sc), "empty": round(float(np.mean([s["empty"] for s in sc.values()])), 4),
                              "per_group": {g: agg(sc, [i for i in sc if rows[i]["category_l1"] == g]) for g in groups}}
        v = res["variants"][n]
        print(f"{n:16s} R@50 {v['recall50']:.3f}  nDCG@10 {v['ndcg10']:.3f}  MRR {v['mrr50']:.3f}  "
              f"C@10 {v['constraints10']:.3f}  empty {v['empty']:.3f}", flush=True)
    (ROOT / f"data/eval/rules_filters_g2{'_rank' if a.rank else ''}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
