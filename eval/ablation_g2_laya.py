"""G2 ablation rows 6, 7 and the new 8 (Phase 5, step 5.8), added to data/eval/ablation_g2.json and eval/ablation_g2.md.

    python -X utf8 eval/ablation_g2_laya.py [--n 2000] [--latency-n 400] [--workers 4]

Same setting as eval/ablation.py (relaxation off, cached query vectors for the raw query, the source product is the
single relevant item):

  6   row 5 + the rule plan (planner.to_plan with config/retrieval.yaml `understand`, the books budget rule), equal
      weights, no ranker
  7   row 6 + apply_laya with the shipped heads (weights from the profile and visual_intent, brand role, budget,
      category), no ranker
  8   row 7 + ranker and variety (the full system). Phase 4's row 8 stays in the table as "8 before Phase 5"

G2 queries have no screen, so Laya runs once per query (answers cached in data/eval/g2/laya_heads.jsonl). The search
text stays the raw query so the cached vectors apply; Laya's text changes (a "logo print" suffix, a dropped
compared brand) are therefore not part of the G2 rows.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.ablation import G2, agg, lat, load_rows, query_vectors, score_one, write_md  # noqa: E402

LABELS = {"6": "+ filters from the rule parser", "7": "+ Laya plan (dynamic weights, brand role)",
          "8": "+ feature ranker and variety (Phase 5 plan)"}


def laya_answers(rows):
    from backend.app.understand import questions, state
    from backend.app.understand.laya_agent import load_agent
    from backend.app.understand.rules import parse
    path = G2 / "laya_heads.jsonl"
    cache = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            x = json.loads(line)
            cache[x["query"]] = x["answers"]
    todo = [r for r in rows if r["query"] not in cache]
    if todo:
        agent = load_agent()
        t0 = time.perf_counter()
        with open(path, "a", encoding="utf-8") as fh:
            for r in todo:
                p = parse(r["query"], "full")
                ans = agent.predict(state.build(r["query"], p, {}), questions.pack(category_found=bool(p.type)))
                cache[r["query"]] = ans
                fh.write(json.dumps({"query": r["query"], "answers": ans}) + "\n")
        print(f"Laya on {len(todo)} G2 queries: {1000 * (time.perf_counter() - t0) / len(todo):.0f} ms each", flush=True)
    return cache


def plans_for(row, ans, modes=None):
    from backend.app.retrieve.plan import Weights
    from backend.app.understand.planner import to_plan
    from backend.app.understand.router import apply_laya, books_budget
    from backend.app.understand.rules import parse
    p = parse(row["query"], "full")
    p6, _ = books_budget(to_plan(p, "full", modes))
    p6.search_text, p6.weights = row["query"], Weights(img=1 / 3, txt=1 / 3, sparse=1 / 3)
    p7, _ = apply_laya(to_plan(p, "full", modes), p, ans, modes=modes)
    p7, _ = books_budget(p7)
    p7.search_text = row["query"]
    return {"6": p6, "7": p7, "8": p7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--latency-n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--modes", help='only row 8 with `understand` overrides, stored as 8_<name>: '
                                    'e.g. look=filter or category=filter,look=filter,gender=filter')
    a = ap.parse_args()
    modes = dict(kv.split("=") for kv in a.modes.split(",")) if a.modes else None
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor
    from backend.app import config
    from backend.app.retrieve.engine import search, warmup

    rows = load_rows()
    qt, qi, _ = query_vectors(rows)
    if a.n:
        rows, qt, qi = rows[:a.n], qt[:a.n], qi[:a.n]
    answers = laya_answers(rows)
    cat = pd.read_parquet(config.data_dir("full") / "catalog.parquet", columns=["asin", "variant_asins"])
    src = {r["asin"] for r in rows}
    variants = {x.asin: [v for v in (x.variant_asins if x.variant_asins is not None else []) if v != x.asin]
                for x in cat.itertuples() if x.asin in src}
    del cat
    warmup("full")
    plans = [plans_for(r, answers[r["query"]], modes) for r in rows]
    stages = {"6": {"rank": False, "variety": False, "relax": False},
              "7": {"rank": False, "variety": False, "relax": False},
              "8": {"rank": True, "variety": True, "relax": False}}

    def run(key, idx, workers):
        def one(i):
            res = search(plans[i][key], profile="full", txt_vec=qt[i], img_vec=qi[i], stages=stages[key])
            sc = score_one(rows[i], res, variants.get(rows[i]["asin"], []))
            sc["empty"] = float(not res["items"])
            return i, sc
        if workers <= 1:
            return dict(one(i) for i in idx)
        with ThreadPoolExecutor(workers) as ex:
            return dict(ex.map(one, idx))

    path = ROOT / "data" / "eval" / "ablation_g2.json"
    out = json.loads(path.read_text(encoding="utf-8"))
    old = out["rows"]
    if "8" in old and "8_pre5" not in old:
        old["8"]["label"] = "Row 5 + feature ranker and variety (row 8 before Phase 5: no rule or Laya plan)"
        old = {("8_pre5" if k == "8" else k): v for k, v in old.items()}
    idx_all = list(range(len(rows)))
    rng = np.random.default_rng(7)
    idx_lat = sorted(rng.choice(len(rows), size=min(a.latency_n, len(rows)), replace=False).tolist())
    groups = sorted({r["category_l1"] for r in rows})
    styles = sorted({r["style"] for r in rows})
    keys = ("8",) if modes else ("6", "7", "8")
    for key in keys:
        t0 = time.perf_counter()
        sc = run(key, idx_all, a.workers)
        seq = run(key, idx_lat, 1)
        name = key if not modes else "8_" + "_".join(f"{k}-{v}" for k, v in modes.items())
        old[name] = {"label": LABELS[key] if not modes else f"Row 8 with {a.modes}", "oracle": False, **agg(sc),
                    "empty": round(float(np.mean([s["empty"] for s in sc.values()])), 4),
                    "latency_seq": lat(seq), "fetch_seq": lat(seq, "fetch"),
                    "per_group": {g: agg(sc, [i for i in idx_all if rows[i]["category_l1"] == g]) for g in groups},
                    "per_style": {s: agg(sc, [i for i in idx_all if rows[i]["style"] == s]) for s in styles}}
        r = old[name]
        print(f"row {key}: R@50 {r['recall50']:.3f} nDCG@10 {r['ndcg10']:.3f} MRR {r['mrr50']:.3f} "
              f"C@10 {r['constraints10']:.3f} empty {r['empty']:.3f} lat {r['latency_seq']} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
    order = ["1", "2", "3", "4", "5", "5p", "6", "7", "8", "8_pre5"]
    out["rows"] = {k: old[k] for k in order if k in old}
    out["variants"] = {**(out.get("variants") or {}), **{k: v for k, v in old.items() if k not in order}}
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_md(out)
    md = ROOT / "eval" / "ablation_g2.md"
    t = md.read_text(encoding="utf-8")
    t = t.replace("# G2 ablation (Phase 4)", "# G2 ablation (Phases 4 and 5)").replace(
        "Plans carry only `search_text`: no filters, no profile (rule-parser filters arrive in Phase 5, rows 6-7).",
        "Rows 1-5 and 8 before Phase 5 carry only `search_text`: no filters, no profile. Rows 6-8 (Phase 5, "
        "eval/ablation_g2_laya.py) add the rule plan, then the Laya plan, then the ranker; their search text stays "
        "the raw query so the cached vectors apply.")
    md.write_text(t, encoding="utf-8")


if __name__ == "__main__":
    main()
