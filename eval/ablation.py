"""G2 ablation (docs/09-evaluation-and-phases.md, rows 1-5 and 8, plus an oracle-profile row 5p) on the FULL collection.

Run from the project root:  python -X utf8 eval/ablation.py [--n 2000] [--latency-n 400] [--workers 6] [--encode-only]
Writes data/eval/ablation_g2.json and eval/ablation_g2.md. Query vectors are cached in data/eval/g2/qvec_*.npy.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
G2 = ROOT / "data" / "eval" / "g2"


def load_rows() -> list[dict]:
    with open(G2 / "g2.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def query_vectors(rows: list[dict], threads: int = 12) -> tuple[np.ndarray, np.ndarray, dict]:
    """(txt, img) query vectors for every row, encoded once with encode_batch and cached on disk."""
    from backend.app.retrieve.encoders import get_image_text_encoder, get_text_encoder
    out, timing = {}, {}
    queries = [r["query"] for r in rows]
    for name, getter in (("txt", get_text_encoder), ("img", get_image_text_encoder)):
        path = G2 / f"qvec_{name}.npy"
        if path.exists():
            v = np.load(path)
            if len(v) == len(rows):
                out[name] = v.astype(np.float32)
                continue
        enc = getter()
        enc.threads = threads
        t0 = time.perf_counter()
        v = enc.encode_batch(queries, batch_size=32)
        dt = time.perf_counter() - t0
        timing[name] = {"queries": len(queries), "seconds": round(dt, 1), "ms_per_query": round(1000 * dt / len(queries), 1),
                        "threads": threads}
        np.save(path, v.astype(np.float32))
        out[name] = v.astype(np.float32)
    if timing:
        (G2 / "qvec_timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
    return out["txt"], out["img"], timing


# ---------------------------------------------------------------- ablation

ROWS = [  # key, label, weights (img, txt, sparse), stages, oracle profile
    ("1", "Keyword search only", (0, 0, 1), {"lists": ("kw",), "rank": False, "variety": False}, False),
    ("2", "Text vectors only", (0, 1, 0), {"lists": ("txt",), "rank": False, "variety": False}, False),
    ("3", "Image vectors only", (1, 0, 0), {"lists": ("img",), "rank": False, "variety": False}, False),
    ("4", "Text + keyword (0.5/0.5)", (0, 0.5, 0.5), {"lists": ("txt", "kw"), "rank": False, "variety": False}, False),
    ("5", "Text + image + keyword, equal weights", (1 / 3, 1 / 3, 1 / 3), {"rank": False, "variety": False}, False),
    ("5p", "Row 5 with the source group's profile weights (ORACLE profile)", None, {"rank": False, "variety": False}, True),
    ("8", "Row 5 + feature ranker and variety", (1 / 3, 1 / 3, 1 / 3), {"rank": True, "variety": True}, False),
]
K_RECALL, K_NDCG = 50, 10


def make_plan(row: dict, weights, oracle: bool):
    from backend.app.retrieve.plan import QueryPlan, Weights
    p = QueryPlan(search_text=row["query"])
    if oracle:
        p.profile = row["category_l1"]
    else:
        p.weights = Weights(img=weights[0], txt=weights[1], sparse=weights[2])
    return p


def satisfies(pl: dict, row: dict) -> bool:
    c = row.get("constraints") or {}
    if pl.get("category_l1") != row["category_l1"]:
        return False
    if c.get("max_inr") is not None and (pl.get("price_inr") is None or pl["price_inr"] > c["max_inr"]):
        return False
    if c.get("color_family") and not set(c["color_family"]) & set(pl.get("color_family") or []):
        return False
    if c.get("gender") and pl.get("gender") != c["gender"]:
        return False
    if c.get("brand_key") and (pl.get("brand_key") or "") != str(c["brand_key"]).lower():
        return False
    return True


def score_one(row, res, variants) -> dict:
    from backend.app.retrieve.ids import point_id
    order = [point_id(a) for a in res["order"]] if res["order"] is not None else res["lists"]["fused"]
    src = point_id(row["asin"])
    pos = order.index(src) + 1 if src in order else None
    top50 = set(order[:K_RECALL])
    top10 = res["items"][:K_NDCG]
    return {
        "recall50": float(pos is not None and pos <= K_RECALL),
        "ndcg10": float(1 / np.log2(pos + 1)) if pos and pos <= K_NDCG else 0.0,
        "mrr50": 1 / pos if pos and pos <= K_RECALL else 0.0,
        "constraints10": (sum(satisfies(r["payload"], row) for r in top10) / len(top10)) if top10 else 0.0,
        "variant_instead": float((pos is None or pos > K_RECALL) and any(point_id(v) in top50 for v in variants)),
        "search_total": res["timings_ms"]["search_total"],
        "fetch": res["timings_ms"]["fetch"],
    }


def run_row(rows, qt, qi, weights, stages, oracle, idx, workers, variants, cfg=None):
    from concurrent.futures import ThreadPoolExecutor
    from backend.app.retrieve.engine import search
    st = {**stages, "relax": False}

    def one(i):
        r = rows[i]
        res = search(make_plan(r, weights, oracle), profile="full", txt_vec=qt[i], img_vec=qi[i], stages=st, cfg=cfg)
        return i, score_one(r, res, variants.get(r["asin"], []))

    if workers <= 1:
        return dict(one(i) for i in idx)
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, idx))


def agg(scores: dict, idx=None) -> dict:
    idx = list(scores) if idx is None else idx
    if not idx:
        return {}
    m = lambda k: round(float(np.mean([scores[i][k] for i in idx])), 4)
    return {"n": len(idx), "recall50": m("recall50"), "ndcg10": m("ndcg10"), "mrr50": m("mrr50"),
            "constraints10": m("constraints10"), "variant_instead": m("variant_instead")}


def lat(scores: dict, key="search_total") -> dict:
    v = np.array([s[key] for s in scores.values()])
    return {"n": len(v), "median_ms": round(float(np.median(v)), 2), "p95_ms": round(float(np.percentile(v, 95)), 2)}


def main():
    import psutil
    import pandas as pd
    from backend.app import config
    from backend.app.retrieve.engine import warmup

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="limit rows (0 = all)")
    ap.add_argument("--latency-n", type=int, default=400)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--encode-only", action="store_true")
    a = ap.parse_args()

    rows = load_rows()
    qt, qi, _ = query_vectors(rows)
    if a.encode_only:
        return
    if a.n:
        rows, qt, qi = rows[:a.n], qt[:a.n], qi[:a.n]
    cat = pd.read_parquet(config.data_dir("full") / "catalog.parquet", columns=["asin", "variant_asins"])
    src = {r["asin"] for r in rows}
    variants = {x.asin: [v for v in (x.variant_asins if x.variant_asins is not None else []) if v != x.asin]
                for x in cat.itertuples() if x.asin in src}
    del cat

    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    warmup("full")
    cache_mb, cache_s = (proc.memory_info().rss - rss0) / 2**20, time.perf_counter() - t0

    idx_all = list(range(len(rows)))
    rng = np.random.default_rng(7)
    idx_lat = sorted(rng.choice(len(rows), size=min(a.latency_n, len(rows)), replace=False).tolist())
    out = {"n_queries": len(rows), "collection": config.collection("full"), "relax": False,
           "n_with_variants": sum(bool(variants.get(r["asin"])) for r in rows), "rows": {}}
    groups = sorted({r["category_l1"] for r in rows})
    styles = sorted({r["style"] for r in rows})

    for key, label, weights, stages, oracle in ROWS:
        t1 = time.perf_counter()
        sc = run_row(rows, qt, qi, weights, stages, oracle, idx_all, a.workers, variants)
        seq = run_row(rows, qt, qi, weights, stages, oracle, idx_lat, 1, variants)
        r = out["rows"][key] = {
            "label": label, "oracle": oracle, **agg(sc),
            "latency_seq": lat(seq), "fetch_seq": lat(seq, "fetch"),
            "per_group": {g: agg(sc, [i for i in idx_all if rows[i]["category_l1"] == g]) for g in groups},
            "per_style": {s: agg(sc, [i for i in idx_all if rows[i]["style"] == s]) for s in styles},
        }
        print(f"row {key}: R@50 {r['recall50']:.3f} nDCG@10 {r['ndcg10']:.3f} MRR {r['mrr50']:.3f} "
              f"C@10 {r['constraints10']:.3f} lat {r['latency_seq']} ({time.perf_counter() - t1:.0f}s)", flush=True)

    # payload cache versus Qdrant fetch, row 8, sequential
    cfg = config.retrieval()
    cmp = {}
    _, _, w8, st8, o8 = ROWS[-1]
    # a first pass over a query set is cold (Qdrant reads the on-disk originals for rescoring): warm both paths
    # once, discard, then measure each
    for name, on in (("warm_qdrant", False), ("warm_cache", True), ("qdrant", False), ("cache", True)):
        c = {**cfg, "fetch": {**(cfg.get("fetch") or {}), "payload_cache": on}}
        seq = run_row(rows, qt, qi, w8, st8, o8, idx_lat, 1, variants, cfg=c)
        if name.startswith("warm"):
            continue
        cmp[name] = {"fetch": lat(seq, "fetch"), "search_total": lat(seq)}
        print(name, cmp[name], flush=True)
    cmp["cache_build_s"] = round(cache_s, 1)
    cmp["cache_rss_mb"] = round(cache_mb)
    out["fetch_compare"] = cmp

    enc = {"batch": json.loads((G2 / "qvec_timing.json").read_text()) if (G2 / "qvec_timing.json").exists() else None}
    try:
        b = json.loads((ROOT / "data" / "eval" / "bench_encoders.json").read_text())["models"]
        enc["single_query_threads8_fp32"] = {m: b[m]["fp32"]["latency"]["threads8"] for m in ("txt", "img")}
        enc["single_query_threads2_fp32"] = {m: b[m]["fp32"]["latency"]["threads2"] for m in ("txt", "img")}
    except (OSError, KeyError):
        pass
    out["encoders"] = enc
    (ROOT / "data" / "eval" / "ablation_g2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_md(out)


def write_md(out: dict) -> None:
    R = out["rows"]
    L = ["# G2 ablation (Phase 4)", "",
         f"{out['n_queries']} G2 queries on `{out['collection']}` (100k). Plans carry only `search_text`: no filters, "
         "no profile (rule-parser filters arrive in Phase 5, rows 6-7). Relaxation off. The source product is the "
         "single relevant item. Recall@50 and MRR@50 are on each row's final ordering (fused list, up to 100 per list, "
         "for rows 1-5/5p; the ranked top 60 for row 8); nDCG@10 and Constraints@10 on the first page. Latency is "
         "`search_total` (everything except query encoding: search, fuse, fetch, rank) on a sequential pass of "
         f"{R['1']['latency_seq']['n']} queries, run after the row's threaded pass over all queries (so Qdrant is warm). Generated by eval/ablation.py; raw numbers in data/eval/ablation_g2.json.", "",
         "| # | Configuration | Recall@50 | nDCG@10 | MRR@50 | Constraints@10 | Median ms | p95 ms |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in R.items():
        L.append(f"| {k} | {r['label']} | {r['recall50']:.3f} | {r['ndcg10']:.3f} | {r['mrr50']:.3f} | "
                 f"{r['constraints10']:.3f} | {r['latency_seq']['median_ms']:.1f} | {r['latency_seq']['p95_ms']:.1f} |")
    L += ["", "Row 5p is an **oracle**: it uses the source product's own group profile, which a real query does not "
          "know. It shows what correct profile weights could add; it is not a system result.", "",
          "Constraints@10: share of the top 10 that are in the source group and meet the query's stated constraints "
          "(price <= max, colour-family overlap, gender, brand). In rows 1-5 and 8 before Phase 5, which have no filters, "
          "it measures how often plain retrieval satisfies them by itself.", "",
          f"Variant found instead (source not in the top 50 but one of its variant ASINs is; "
          f"{out['n_with_variants']} sources have variants): " +
          ", ".join(f"row {k} {r['variant_instead']:.1%}" for k, r in R.items()), ""]
    groups = list(R["8"]["per_group"])
    L += ["## Recall@50 per group (nDCG@10 for row 8)", "",
          "| Group | n | " + " | ".join(f"R@50 {k}" for k in R) + " | nDCG@10 8 |",
          "|---|---|" + "---|" * (len(R) + 1)]
    for g in sorted(groups, key=lambda g: R["8"]["per_group"][g]["recall50"]):
        L.append(f"| {g} | {R['8']['per_group'][g]['n']} | "
                 + " | ".join(f"{R[k]['per_group'][g]['recall50']:.2f}" for k in R)
                 + f" | {R['8']['per_group'][g]['ndcg10']:.2f} |")
    L += ["", "## Recall@50 and nDCG@10 per query style", "",
          "| Style | n | " + " | ".join(f"R@50 {k}" for k in R) + " | " + " | ".join(f"nDCG {k}" for k in R) + " |",
          "|---|---|" + "---|" * (2 * len(R))]
    for s, v in R["8"]["per_style"].items():
        L.append(f"| {s} | {v['n']} | " + " | ".join(f"{R[k]['per_style'][s]['recall50']:.2f}" for k in R) + " | "
                 + " | ".join(f"{R[k]['per_style'][s]['ndcg10']:.2f}" for k in R) + " |")
    fc = out["fetch_compare"]
    L += ["", "## Fetch: in-process payload cache versus Qdrant", "",
          f"Row 8, sequential, {fc['cache']['fetch']['n']} queries, each path measured after a discarded warm-up pass. The cache is built once at start-up "
          f"({fc['cache_build_s']} s, about {fc['cache_rss_mb']} MB resident: payload dicts plus img vectors as float16).", "",
          "| Fetch from | fetch median ms | fetch p95 ms | search_total median | search_total p95 |", "|---|---|---|---|---|"]
    for n in ("cache", "qdrant"):
        L.append(f"| {n} | {fc[n]['fetch']['median_ms']} | {fc[n]['fetch']['p95_ms']} | "
                 f"{fc[n]['search_total']['median_ms']} | {fc[n]['search_total']['p95_ms']} |")
    enc = out.get("encoders") or {}
    L += ["", "## Query encoding (excluded above)", ""]
    if enc.get("batch"):
        for m, v in enc["batch"].items():
            L.append(f"- Batch encode of the G2 queries, `{m}`: {v['ms_per_query']} ms per query "
                     f"({v['threads']} threads, batch 32).")
    for th in ("threads8", "threads2"):
        s = enc.get(f"single_query_{th}_fp32")
        if s:
            L.append(f"- Single query, fp32, {th}: Qwen3 text median {s['txt']['median_ms']} ms (p95 {s['txt']['p95_ms']}), "
                     f"SigLIP2 text median {s['img']['median_ms']} ms (p95 {s['img']['p95_ms']}) "
                     "(data/eval/bench_encoders.json).")
    (ROOT / "eval" / "ablation_g2.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
