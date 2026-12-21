"""Retrieval impact of the ONNX encoder variants, measured without Qdrant.

    python -X utf8 eval/onnx_quality.py

Takes the query vectors written by scripts/onnx/bench_onnx.py (first n G2 queries, torch reference plus each
variant) and runs exact single-list search over the catalog vectors with numpy. Reports Recall@50, nDCG@10 and
MRR@50 for the G2 target, and top-50 overlap with the torch reference. Results go to data/eval/onnx_quality.json.
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "build" / "onnx"
CAT = ROOT / "data" / "catalog"
K = 50

LISTS = {
    "qwen3_emb": ("vec_txt.npy", "vec_txt_asins.json"),
    "siglip2_text": ("vec_img.npy", "vec_img_asins.json"),
}


def norm(v):
    v = v.astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def topk(q, m):
    s = q @ m.T
    idx = np.argpartition(-s, K, axis=1)[:, :K]
    order = np.take_along_axis(s, idx, 1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(idx, order, 1)


def scores(top, targets):
    rec, ndcg, mrr = [], [], []
    for row, t in zip(top, targets):
        hit = np.where(row == t)[0] if t >= 0 else []
        r = int(hit[0]) if len(hit) else None
        rec.append(r is not None)
        ndcg.append(1 / np.log2(r + 2) if r is not None and r < 10 else 0.0)
        mrr.append(1 / (r + 1) if r is not None else 0.0)
    return {"recall50": round(float(np.mean(rec)), 3), "ndcg10": round(float(np.mean(ndcg)), 3),
            "mrr50": round(float(np.mean(mrr)), 3)}


def main():
    g2 = [json.loads(x) for x in open(ROOT / "data" / "eval" / "g2" / "g2.jsonl", encoding="utf-8")]
    out = []
    for model, (vec_file, asin_file) in LISTS.items():
        refs = sorted(REF.glob(f"ref_{model}_*.npy"))
        if not refs:
            continue
        ref = np.load(refs[0])
        n = len(ref)
        m = norm(np.load(CAT / vec_file, mmap_mode="r")[:])
        pos = {a: i for i, a in enumerate(json.load(open(CAT / asin_file)))}
        targets = [pos.get(r["asin"], -1) for r in g2[:n]]
        base = topk(norm(ref), m)
        row = {"model": model, "variant": "torch", "n": n, **scores(base, targets), "overlap50": 1.0}
        out.append(row)
        print(json.dumps(row))
        for variant in ("fp32", "w8", "w4", "dyn8"):
            p = REF / f"out_{model}_{variant}.npy"
            if not p.exists():
                continue
            top = topk(norm(np.load(p)), m)
            ov = np.mean([len(set(a) & set(b)) / K for a, b in zip(top, base)])
            row = {"model": model, "variant": variant, "n": n, **scores(top, targets), "overlap50": round(float(ov), 3)}
            out.append(row)
            print(json.dumps(row))
    (ROOT / "data" / "eval" / "onnx_quality.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
