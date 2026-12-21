"""Step 3.7: assemble the Kaggle vector shards, check them, and find misfiled products from their neighbours.

Usage: python -I -X utf8 s37_vectors.py <embed output dir> <catalog_base.parquet> <out dir>

Writes to <out dir>:
- vec_txt.npy / vec_img.npy (float16, L2-normalised) with vec_txt_asins.json / vec_img_asins.json in row order
- group_fixes_knn.parquet: products whose 10 nearest text neighbours mostly (8 or more) sit in one other group,
  with that group; a second, independent signal beside the title rules of s31b_group_check.py
- vectors_report.json: counts, dimensions, norms, missing images, and how often a product's nearest neighbours
  share its group and sub-category (a sanity check: a working text vector puts like with like)
Runs on the laptop CPU in a few minutes: nearest neighbours are an exact dot product in chunks.
"""
import sys, os, json, glob
from collections import Counter

import numpy as np
import pandas as pd

emb_dir, cat_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
cat = pd.read_parquet(cat_path, columns=["asin", "title", "category_l1", "category_l2"]).set_index("asin")
report = {}
for part in ("txt", "img"):
    shards = sorted(glob.glob(os.path.join(emb_dir, "**", f"{part}_w*.npy"), recursive=True))
    if not shards:
        report[part] = "no shards"
        continue
    vecs, asins = [], []
    for s in shards:
        vecs.append(np.load(s))
        asins += json.load(open(s[:-4] + "_asins.json"))
    v = np.concatenate(vecs)
    keep = pd.Index(asins).duplicated(keep="last")  # a rerun's vector replaces the earlier one
    v, asins = v[~keep], [a for a, k in zip(asins, keep) if not k]
    np.save(os.path.join(out, f"vec_{part}.npy"), v.astype(np.float16))
    json.dump(asins, open(os.path.join(out, f"vec_{part}_asins.json"), "w"))
    norms = np.linalg.norm(v.astype(np.float32), axis=1)
    missing = sum(len(json.load(open(m))) for m in glob.glob(os.path.join(emb_dir, "**", f"{part}_w*_missing.json"),
                                                               recursive=True))
    report[part] = {"vectors": len(asins), "dim": int(v.shape[1]), "norm_min": round(float(norms.min()), 3),
                    "norm_max": round(float(norms.max()), 3), "nan_rows": int(np.isnan(v).any(axis=1).sum()),
                    "missing_images": missing}

    # nearest neighbours by exact dot product, in chunks
    g = cat.loc[asins, "category_l1"].to_numpy()
    sub = cat.loc[asins, "category_l2"].to_numpy()
    x = v.astype(np.float32)
    same_g = same_s = 0
    flags = []
    for i in range(0, len(x), 500):
        sims = x[i:i + 500] @ x.T
        for j in range(sims.shape[0]):
            sims[j, i + j] = -1  # not its own neighbour
        top = np.argpartition(-sims, 10, axis=1)[:, :10]
        for j, nb in enumerate(top):
            k = i + j
            same_g += (g[nb] == g[k]).sum()
            same_s += (sub[nb] == sub[k]).sum()
            if part == "txt":
                other, n = Counter(g[nb][g[nb] != g[k]]).most_common(1)[0] if (g[nb] != g[k]).any() else (None, 0)
                if n >= 8:
                    flags.append({"asin": asins[k], "group": g[k], "suggested_group": other, "neighbours_agreeing": int(n),
                                  "title": cat.at[asins[k], "title"]})
    report[part]["neighbours_same_group"] = round(same_g / (10 * len(x)), 3)
    report[part]["neighbours_same_sub"] = round(same_s / (10 * len(x)), 3)
    if part == "txt":
        f = pd.DataFrame(flags)
        f.to_parquet(os.path.join(out, "group_fixes_knn.parquet"), index=False)
        report["knn_group_flags"] = {"flagged": len(f), "top_moves": [[f"{a} -> {b}", n] for (a, b), n in
                                                                      Counter(zip(f.group, f.suggested_group)).most_common(15)]
                                     if len(f) else []}
with open(os.path.join(out, "vectors_report.json"), "w") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
