"""Step 3.8: cut the enriched catalog and its vectors down to the 10k lite subset of step 2.10.

Usage: python -I -X utf8 s38_lite.py <catalog dir>

The lite subset keeps the same products as catalog_lite.parquet (step 2.10); this only carries the Phase 3
enrichment over to them. Writes <catalog dir>/lite/ with the same file names as the full catalog, so the `lite`
profile only has to switch directory: catalog.parquet, books_reviews.parquet, and vec_txt / vec_img (.npy plus
asin list) when the full vectors exist. Rerun after every s38_catalog.py run.
"""
import sys, os, json

import numpy as np
import pandas as pd

cat_dir = sys.argv[1]
p = lambda name: os.path.join(cat_dir, name)
out = os.path.join(cat_dir, "lite")
os.makedirs(out, exist_ok=True)

keep = set(pd.read_parquet(p("catalog_lite.parquet"), columns=["asin"]).asin)
cat = pd.read_parquet(p("catalog.parquet"))
lite = cat[cat.asin.isin(keep)]
if len(lite) != len(keep):
    sys.exit(f"{len(keep) - len(lite)} lite products are missing from catalog.parquet")
lite.to_parquet(os.path.join(out, "catalog.parquet"), index=False)
reviews = pd.read_parquet(p("books_reviews.parquet"))
reviews[reviews.parent_asin.isin(keep)].to_parquet(os.path.join(out, "books_reviews.parquet"), index=False)

report = {"rows": len(lite), "per_group": lite.category_l1.value_counts().to_dict()}
for part in ("txt", "img"):
    vec_path, ids_path = p(f"vec_{part}.npy"), p(f"vec_{part}_asins.json")
    if not os.path.exists(vec_path):
        report[f"vec_{part}"] = "no full vectors yet"
        continue
    v, ids = np.load(vec_path), json.load(open(ids_path))
    rows = [i for i, a in enumerate(ids) if a in keep]
    np.save(os.path.join(out, f"vec_{part}.npy"), v[rows])
    json.dump([ids[i] for i in rows], open(os.path.join(out, f"vec_{part}_asins.json"), "w"))
    report[f"vec_{part}"] = len(rows)
with open(os.path.join(out, "lite_report.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
