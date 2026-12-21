"""Step 2.10: build the 10k lite subset used for all development.

Every group keeps its share of the catalog, with a floor so that small groups are still present.
Within a group the rows are chosen by the same rule as the full catalog (selection.py), so the
lite subset has the same mix of popular and long-tail products. Books keep their subject spread.

Usage: python s210_lite.py <catalog dir> [size]
"""
import sys, os, json
import pandas as pd
from category_map import TARGETS, book_quotas
from selection import pick

FLOOR = 50
catalog_dir = sys.argv[1]
size = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
cat = pd.read_parquet(os.path.join(catalog_dir, "catalog_base.parquet"))
counts = cat.category_l1.value_counts()

quota = {g: min(int(counts.get(g, 0)), max(FLOOR, round(size * counts.get(g, 0) / len(cat)))) for g in TARGETS}
largest = max(quota, key=quota.get)
quota[largest] += size - sum(quota.values())  # the floor and rounding are paid for by the largest group

parts = []
for group, q in quota.items():
    rows = cat[cat.category_l1 == group].drop(columns="picked_as").rename(columns={"category_l1": "group"})
    if group == "books":
        rows = rows.sort_values("rating_count", ascending=False)
        part = pd.concat([rows[rows.category_l2 == s].head(n) for s, n in book_quotas(q).items()])
        part = pd.concat([part, rows[~rows.asin.isin(part.asin)].head(q - len(part))]).assign(picked_as="popular")
    else:
        part, _ = pick(rows, q)
    parts.append(part.rename(columns={"group": "category_l1"}))
lite = pd.concat(parts, ignore_index=True)[cat.columns]
assert len(lite) == size and lite.asin.is_unique and set(lite.category_l1) == set(cat.category_l1)
lite.to_parquet(os.path.join(catalog_dir, "catalog_lite.parquet"), index=False)
reviews = pd.read_parquet(os.path.join(catalog_dir, "books_reviews.parquet"))
reviews[reviews.parent_asin.isin(set(lite.asin))].to_parquet(os.path.join(catalog_dir, "books_reviews_lite.parquet"), index=False)
report = {"rows": len(lite), "with_image": int(lite.has_image.sum()), "per_group": lite.category_l1.value_counts().to_dict()}
with open(os.path.join(catalog_dir, "catalog_lite_report.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(report)
