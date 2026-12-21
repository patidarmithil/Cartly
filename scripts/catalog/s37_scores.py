"""Step 3.7 (scores part, stage S8): ratings and prices -> quality, popularity, value, discount, unit price.

Usage: python -I -X utf8 s37_scores.py <catalog dir>
Reads catalog_base.parquet and attrs_rules.parquet, writes scores.parquet and scores_report.json.

Definitions are in docs/03-offline-feature-pipeline.md, section S8. All scores are 0 to 1 except
`quality` (a rating on the 1 to 5 scale) and `unit_price` (rupees per kg, litre, 100 g or 100 ml).
"""
import sys, os, json

import numpy as np
import pandas as pd

cat_dir = sys.argv[1]
M = 50             # prior weight of the Bayesian rating, in ratings
MIN_PEERS = 20     # a sub-category smaller than this is compared within its group instead
DISCOUNT_CAP = 0.8

cat = pd.read_parquet(os.path.join(cat_dir, "catalog_base.parquet"),
                      columns=["asin", "category_l1", "category_l2", "price_inr", "mrp_inr", "rating", "rating_count"])
rules = pd.read_parquet(os.path.join(cat_dir, "attrs_rules.parquet"), columns=["asin", "attrs"])
df = cat.merge(rules, on="asin", how="left")

rated = df.rating.notna() & (df.rating_count > 0)
# category mean rating, weighted by rating count, from rated products of the group
w = df.rating_count.where(rated, 0)
cmean = (df.rating.fillna(0) * w).groupby(df.category_l1).sum() / w.groupby(df.category_l1).sum()
C = df.category_l1.map(cmean)
v = df.rating_count.where(rated, 0).astype(float)
df["quality"] = ((v * df.rating.fillna(0) + M * C) / (v + M)).round(3)
df["quality_known"] = rated  # unrated products sit at the category mean; ranking can tell them apart

lp = np.log1p(df.rating_count.clip(lower=0))
df["popularity"] = (lp / lp.groupby(df.category_l1).transform("max").replace(0, 1)).round(3)

# value: quality percentile minus price percentile among peers, mapped to 0..1
peer = df.category_l2.where(df.groupby("category_l2").asin.transform("size") >= MIN_PEERS, "group:" + df.category_l1)
priced = df.price_inr.notna()
q_pct = df.quality.where(priced).groupby(peer).rank(pct=True)
p_pct = df.price_inr.where(priced).groupby(peer).rank(pct=True)
df["value"] = ((q_pct - p_pct + 1) / 2).round(3)
df["price_pct_in_peers"] = p_pct.round(3)

disc = (1 - df.price_inr / df.mrp_inr).where(df.mrp_inr.notna() & priced)
df["discount"] = disc.clip(0, DISCOUNT_CAP).round(3)


def unit(s):
    a = json.loads(s) if isinstance(s, str) else {}
    return a.get("unit_price"), a.get("unit_price_per")


u = df["attrs"].map(unit)
df["unit_price"] = u.str[0]
df["unit_price_per"] = u.str[1]

cols = ["asin", "quality", "quality_known", "popularity", "value", "price_pct_in_peers", "discount", "unit_price",
        "unit_price_per"]
df[cols].to_parquet(os.path.join(cat_dir, "scores.parquet"), index=False)

report = {"rows": len(df), "prior_weight": M, "category_mean_rating": cmean.round(3).to_dict(), "per_group": {}}
for g, p in df.groupby("category_l1"):
    report["per_group"][g] = {
        "rated": int(p.quality_known.sum()),
        "quality_median": float(p.quality.median()),
        "with_value": int(p.value.notna().sum()),
        "with_discount": int(p.discount.notna().sum()),
        "discount_median": None if p.discount.isna().all() else float(p.discount.median()),
        "with_unit_price": int(p.unit_price.notna().sum()),
    }
with open(os.path.join(cat_dir, "scores_report.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report["per_group"], indent=1))
