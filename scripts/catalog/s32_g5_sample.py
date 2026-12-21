"""Step 3.2 (preparation): draw the G5 tag-audit sample and write it for the labelling page.

Usage: python -I -X utf8 s32_g5_sample.py <catalog dir> <eval dir> <label tool dir>
Writes <eval dir>/g5_sample.parquet and <label tool dir>/g5_sample.js.

500 products: 50 books, 50 grocery, and 400 spread over the other 16 groups in proportion to their size,
at least 10 each. Drawn from the 10k lite subset so the same products also sit in every lite-scale test.
The same 500 are the vision pilot set of step 3.3, so model accuracy is measured on them.
"""
import sys, os, json

import pandas as pd

cat_dir, eval_dir, tool_dir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(eval_dir, exist_ok=True)
os.makedirs(tool_dir, exist_ok=True)
SEED, FIXED, REST, FLOOR = 7, {"books": 50, "grocery": 50}, 400, 10

lite = pd.read_parquet(os.path.join(cat_dir, "catalog_lite.parquet"))
rules = pd.read_parquet(os.path.join(cat_dir, "attrs_rules.parquet"))
lite = lite.merge(rules[["asin", "brand", "attrs"]], on="asin", how="left")

others = lite[~lite.category_l1.isin(FIXED)].category_l1.value_counts()
quota = {g: FLOOR for g in others.index}
left = REST - FLOOR * len(quota)
share = others / others.sum() * left
for g in others.index:
    quota[g] += int(share[g])
for g in (share - share.astype(int)).sort_values(ascending=False).index[:REST - sum(quota.values())]:
    quota[g] += 1
quota.update(FIXED)
assert sum(quota.values()) == 500, sum(quota.values())

parts = []
for g, n in quota.items():
    rows = lite[lite.category_l1 == g]
    # spread over sub-categories: sort by a seeded shuffle within each sub-category, then take round-robin
    rows = rows.sample(frac=1, random_state=SEED)
    rows = rows.assign(_k=rows.groupby("category_l2").cumcount()).sort_values(["_k"], kind="stable")
    parts.append(rows.head(n).drop(columns="_k"))
g5 = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
g5.insert(0, "g5_id", range(1, len(g5) + 1))
cols = ["g5_id", "asin", "title", "category_l1", "category_l2", "image_role", "image_file", "image_url", "url",
        "brand", "attrs", "author", "description"]
g5[cols].to_parquet(os.path.join(eval_dir, "g5_sample.parquet"), index=False)

items = []
for r in g5[cols].itertuples(index=False):
    d = r._asdict()
    a = json.loads(d["attrs"]) if isinstance(d["attrs"], str) else {}
    items.append({"id": d["g5_id"], "asin": d["asin"], "title": d["title"], "group": d["category_l1"],
                  "sub": d["category_l2"], "role": d["image_role"], "img": "../../data/images/384/" + d["image_file"],
                  "img_url": d["image_url"], "url": d["url"], "rule_brand": d["brand"], "rule_type": a.get("type"),
                  "author": d["author"], "desc": (d["description"] or "")[:600] if isinstance(d["description"], str) else ""})
with open(os.path.join(tool_dir, "g5_sample.js"), "w", encoding="utf-8") as fh:
    fh.write("window.G5 = " + json.dumps(items, ensure_ascii=False) + ";\n")
print(json.dumps(quota, indent=1))
print(len(g5), "products written")
