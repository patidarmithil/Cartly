"""Step 2.9: check the category profiles against the catalog and write the measured facts beside them.

The profiles themselves (config/category_profiles.yaml) are written by hand. This script checks that
they cover the 18 groups with the right image role and sane weights, and writes category_stats.json:
per group, the sub-categories present, price bands and the most common brand words. The rule parser
and the clarifying chips read those instead of guessing.

Usage: python s29_profiles.py <catalog_base.parquet> <config dir>
"""
import sys, os, json
import pandas as pd
import yaml
from category_map import GROUPS, TARGETS

FIELDS = {"name", "image_role", "weights", "attrs", "slots", "hard_by_default", "rank", "chips", "note_style"}
STOP_BRANDS = {"", "the", "men", "women", "mens", "womens", "men's", "women's", "new", "pack", "set", "generic", "for"}

catalog_path, config_dir = sys.argv[1], sys.argv[2]
with open(os.path.join(config_dir, "category_profiles.yaml"), encoding="utf-8") as fh:
    config = yaml.safe_load(fh)
profiles = config["profiles"]

problems = []
if set(profiles) != set(GROUPS):
    problems.append(f"groups differ: {set(profiles) ^ set(GROUPS)}")
for group, p in profiles.items():
    if FIELDS - set(p):
        problems.append(f"{group}: missing {sorted(FIELDS - set(p))}")
        continue
    if p["image_role"] != GROUPS.get(group):
        problems.append(f"{group}: image_role {p['image_role']} but the catalog uses {GROUPS.get(group)}")
    w = p["weights"]
    if set(w) != {"img", "txt", "sparse"} or abs(sum(w.values()) - 1) > 1e-9:
        problems.append(f"{group}: weights must be img, txt, sparse and sum to 1")
    elif (p["image_role"] == "minimal") != (w["img"] == 0):
        problems.append(f"{group}: image weight must be zero exactly when the role is minimal")
    if not 4 <= len(p["attrs"]) <= 8:
        problems.append(f"{group}: {len(p['attrs'])} attrs, expected 4 to 8")
    if not p["chips"] or len(p["note_style"]) < 30:
        problems.append(f"{group}: chips or note_style missing")
if problems:
    sys.exit("category_profiles.yaml has problems:\n  " + "\n  ".join(problems))

cat = pd.read_parquet(catalog_path)
stats = {}
for group in GROUPS:
    rows = cat[cat.category_l1 == group]
    price = rows.price_inr.dropna()
    brands = rows.brand_guess.fillna("").str.strip()
    brands = brands[~brands.isin(STOP_BRANDS) & (brands.str.len() > 1)].value_counts()
    stats[group] = {
        "products": len(rows), "target": TARGETS[group],
        "with_image": int(rows.has_image.sum()),
        "sub_categories": rows.category_l2.value_counts().to_dict(),
        "price_inr": None if price.empty else {k: float(price.quantile(q)) for k, q in
                                               (("p10", .1), ("p25", .25), ("p50", .5), ("p75", .75), ("p90", .9))},
        "common_brand_words": brands.head(40).index.tolist(),
    }
with open(os.path.join(config_dir, "category_stats.json"), "w", encoding="utf-8") as fh:
    json.dump({"source": os.path.basename(catalog_path), "groups": stats}, fh, indent=1, ensure_ascii=False)
print("profiles ok:", len(profiles), "groups")
for g, s in stats.items():
    print(f"  {g}: {s['products']} products, {len(s['sub_categories'])} sub-categories, median price "
          f"{'none' if not s['price_inr'] else round(s['price_inr']['p50'])}, brands {s['common_brand_words'][:5]}")
