"""Step 3.8: check that every attribute the category profiles name is actually filled in catalog.parquet.

Usage: python -I -X utf8 s38_profile_check.py <catalog.parquet> <config/category_profiles.yaml> <report.json>

For each group and each field in its profile's `attrs`, counts the products of that group where the field has a
value, looking first for a catalog column of that name (pattern, occasion, style, material and so on, filled by the
vision and text steps) and then for a key in the `attrs` JSON (filled by the rules of step 3.1). A field that no step
fills at all is listed under `never_filled`: the profile promises a filter the catalog cannot serve, so either the
profile drops it or a step learns to fill it.
Most fields apply only to some product types (RAM to phones, not to phone cases), so coverage is also given
`where_applicable`: among products whose rule `type` fills the field for at least 20% of its products (types with 20
or more products). Fields under 50% there are listed as `thin`; that is where the rules miss values titles hold.
"""
import sys, json

import numpy as np
import pandas as pd
import yaml

cat_path, prof_path, out = sys.argv[1:4]
cat = pd.read_parquet(cat_path)
profiles = yaml.safe_load(open(prof_path, encoding="utf-8"))["profiles"]
attrs = cat["attrs"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
ALIAS = {"fabric": "material", "colour": "colors", "color": "colors"}


def has(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return False
    if isinstance(v, (list, np.ndarray)):
        return len(v) > 0
    if isinstance(v, str):
        return v.strip() not in ("", "not applicable", "none", "[]")
    return True


report, never, thin = {}, [], []
for group, prof in profiles.items():
    rows = cat.category_l1 == group
    n = int(rows.sum())
    cover = {}
    for field in prof["attrs"]:
        col = field if field in cat.columns else ALIAS.get(field)
        from_col = cat.loc[rows, col].map(has) if col in cat.columns else pd.Series(False, index=cat.index[rows])
        from_attrs = attrs[rows].map(lambda a: has(a.get(field)))
        filled = from_col | from_attrs
        share = round(float(filled.mean()), 3) if n else 0.0
        types = attrs[rows].map(lambda a: a.get("type"))
        rate = filled.groupby(types).agg(["mean", "size"])
        apply_to = rate[(rate["mean"] >= 0.2) & (rate["size"] >= 20)].index if field != "type" else types.unique()
        where = round(float(filled[types.isin(apply_to)].mean()), 3) if types.isin(apply_to).any() else None
        cover[field] = {"all": share, "where_applicable": where, "types": len(apply_to)}
        if share == 0:
            never.append(f"{group}.{field}")
        elif where is not None and where < 0.5:
            thin.append(f"{group}.{field} {where:.0%}")
    report[group] = {"products": n, "coverage": cover}
result = {"never_filled": never, "thin": thin, "groups": report}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(result, fh, indent=1)
print(f"never filled ({len(never)}): {', '.join(never) or 'none'}")
print(f"thin ({len(thin)}): {', '.join(thin) or 'none'}")
