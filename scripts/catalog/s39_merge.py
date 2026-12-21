"""Merge the grocery pack-read outputs into data/catalog/pack_read.parquet.

Usage: python -I -X utf8 s39_merge.py <pack dir> <out parquet>

Reads pack_*.jsonl from the full runs under <pack dir> (folders r1, r2, ...; pilot folders p* are left out, since
their settings differ). Later runs win for the same ASIN when they parsed. Columns: asin,
pack_text (the printed words, cut to 600 characters), veg_symbol (green, brown or none) and printed_claims (the
model's list, kept for reference; s38_catalog.py reads claims from pack_text with the title rules instead).
"""
import sys, json, glob, os

import pandas as pd

src, out = sys.argv[1:3]
rows, n_lines = {}, 0
for path in sorted(glob.glob(os.path.join(src, "r*", "pack_*.jsonl"))):
    with open(path, encoding="utf-8") as fh:
        for rec in map(json.loads, fh):
            n_lines += 1
            if rec["json"] is not None or rec["asin"] not in rows:
                rows[rec["asin"]] = rec["json"]


def symbol(v):
    v = str(v or "").lower()
    return "green" if "green" in v else "brown" if ("brown" in v or "red" in v) else "none"


def text(v):
    if isinstance(v, list):
        v = " ".join(map(str, v))
    return str(v or "")[:600]


recs = [{"asin": a, "pack_ok": j is not None, "pack_text": text((j or {}).get("pack_text")),
         "veg_symbol": symbol((j or {}).get("veg_symbol")),
         "printed_claims": [str(c).lower() for c in ((j or {}).get("printed_claims") or []) if isinstance(c, str)]}
        for a, j in rows.items()]
df = pd.DataFrame(recs)
df.to_parquet(out, index=False)
print(f"{n_lines} lines, {len(df)} products, parsed {df.pack_ok.mean():.2%}; "
      f"veg symbol {df.veg_symbol.value_counts().to_dict()}; with pack text {(df.pack_text != '').sum()}")
