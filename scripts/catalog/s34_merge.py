"""Step 3.4: merge the Kaggle vision-tagging output into one clean table.

Usage: python -I -X utf8 s34_merge.py <tags dir> <out attrs_vision.parquet>
Reads every tags_*.jsonl under <tags dir> (one folder per Kaggle run). A later parsed answer for the same ASIN
replaces an earlier one. Values are cleaned to the fixed lists: colours outside the 25 are mapped where the
meaning is clear (rose gold -> gold) and dropped otherwise, patterns outside the list become null, lists are lower
case and de-duplicated. Writes the table plus a small report next to it.
"""
import sys, os, json, glob
from collections import Counter

import pandas as pd

tags_dir, out = sys.argv[1], sys.argv[2]
COLOURS = {"black", "white", "cream", "grey", "silver", "red", "maroon", "pink", "peach", "orange", "yellow", "gold",
           "beige", "brown", "tan", "green", "olive", "teal", "sky blue", "blue", "navy", "purple", "lavender",
           "multicolour", "transparent"}
ALIAS = {"gray": "grey", "rose gold": "gold", "golden": "gold", "multicolor": "multicolour", "multi": "multicolour",
         "off white": "cream", "off-white": "cream", "ivory": "cream", "khaki": "tan", "light blue": "sky blue",
         "dark blue": "navy", "wine": "maroon", "burgundy": "maroon", "violet": "purple", "magenta": "pink",
         "copper": "brown", "bronze": "brown", "clear": "transparent", "turquoise": "teal", "mustard": "yellow",
         "camel": "tan", "coffee": "brown", "wooden": "brown", "rosegold": "gold", "gunmetal": "grey", "cyan": "sky blue",
         "lime": "green", "indigo": "navy", "navy blue": "navy", "royal blue": "blue", "rose": "pink"}
# shades named with a modifier ("dark grey", "mint green") fall back to their base colour
SHADE = ("dark ", "light ", "mint ", "lime ", "forest ", "sage ", "neon ", "pastel ", "bottle ", "olive ", "baby ")
PATTERNS = {"solid", "striped", "checked", "floral", "printed", "graphic", "textured", "other", "not applicable"}
STYLES = {"sporty", "casual", "formal", "ethnic", "party", "minimal", "vintage", "streetwear", "classic", "cute"}
OCCASIONS = {"daily", "office", "party", "wedding", "festive", "sports", "travel", "lounge"}


def as_list(v):
    if isinstance(v, str):
        v = [v] if v.strip() else []
    if not isinstance(v, list):
        return []
    seen = []
    for x in v:
        x = str(x).strip().lower()
        if x and x not in seen:
            seen.append(x)
    return seen


def text(v):
    return v.strip() if isinstance(v, str) else ""


best, dropped = {}, Counter()
for path in sorted(glob.glob(os.path.join(tags_dir, "**", "tags_*.jsonl"), recursive=True)):
    with open(path, encoding="utf-8") as fh:
        for rec in map(json.loads, fh):
            if rec["json"] is not None or rec["asin"] not in best:
                best[rec["asin"]] = rec

rows = []
for asin, rec in best.items():
    j = rec["json"] if isinstance(rec["json"], dict) else None
    row = {"asin": asin, "vision_role": rec["role"], "vision_ok": j is not None,
           "vision_no_image": rec.get("raw") == "NO_IMAGE"}
    j = j or {}
    colours = []
    for c in as_list(j.get("colors")):
        c = ALIAS.get(c, c)
        if c not in COLOURS and c.startswith(SHADE) and c.split(" ", 1)[1] in COLOURS:
            c = c.split(" ", 1)[1]
        if c in COLOURS and c not in colours:
            colours.append(c)
        elif c not in COLOURS:
            dropped[c] += 1
    pattern = text(j.get("pattern")).lower()
    row.update({
        "v_colors": colours[:3],
        "v_pattern": pattern if pattern in PATTERNS else None,
        "v_style": [s for s in as_list(j.get("style")) if s in STYLES],
        "v_occasion": [s for s in as_list(j.get("occasion")) if s in OCCASIONS],
        "v_logo_brands": as_list(j.get("logo_brands")),
        "v_image_text": text(j.get("image_text"))[:200],
        "v_graphic": text(j.get("graphic"))[:200],
        "v_form": text(j.get("form"))[:100],
        "v_caption": text(j.get("caption"))[:300],
    })
    rows.append(row)

df = pd.DataFrame(rows)
df.to_parquet(out, index=False)
ok = df[df.vision_ok]
report = {"products": len(df), "parsed": int(df.vision_ok.sum()), "no_image": int(df.vision_no_image.sum()),
          "with_colour": int(ok.v_colors.map(len).gt(0).sum()), "with_caption": int(ok.v_caption.ne("").sum()),
          "with_logo": int(ok.v_logo_brands.map(len).gt(0).sum()),
          "by_role": df.groupby("vision_role").vision_ok.agg(["size", "sum"]).astype(int).to_dict("index"),
          "colours_dropped_top": dropped.most_common(20)}
with open(os.path.splitext(out)[0] + "_report.json", "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
