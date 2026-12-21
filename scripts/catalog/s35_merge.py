"""Step 3.5: merge the Kaggle text-tagging output into one clean table.

Usage: python -I -X utf8 s35_merge.py <text dir> <out text_tags.parquet>
Reads every text_*.jsonl under <text dir> (one folder per Kaggle run); a later parsed answer for the same ASIN
replaces an earlier one. Tags are lower-cased, trimmed, de-duplicated and capped (3 best_for, 4 topics); empty or
placeholder values ("none", "n/a", "unknown") are dropped. Writes the table plus a small report next to it.
"""
import sys, os, json, glob
from collections import Counter

import pandas as pd

text_dir, out = sys.argv[1], sys.argv[2]
JUNK = {"", "none", "n/a", "na", "unknown", "null", "not applicable", "unsure", "-"}


def tags(v, cap):
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    seen = []
    for x in v:
        x = " ".join(str(x).lower().split()).strip(" .,;")
        if x not in JUNK and len(x) <= 40 and x not in seen:
            seen.append(x)
    return seen[:cap]


def text(v, cap):
    v = " ".join(v.split()) if isinstance(v, str) else ""
    return "" if v.lower() in JUNK else v[:cap]


best = {}
for path in sorted(glob.glob(os.path.join(text_dir, "**", "text_*.jsonl"), recursive=True)):
    with open(path, encoding="utf-8") as fh:
        for rec in map(json.loads, fh):
            if rec["json"] is not None or rec["asin"] not in best:
                best[rec["asin"]] = rec

rows = []
for asin, rec in best.items():
    j = rec["json"] if isinstance(rec["json"], dict) else {}
    rows.append({"asin": asin, "text_role": rec["role"], "text_ok": bool(j),
                 "best_for": tags(j.get("best_for"), 3), "topics": tags(j.get("topics"), 4),
                 "audience": text(j.get("audience"), 60).lower(), "text_caption": text(j.get("caption"), 300)})
df = pd.DataFrame(rows)
df.to_parquet(out, index=False)
ok = df[df.text_ok]
report = {"products": len(df), "parsed": int(df.text_ok.sum()),
          "by_role": df.groupby("text_role").text_ok.agg(["size", "sum"]).astype(int).to_dict("index"),
          "with_best_for": int(ok.best_for.map(len).gt(0).sum()), "with_topics": int(ok.topics.map(len).gt(0).sum()),
          "with_audience": int(ok.audience.ne("").sum()), "with_caption": int(ok.text_caption.ne("").sum()),
          "top_best_for": Counter(t for l in ok.best_for for t in l).most_common(30),
          "top_topics": Counter(t for l in ok.topics for t in l).most_common(30),
          "top_audience": Counter(ok.audience[ok.audience.ne("")]).most_common(20)}
with open(os.path.splitext(out)[0] + "_report.json", "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
