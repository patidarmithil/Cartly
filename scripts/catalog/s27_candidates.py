"""Step 2.7, part 1: choose the candidates whose images are fetched.

Each group gets 1.3 times its target from the English-titled rows of the pool, so that step 2.8
can still fill the target after dead images are known. The picking rule is in selection.py.
Books are not in the pool; they come from dataset C (s27_books.py).

Usage: python s27_candidates.py <interim dir>
"""
import sys, os, json
import pandas as pd
from category_map import TARGETS
from selection import pick

OVERSAMPLE = 1.3

interim = sys.argv[1]
pool = pd.read_parquet(os.path.join(interim, "pool.parquet"))
pool = pool[(pool.title_lang == "en") & pool.has_image_url]
report, parts = {}, []
for group, target in TARGETS.items():
    part, summary = pick(pool[pool.group == group], round(target * OVERSAMPLE))
    parts.append(part)
    report[group] = {"target": target, **summary}
    print(group, report[group], flush=True)

out = pd.concat(parts, ignore_index=True)
out.to_parquet(os.path.join(interim, "candidates.parquet"), index=False)
with open(os.path.join(interim, "candidates_report.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1, ensure_ascii=False)
print("candidates", len(out))
