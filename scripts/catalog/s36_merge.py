"""Step 3.6: merge the Kaggle descriptions and book review summaries, with a faithfulness check.

Usage: python -I -X utf8 s36_merge.py <gen dir> <s36 input products.jsonl.gz> <out dir>
Writes <out dir>/descriptions.parquet (asin, description, text_source "generated", faithful, problem) and
<out dir>/review_summaries.parquet (asin, pros, cons, aspects JSON, best_for, review_count_used), plus a report.

Faithfulness, kept cheap and strict: every number in a description must appear in the title or facts it was
written from, and banned claim words (best, guaranteed, cure, free delivery, discount, rating) must not appear
unless the source has them. A description that fails is kept but marked faithful=false, so the catalog can fall
back to the title and caption for it.
"""
import sys, os, json, glob, gzip, re
from collections import Counter

import pandas as pd

gen_dir, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
items = {}
with gzip.open(src, "rt", encoding="utf-8") as fh:
    for p in map(json.loads, fh):
        items[(p["task"], p["asin"])] = p
best = {}
for path in sorted(glob.glob(os.path.join(gen_dir, "**", "gen_*.jsonl"), recursive=True)):
    with open(path, encoding="utf-8") as fh:
        for rec in map(json.loads, fh):
            k = (rec["task"], rec["asin"])
            if rec["json"] is not None or k not in best:
                best[k] = rec

R_NUM = re.compile(r"\d+(?:\.\d+)?")
CLAIMS = re.compile(r"\b(best|guarantee[ds]?|cures?|clinically|free delivery|discount|offer|rated|ratings?|"
                    r"no\.? ?1|number one|bestsell\w*)\b", re.I)
desc, summ, problems = [], [], Counter()
for (task, asin), rec in best.items():
    j = rec["json"]
    if task == "desc":
        if not j:
            continue
        d = j["description"]
        p = items.get((task, asin), {})
        source = f"{p.get('title', '')} {p.get('facts', '')}"
        nums = {n.lstrip("0") or "0" for n in R_NUM.findall(source)}
        bad = [n for n in R_NUM.findall(d) if (n.lstrip("0") or "0") not in nums]
        claim = [c for c in CLAIMS.findall(d) if not re.search(rf"\b{re.escape(c)}\b", source, re.I)]
        problem = ("number " + ",".join(bad[:3])) if bad else ("claim " + ",".join(claim[:3])) if claim else ""
        problems[problem.split(" ")[0] or "none"] += 1
        desc.append({"asin": asin, "description": d, "text_source": "generated", "faithful": not problem,
                     "problem": problem})
    elif isinstance(j, dict):
        lst = lambda v, cap: [str(x).strip() for x in (v if isinstance(v, list) else []) if str(x).strip()][:cap]
        aspects = {k: float(v) for k, v in (j.get("aspects") or {}).items()
                   if isinstance(v, (int, float)) and 1 <= v <= 5} if isinstance(j.get("aspects"), dict) else {}
        n_rev = len(items.get((task, asin), {}).get("reviews", []))
        summ.append({"asin": asin, "pros": lst(j.get("pros"), 4), "cons": lst(j.get("cons"), 3),
                     "aspects": json.dumps(aspects), "best_for": lst(j.get("best_for"), 3), "review_count_used": n_rev})
d, s = pd.DataFrame(desc), pd.DataFrame(summ)
d.to_parquet(os.path.join(out, "descriptions.parquet"), index=False)
s.to_parquet(os.path.join(out, "review_summaries.parquet"), index=False)
want = Counter(t for t, _ in items)
report = {"descriptions": {"wanted": want["desc"], "written": len(d), "faithful": int(d.faithful.sum()) if len(d) else 0,
                           "problems": dict(problems)},
          "review_summaries": {"wanted": want["review"], "written": len(s)}}
with open(os.path.join(out, "s36_report.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
