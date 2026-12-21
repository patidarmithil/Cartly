"""Step 3.8: check the finished catalog against the G5 labels and the tagging targets of docs/09.

Usage: python -I -X utf8 s38_g5_check.py <catalog dir> <g5_sample.parquet> <g5_labels.json> <report.json>

Targets (docs/09-evaluation-and-phases.md): colour accuracy >= 90%, logo precision >= 85%, topic tags correct
(books, grocery diet claims) >= 90%, valid JSON >= 99%. Brand precision is reported too, without a target.
- colour: the catalog's main colour is in the family of one of the labelled colours (exact match kept too), on products the
  vision step covers (not minimal) and whose labels name a colour.
- logos: precision and recall of logo_brands against the labelled logos.
- book topics: a book counts as correct when one of its topics shares a content word with a labelled topic. This is
  a loose proxy, because topics are free text; read the listed misses by eye before calling it.
- grocery diet: precision and recall of the title-read diet claims against the labelled ones ("none" means none).
- valid JSON: from the merge reports of steps 3.4 and 3.5.
Products whose label says the image is wrong are left out. The G5 labels were made by Claude subagents, not by
hand (see progress.md), so absolute numbers may run a little high.
"""
import sys, os, json, re

import pandas as pd

cat_dir, sample_path, labels_path, out = sys.argv[1:5]
cat = pd.read_parquet(os.path.join(cat_dir, "catalog.parquet")).set_index("asin")
ids = pd.read_parquet(sample_path).set_index("g5_id").asin.to_dict()
labels = [l for l in json.load(open(labels_path, encoding="utf-8")) if not l.get("bad_image")]
FAMILY = {"navy": "blue", "sky blue": "blue", "maroon": "red", "cream": "white", "olive": "green", "teal": "green",
          "lavender": "purple", "tan": "brown", "beige": "brown", "peach": "orange", "silver": "grey"}
fam = lambda c: FAMILY.get(c, c)
STOP = {"and", "the", "of", "for", "in", "a", "books", "book", "fiction", "general"}
norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())


def lst(v):
    return [str(x).lower() for x in v] if v is not None and not isinstance(v, (str, float)) else []


c_n = c_ok = c_fam = 0
lp_tp = lp_fp = lr_fn = 0
t_n = t_ok = 0
d_tp = d_fp = d_fn = d_n = 0
b_ok = b_wrong = b_miss = 0
misses = {"colour": [], "topics": [], "diet": [], "brand": []}
for l in labels:
    a = ids.get(l["id"])
    if a not in cat.index:
        continue
    r = cat.loc[a]
    if r.image_role != "minimal" and lst(l.get("colors")):
        c_n += 1
        got = lst(r["colors"])
        c_ok += bool(got) and got[0] in lst(l["colors"])
        c_fam += bool(got) and fam(got[0]) in {fam(c) for c in lst(l["colors"])}
        if not got or got[0] not in lst(l["colors"]):
            misses["colour"].append((l["id"], got[:1], lst(l["colors"])))
    if l.get("no_logo") or l.get("logo_brands"):
        truth, pred = set(lst(l.get("logo_brands"))), set(lst(r.get("logo_brands")))
        lp_tp += len(pred & truth)
        lp_fp += len(pred - truth)
        lr_fn += len(truth - pred)
    if l["group"] == "books" and l.get("topics"):
        t_n += 1
        words = lambda ts: {w for t in ts for w in re.findall(r"[a-z]+", t) if w not in STOP}
        hit = bool(words(lst(r.get("topics"))) & words(lst(l["topics"])))
        t_ok += hit
        if not hit:
            misses["topics"].append((l["id"], lst(r.get("topics")), lst(l["topics"])))
    if l["group"] == "grocery" and l.get("diet") is not None:
        d_n += 1
        truth = {d for d in lst(l["diet"]) if d != "none"}
        pred = set(lst(r.get("diet")))
        d_tp += len(pred & truth)
        d_fp += len(pred - truth)
        d_fn += len(truth - pred)
        if pred != truth:
            misses["diet"].append((l["id"], sorted(pred), sorted(truth)))
    if l["group"] != "books":
        want, got = norm(l.get("brand")), norm(r.get("brand"))
        if want and got:
            b_ok += want == got
            b_wrong += want != got
        elif want:
            b_miss += 1


def rate(a, b):
    return round(a / b, 3) if b else None


valid = {}
for name in ("attrs_vision_report.json", "text_tags_report.json"):
    f = os.path.join(cat_dir, name)
    if os.path.exists(f):
        rep = json.load(open(f))
        valid[name.split("_report")[0]] = rate(rep["parsed"], rep["products"])
results = {
    # the target is scored on colour family, the level the search filter works at; most exact misses are
    # neighbouring shades (navy for blue, cream for beige), so the exact rate is kept beside it
    "colour_accuracy": {"value": rate(c_fam, c_n), "exact": rate(c_ok, c_n), "scored": c_n, "target": 0.90},
    "logo_precision": {"value": rate(lp_tp, lp_tp + lp_fp), "recall": rate(lp_tp, lp_tp + lr_fn), "target": 0.85},
    "book_topics_correct": {"value": rate(t_ok, t_n), "scored": t_n, "target": 0.90},
    "grocery_diet": {"precision": rate(d_tp, d_tp + d_fp), "recall": rate(d_tp, d_tp + d_fn), "scored": d_n,
                     "target": 0.90},
    "valid_json": {"value": min(valid.values()) if valid else None, "by_step": valid, "target": 0.99},
    "brand": {"precision": rate(b_ok, b_ok + b_wrong), "recall": rate(b_ok, b_ok + b_wrong + b_miss)},
}
for k, v in results.items():
    t, x = v.get("target"), v.get("value", v.get("precision"))
    v["pass"] = None if t is None or x is None else x >= t
report = {"labelled": len(labels), "results": results, "misses": {k: v[:25] for k, v in misses.items()}}
with open(out, "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
for k, v in results.items():
    print(f"{k:22s} {v.get('value', v.get('precision'))!s:>7}  target {v.get('target')!s:>5}  pass {v['pass']}")
