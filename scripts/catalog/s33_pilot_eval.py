"""Step 3.3: score the vision pilot against the G5 hand labels.

Usage: python -I -X utf8 s33_pilot_eval.py <g5_labels.json> <pilot output dir> <report.json>
The pilot dir holds the pilot_<model>.jsonl files and pilot_summary.json from the Kaggle run.

Metrics (targets from docs/09-evaluation-and-phases.md):
- colour accuracy: the model's main colour is one of the labelled colours (target 90%); also reported by
  colour family, which forgives navy against blue
- pattern accuracy on visual products
- logo precision (target 85%) and recall, over products whose labels say what logos are visible
- valid JSON rate (target 99%), seconds per product and GPU hours for 80,000 products
Products labelled "image is wrong or unusable" are left out.
"""
import sys, os, json, glob

labels_path, pilot_dir, report_path = sys.argv[1], sys.argv[2], sys.argv[3]
FAMILY = {"navy": "blue", "sky blue": "blue", "maroon": "red", "cream": "white", "olive": "green", "teal": "green",
          "lavender": "purple", "tan": "brown", "beige": "brown", "peach": "orange", "silver": "grey"}
fam = lambda c: FAMILY.get(c, c)
labels = {l["id"]: l for l in json.load(open(labels_path, encoding="utf-8")) if not l.get("bad_image")}
summary = json.load(open(os.path.join(pilot_dir, "pilot_summary.json"))) if os.path.exists(
    os.path.join(pilot_dir, "pilot_summary.json")) else {"models": {}}


def norm_list(x):
    if isinstance(x, str):
        x = [x] if x else []
    return [str(v).strip().lower() for v in (x or []) if str(v).strip()]


report = {"labelled": len(labels), "models": {}}
for path in sorted(glob.glob(os.path.join(pilot_dir, "pilot_*.jsonl"))):
    tag = os.path.basename(path)[6:-6]
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    n = len(rows)
    valid = sum(r["json"] is not None for r in rows)
    c_n = c_ok = c_fam = p_n = p_ok = 0
    lp_tp = lp_fp = lr_tp = lr_fn = 0
    for r in rows:
        lab, out = labels.get(r["id"]), r["json"] or {}
        if not lab:
            continue
        want = norm_list(lab.get("colors"))
        got = norm_list(out.get("colors"))
        if want and r["role"] != "minimal":  # minimal products are not asked for colours
            c_n += 1
            if got and got[0] in want:
                c_ok += 1
            if got and fam(got[0]) in {fam(c) for c in want}:
                c_fam += 1
        if r["role"] == "visual" and lab.get("pattern") and lab["pattern"] != "not applicable":
            p_n += 1
            p_ok += str(out.get("pattern", "")).lower() == lab["pattern"]
        if lab.get("no_logo") or lab.get("logo_brands"):
            truth = set(norm_list(lab.get("logo_brands")))
            pred = set(norm_list(out.get("logo_brands")))
            lp_tp += len(pred & truth)
            lp_fp += len(pred - truth)
            lr_tp += len(pred & truth)
            lr_fn += len(truth - pred)
    full = next((k for k in summary["models"] if k.endswith(tag)), None)
    s = summary["models"].get(full, {})
    report["models"][tag] = {
        "answers": n,
        "valid_json": round(valid / max(n, 1), 4),
        "colour_accuracy": round(c_ok / c_n, 3) if c_n else None,
        "colour_family_accuracy": round(c_fam / c_n, 3) if c_n else None,
        "colour_scored": c_n,
        "pattern_accuracy": round(p_ok / p_n, 3) if p_n else None,
        "pattern_scored": p_n,
        "logo_precision": round(lp_tp / (lp_tp + lp_fp), 3) if lp_tp + lp_fp else None,
        "logo_recall": round(lr_tp / (lr_tp + lr_fn), 3) if lr_tp + lr_fn else None,
        "seconds_per_product": s.get("seconds_per_product"),
        "gpu_hours_for_80k_one_gpu": s.get("gpu_hours_for_80k_one_gpu"),
        "peak_gpu_mem_gb": s.get("peak_gpu_mem_gb"),
    }
with open(report_path, "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)
print(json.dumps(report, indent=1))
