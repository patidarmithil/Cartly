"""Build the Laya training dataset and one kernel folder for step 5.4.

Usage: python -I -X utf8 s54_build.py <candidate> <build dir> <kaggle username> [pilot]
       candidate: en-base | en-typed | ml-base

- <build dir>/data: train, calib, dev, dev_unseen (jsonl) and report.json from data/laya/. G1 is not copied.
  Upload with `kaggle datasets create -p <build dir>/data` (private by default), later `kaggle datasets version`.
- <build dir>/kernel-<candidate>[-pilot]: the script with the run name, the base checkpoint (repo and the pinned SHA from
  config/settings.yaml) and eval/laya_metrics.py filled in, plus kernel-metadata.json. One slug per candidate, since the
  Kaggle API downloads only the latest version's output. `pilot` trains on 300 rows for one epoch and has its own slug.
"""
import sys, os, json, shutil

import yaml

cand, build, user = sys.argv[1:4]
pilot = len(sys.argv) > 4 and sys.argv[4] == "pilot"
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(os.path.join(here, "..", ".."))
laya = yaml.safe_load(open(os.path.join(root, "config", "settings.yaml"), encoding="utf-8"))["laya"]

BASES = {
    "en-base": {"repo": laya["english"]["repo"], "revision": laya["english"]["revision"], "subfolder": ""},
    "en-typed": {"repo": laya["english"]["repo"], "revision": laya["english"]["revision"], "subfolder": "typed-decisions"},
    "ml-base": {"repo": laya["multilingual"]["repo"], "revision": laya["multilingual"]["revision"], "subfolder": ""},
}
if cand not in BASES:
    sys.exit(f"candidate must be one of {sorted(BASES)}")

data_dir = os.path.join(build, "data")
os.makedirs(data_dir, exist_ok=True)
for name in ("train", "calib", "dev", "dev_unseen"):
    shutil.copy(os.path.join(root, "data", "laya", f"{name}.jsonl"), data_dir)
shutil.copy(os.path.join(root, "data", "laya", "report.json"), data_dir)
dslug = "cartly-laya-data"
with open(os.path.join(data_dir, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": dslug, "id": f"{user}/{dslug}", "licenses": [{"name": "other"}]}, fh, indent=1)

cfg = dict(BASES[cand], base=cand, epochs=1 if pilot else 4, train_limit=300 if pilot else 0,
           budget_s=int(2.5 * 3600) if pilot else int(7.5 * 3600))
run = cand + ("-pilot" if pilot else "")
metrics = open(os.path.join(root, "eval", "laya_metrics.py"), encoding="utf-8").read()
code = open(os.path.join(here, "s54_laya_train_template.py"), encoding="utf-8").read()
code = code.replace("__CFG__", json.dumps(cfg)).replace("__RUN__", run).replace("__METRICS__", metrics)
kern_dir = os.path.join(build, f"kernel-{run}")
os.makedirs(kern_dir, exist_ok=True)
with open(os.path.join(kern_dir, "s54_laya_train.py"), "w", encoding="utf-8") as fh:
    fh.write(code)
kslug = f"cartly-s54-{run}"
meta = {"id": f"{user}/{kslug}", "title": kslug, "code_file": "s54_laya_train.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/{dslug}"], "competition_sources": [],
        "kernel_sources": []}
with open(os.path.join(kern_dir, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(f"kernel {kslug} ({len(code) // 1024} KB), base {cand}, epochs {cfg['epochs']}, train rows "
      f"{cfg['train_limit'] or 'all'}, budget {cfg['budget_s'] / 3600:.1f} h")
