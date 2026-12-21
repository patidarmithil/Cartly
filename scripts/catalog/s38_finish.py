"""Phase 3 finish: run every laptop step after the Kaggle outputs are downloaded, in order, in one command.

Usage: python -I -X utf8 s38_finish.py [--push]   (run from the project root)

Each Kaggle step is merged only when its output folder exists, so this can run after any of them finishes:
  3.4 data/interim/tags/       -> data/catalog/attrs_vision.parquet   (s34_merge.py)
  3.5 data/interim/text/       -> data/catalog/text_tags.parquet      (s35_merge.py)
  3.6 data/interim/gen/        -> descriptions, review_summaries      (s36_merge.py, needs build/kaggle/s36 input)
  3.7 data/interim/embed/      -> vec_txt / vec_img, group_fixes_knn  (s37_vectors.py)
  pack data/interim/pack/r*/   -> pack_read.parquet, grocery diet     (s39_merge.py)
Then always: s38_catalog, s38_lite, s38_sqlite (full and lite), s38_manifest, s38_profile_check and s38_g5_check.
--push also uploads to the Hub (s38_push_hub.py), which needs your own `hf auth login` first.
Stops at the first step that fails.
"""
import sys, os, subprocess

PY = [sys.executable, "-I", "-X", "utf8"]
S = "scripts/catalog/"
C = "data/catalog"
REPO = "mithil77/cartly-artifacts"


def has_output(d):
    return os.path.isdir(d) and any(f.endswith((".jsonl", ".npy")) for _, _, fs in os.walk(d) for f in fs)


steps = []
if has_output("data/interim/tags"):
    steps.append(("3.4 merge", [S + "s34_merge.py", "data/interim/tags", f"{C}/attrs_vision.parquet"]))
if has_output("data/interim/text"):
    steps.append(("3.5 merge", [S + "s35_merge.py", "data/interim/text", f"{C}/text_tags.parquet"]))
if has_output("data/interim/gen"):
    steps.append(("3.6 merge", [S + "s36_merge.py", "data/interim/gen", "build/kaggle/s36/data/products.jsonl.gz", C]))
if has_output("data/interim/embed"):
    steps.append(("3.7 vectors", [S + "s37_vectors.py", "data/interim/embed", f"{C}/catalog_base.parquet", C]))
if any(os.path.isdir(d) for d in __import__("glob").glob("data/interim/pack/r*")):
    steps.append(("pack merge", [S + "s39_merge.py", "data/interim/pack", f"{C}/pack_read.parquet"]))
steps += [("catalog", [S + "s38_catalog.py", C]),
          ("lite", [S + "s38_lite.py", C]),
          ("sqlite", [S + "s38_sqlite.py", f"{C}/catalog.parquet", f"{C}/catalog.sqlite"]),
          ("sqlite lite", [S + "s38_sqlite.py", f"{C}/lite/catalog.parquet", f"{C}/lite/catalog.sqlite"]),
          ("manifest", [S + "s38_manifest.py", C]),
          ("profile check", [S + "s38_profile_check.py", f"{C}/catalog.parquet", "config/category_profiles.yaml",
                             f"{C}/profile_check.json"]),
          ("G5 check", [S + "s38_g5_check.py", C, "data/eval/g5_sample.parquet", "data/eval/g5_labels.json",
                        "data/eval/g5_check.json"])]
if "--push" in sys.argv:
    steps.append(("Hub push", [S + "s38_push_hub.py", C, REPO]))

for name, cmd in steps:
    print(f"\n=== {name} ===", flush=True)
    if subprocess.run(PY + cmd).returncode:
        sys.exit(f"step '{name}' failed; fix it and run again")
print("\nPhase 3 finish: all steps ran")
