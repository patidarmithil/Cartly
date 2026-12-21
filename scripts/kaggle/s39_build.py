"""Build the grocery pack-read Kaggle input dataset and kernel folder.

Usage: python -I -X utf8 s39_build.py <catalog.parquet> <g5_sample.parquet> <pack dir> <build dir> <kaggle username> <run> [pilot]

- <build dir>/data: products.jsonl.gz, every grocery product with an image. The G5 grocery products come first,
  then the rest in a fixed shuffle, so a pilot that reads only the first few hundred is scored on G5 for free.
  Upload with `kaggle datasets create -p <build dir>/data` (private by default).
- <build dir>/kernel: the script with the run name and the ASINs already read filled in (every parsed answer in
  <pack dir>/r*/pack_*.jsonl; pilot folders are left out, since their settings may differ). With `pilot`, it
  reads only the first 200 products and uses its own kernel slug, because the Kaggle API downloads only the
  latest version of a kernel's output.
"""
import sys, os, json, gzip, glob, base64

import pandas as pd

src, g5_path, pack_dir, build, user, run = sys.argv[1:7]
pilot = len(sys.argv) > 7 and sys.argv[7] == "pilot"
cat = pd.read_parquet(src, columns=["asin", "title", "category_l1", "image_url", "has_image"])
cat = cat[(cat.category_l1 == "grocery") & cat.has_image & cat.image_url.notna()]
g5 = set(pd.read_parquet(g5_path, columns=["asin"]).asin)
first = cat[cat.asin.isin(g5)]
rest = cat[~cat.asin.isin(g5)].sample(frac=1, random_state=42)
order = pd.concat([first, rest])

data_dir, kern_dir = os.path.join(build, "data"), os.path.join(build, "kernel")
os.makedirs(data_dir, exist_ok=True)
os.makedirs(kern_dir, exist_ok=True)
with gzip.open(os.path.join(data_dir, "products.jsonl.gz"), "wt", encoding="utf-8") as fh:
    for r in order.itertuples(index=False):
        fh.write(json.dumps({"asin": r.asin, "title": r.title, "img_url": r.image_url}, ensure_ascii=False) + "\n")
slug = "cartly-s39-input"
with open(os.path.join(data_dir, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}, fh, indent=1)

done = set()
if not pilot:
    for path in glob.glob(os.path.join(pack_dir, "r*", "pack_*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            done.update(r["asin"] for r in map(json.loads, fh) if r["json"] is not None)
blob = base64.b64encode(gzip.compress(json.dumps(sorted(done)).encode())).decode()
here = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(here, "s39_pack_read_template.py"), encoding="utf-8").read().replace("__RUN__", run).replace("__DONE__", blob)
if pilot:
    code = code.replace('os.environ.get("PACK_LIMIT", 0)', 'os.environ.get("PACK_LIMIT", 200)')
with open(os.path.join(kern_dir, "s39_pack_read.py"), "w", encoding="utf-8") as fh:
    fh.write(code)
kslug = "cartly-s39-pack-pilot" if pilot else "cartly-s39-pack-read"
meta = {"id": f"{user}/{kslug}", "title": kslug, "code_file": "s39_pack_read.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/{slug}"], "competition_sources": [],
        "kernel_sources": []}
with open(os.path.join(kern_dir, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(f"{len(order)} grocery products ({len(first)} from G5 first), {len(done)} already read; kernel {kslug}, run {run}"
      f"{', reads the first 200' if pilot else ''}")
