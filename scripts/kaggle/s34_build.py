"""Build the step 3.4 Kaggle input dataset and kernel folder.

Usage: python -I -X utf8 s34_build.py <catalog_base.parquet> <tags dir> <build dir> <kaggle username> <run name>

- <build dir>/data: products.jsonl.gz (every visual or supporting product) plus dataset metadata. Upload once with
  `kaggle datasets create -p <build dir>/data` (private by default); it only needs a new version if the catalog changes.
- <build dir>/kernel: the tagging script with the ASINs already tagged (from every tags_*.jsonl under <tags dir>,
  answers that parsed only) pasted in, plus kernel metadata. Push with `kaggle kernels push -p <build dir>/kernel`.
After each run, download its output into a new folder under <tags dir> and build again with a new run name.
"""
import sys, os, json, gzip, glob, base64

import pandas as pd

src, tags_dir, build, user, run = sys.argv[1:6]
cat = pd.read_parquet(src, columns=["asin", "title", "category_l1", "category_l2", "image_role", "image_url", "has_image"])
cat = cat[cat.image_role.isin(["visual", "supporting"]) & cat.has_image & cat.image_url.notna()]
data_dir, kern_dir = os.path.join(build, "data"), os.path.join(build, "kernel")
os.makedirs(data_dir, exist_ok=True)
os.makedirs(kern_dir, exist_ok=True)

with gzip.open(os.path.join(data_dir, "products.jsonl.gz"), "wt", encoding="utf-8") as fh:
    for r in cat.itertuples(index=False):
        fh.write(json.dumps({"asin": r.asin, "title": r.title, "group": r.category_l1, "sub": r.category_l2,
                             "role": r.image_role, "img_url": r.image_url}, ensure_ascii=False) + "\n")
slug = "cartly-s34-input"
with open(os.path.join(data_dir, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}, fh, indent=1)

done = set()
for path in glob.glob(os.path.join(tags_dir, "**", "tags_*.jsonl"), recursive=True):
    with open(path, encoding="utf-8") as fh:
        done.update(r["asin"] for r in map(json.loads, fh) if r["json"] is not None)
done &= set(cat.asin)
blob = base64.b64encode(gzip.compress(json.dumps(sorted(done)).encode())).decode()
here = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(here, "s34_vision_tag_template.py"), encoding="utf-8").read()
code = code.replace("__DONE__", blob).replace("__RUN__", run)
with open(os.path.join(kern_dir, "s34_vision_tag.py"), "w", encoding="utf-8") as fh:
    fh.write(code)
meta = {"id": f"{user}/cartly-s34-vision-tag", "title": "cartly-s34-vision-tag", "code_file": "s34_vision_tag.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/{slug}"], "competition_sources": [],
        "kernel_sources": []}
with open(os.path.join(kern_dir, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(f"{len(cat)} products in scope ({cat.image_role.value_counts().to_dict()}), {len(done)} already tagged, "
      f"{len(cat) - len(done)} for run {run}; script {len(code) / 1e6:.1f} MB")
