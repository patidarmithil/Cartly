"""Build the step 3.5 Kaggle input dataset and kernel folder.

Usage: python -I -X utf8 s35_build.py <catalog_base.parquet> <attrs_rules.parquet> <text dir> <build dir> <user> <run name>

- <build dir>/data: products.jsonl.gz (all 100k products with the facts the teacher may use) plus dataset metadata.
  Upload once with `kaggle datasets create -p .` from inside that folder (private by default).
- <build dir>/kernel: the tagging script with the ASINs already tagged (from every text_*.jsonl under <text dir>,
  answers that parsed only) pasted in. Push with `kaggle kernels push -p .` from inside that folder.
"""
import sys, os, json, gzip, glob, base64

import pandas as pd

src, attrs_path, text_dir, build, user, run = sys.argv[1:7]
cat = pd.read_parquet(src, columns=["asin", "title", "category_l1", "category_l2", "image_role", "author",
                                    "description", "features"])
rules = pd.read_parquet(attrs_path, columns=["asin", "brand", "material", "gender", "pack_count", "attrs"])
cat = cat.merge(rules, on="asin", how="left")
data_dir, kern_dir = os.path.join(build, "data"), os.path.join(build, "kernel")
os.makedirs(data_dir, exist_ok=True)
os.makedirs(kern_dir, exist_ok=True)


def facts(r):
    """Rule attributes as a short "key: value; ..." line, leaving out empty ones."""
    out = {"brand": r.brand, "material": r.material, "gender": r.gender}
    if pd.notna(r.pack_count):
        out["pack of"] = int(r.pack_count)
    try:
        out.update(json.loads(r.attrs) if isinstance(r.attrs, str) else {})
    except json.JSONDecodeError:
        pass
    return "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in out.items()
                     if v is not None and v == v and v != "" and v != [] and k not in NO_FACT)


NO_FACT = {"unit_price", "unit_price_per", "price", "mrp"}  # prices change and do not belong in tags or captions


def as_text(v):
    if v is None or (isinstance(v, float) and v != v):
        return ""
    if not isinstance(v, str):
        v = " ".join(map(str, list(v)))
    return " ".join(v.split())


with gzip.open(os.path.join(data_dir, "products.jsonl.gz"), "wt", encoding="utf-8") as fh:
    for r in cat.itertuples(index=False):
        rec = {"asin": r.asin, "title": r.title, "group": r.category_l1, "sub": r.category_l2, "role": r.image_role,
               "attrs": facts(r)}
        if r.category_l1 == "books":  # books carry real descriptions; nothing else does
            rec["author"] = as_text(r.author)
            rec["desc"] = (as_text(r.description) + " " + as_text(r.features)).strip()[:700]
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
slug = "cartly-s35-input"
with open(os.path.join(data_dir, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}, fh, indent=1)

done = set()
for path in glob.glob(os.path.join(text_dir, "**", "text_*.jsonl"), recursive=True):
    with open(path, encoding="utf-8") as fh:
        done.update(r["asin"] for r in map(json.loads, fh) if r["json"] is not None)
done &= set(cat.asin)
blob = base64.b64encode(gzip.compress(json.dumps(sorted(done)).encode())).decode()
here = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(here, "s35_text_tag_template.py"), encoding="utf-8").read()
code = code.replace("__DONE__", blob).replace("__RUN__", run)
with open(os.path.join(kern_dir, "s35_text_tag.py"), "w", encoding="utf-8") as fh:
    fh.write(code)
meta = {"id": f"{user}/cartly-s35-text-tag", "title": "cartly-s35-text-tag", "code_file": "s35_text_tag.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/{slug}"], "competition_sources": [],
        "kernel_sources": []}
with open(os.path.join(kern_dir, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(f"{len(cat)} products ({cat.image_role.value_counts().to_dict()}), {len(done)} already tagged, "
      f"{len(cat) - len(done)} for run {run}")
