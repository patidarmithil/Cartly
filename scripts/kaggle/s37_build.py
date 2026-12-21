"""Build the step 3.7 embedding inputs: Kaggle dataset, kernel folder, and the keyword text for BM25.

Usage: python -I -X utf8 s37_build.py <catalog dir> <build dir> <kaggle username> <parts>
<parts> is "img", "txt" or "img,txt". Image vectors need nothing from steps 3.4 to 3.6; the text template uses
their outputs when present in <catalog dir> (attrs_vision.parquet, text_tags.parquet, descriptions.parquet) and
says which are missing, so build the "txt" part only after they are merged.

Writes:
- <build dir>/data: images.jsonl.gz (asin, img_url; every product with an image whose role is not minimal) and
  texts.jsonl.gz (asin, text: "title. brand. category. key attributes. caption. first 60 words of description").
  Upload with `kaggle datasets create -p .` (or `version -m ...`) from inside that folder.
- <build dir>/kernel: the embedding script and metadata. Push with `kaggle kernels push -p .` from inside it.
- <catalog dir>/kw_text.parquet: the text the sparse BM25 vector is made from in Phase 4: title, brand, model
  numbers and attribute values, lower case, de-duplicated.
"""
import sys, os, json, gzip, re

import pandas as pd

cat_dir, build, user, parts = sys.argv[1:5]
p = lambda name: os.path.join(cat_dir, name)
cat = pd.read_parquet(p("catalog_base.parquet"), columns=["asin", "title", "category_l1", "category_l2", "image_role",
                                                          "has_image", "image_url", "description"])
cat = cat.merge(pd.read_parquet(p("attrs_rules.parquet"), columns=["asin", "brand", "colors", "material", "attrs"]),
                on="asin", how="left")
missing = []
for name, cols in (("attrs_vision.parquet", ["asin", "v_caption", "v_colors", "v_pattern"]),
                   ("text_tags.parquet", ["asin", "text_caption", "topics", "best_for"]),
                   ("descriptions.parquet", ["asin", "description", "faithful"])):
    if os.path.exists(p(name)):
        extra = pd.read_parquet(p(name), columns=cols)
        if name == "descriptions.parquet":
            extra = extra[extra.faithful].drop(columns="faithful").rename(columns={"description": "gen_description"})
        cat = cat.merge(extra, on="asin", how="left")
    else:
        missing.append(name)
NO_FACT = {"unit_price", "unit_price_per", "price", "mrp"}
GROUP = {"womens_clothing": "women's clothing", "mens_clothing": "men's clothing", "toys_baby": "toys and baby",
         "bags_watches_accessories": "bags, watches and accessories", "car_bike": "car and bike",
         "laptops_computers": "laptops and computers", "tv_cameras_wearables": "tv, cameras and wearables",
         "home_kitchen": "home and kitchen"}


def lst(v):
    return [str(x) for x in v] if v is not None and not isinstance(v, (str, float)) else []


def txt(v):
    return " ".join(v.split()) if isinstance(v, str) else ""


def attrs(r):
    try:
        a = {k: ", ".join(map(str, v)) if isinstance(v, list) else v
             for k, v in json.loads(r.attrs).items() if k not in NO_FACT and v not in (None, "", [])}
    except (TypeError, json.JSONDecodeError):
        a = {}
    colours = lst(getattr(r, "v_colors", None)) or lst(r.colors)
    if colours:
        a["colour"] = " ".join(colours)
    if txt(r.material) and r.material not in map(str, a.values()):
        a["material"] = r.material
    if txt(getattr(r, "v_pattern", None)) not in ("", "not applicable", "solid"):
        a["pattern"] = r.v_pattern
    return a


def template(r, a):
    caption = txt(getattr(r, "v_caption", None)) or txt(getattr(r, "text_caption", None))
    desc = txt(r.description) if r.category_l1 == "books" else txt(getattr(r, "gen_description", None))
    tags = lst(getattr(r, "topics", None)) + lst(getattr(r, "best_for", None))
    pieces = [txt(r.title), txt(r.brand), f"{GROUP.get(r.category_l1, r.category_l1.replace('_', ' '))} > {r.category_l2}",
              ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in a.items()), caption,
              ("for " + ", ".join(tags)) if tags else "", " ".join(desc.split()[:60])]
    return ". ".join(x.strip(" .") for x in pieces if x and x.strip(" ."))


def kw(r, a):
    """Lower-case words of the title, brand and attribute values, each once; model numbers ("wh-1000xm4") survive."""
    source = f"{txt(r.title)} {txt(r.brand)} " + " ".join(str(v) for v in a.values() if not isinstance(v, bool))
    words = re.findall(r"[a-z0-9][a-z0-9'+.-]*[a-z0-9]|[a-z0-9]", source.lower())
    return " ".join(dict.fromkeys(words))


data_dir, kern_dir = os.path.join(build, "data"), os.path.join(build, "kernel")
os.makedirs(data_dir, exist_ok=True)
os.makedirs(kern_dir, exist_ok=True)
n_img = 0
kws = []
with gzip.open(os.path.join(data_dir, "images.jsonl.gz"), "wt", encoding="utf-8") as fi, \
        gzip.open(os.path.join(data_dir, "texts.jsonl.gz"), "wt", encoding="utf-8") as ft:
    for r in cat.itertuples(index=False):
        a = attrs(r)
        ft.write(json.dumps({"asin": r.asin, "text": template(r, a)}, ensure_ascii=False) + "\n")
        if r.has_image and r.image_role != "minimal" and isinstance(r.image_url, str):
            fi.write(json.dumps({"asin": r.asin, "img_url": r.image_url}) + "\n")
            n_img += 1
        kws.append({"asin": r.asin, "kw_text": kw(r, a)})
pd.DataFrame(kws).to_parquet(p("kw_text.parquet"), index=False)
slug = "cartly-s37-input"
with open(os.path.join(data_dir, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}, fh, indent=1)
here = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(here, "s37_embed_template.py"), encoding="utf-8").read().replace("__PARTS__", parts)
with open(os.path.join(kern_dir, "s37_embed.py"), "w", encoding="utf-8") as fh:
    fh.write(code)
meta = {"id": f"{user}/cartly-s37-embed", "title": "cartly-s37-embed", "code_file": "s37_embed.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/{slug}"], "competition_sources": [],
        "kernel_sources": []}
with open(os.path.join(kern_dir, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(f"texts {len(cat)}, images {n_img}, parts {parts}; missing inputs: {missing or 'none'}")
