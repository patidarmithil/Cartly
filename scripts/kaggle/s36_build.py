"""Build the step 3.6 Kaggle input dataset and kernel folder.

Usage: python -I -X utf8 s36_build.py <catalog dir> <gen dir> <build dir> <kaggle username> <run name>

<catalog dir> holds catalog_base.parquet, attrs_rules.parquet and books_reviews.parquet, and, once steps 3.4 and
3.5 are merged, attrs_vision.parquet and text_tags.parquet. Those two are optional: without them the descriptions
are written from the title and rule attributes alone, so build after both are merged.
- <build dir>/data: products.jsonl.gz, one line per task (desc for every non-book product, review for every book
  with reviews). Upload with `kaggle datasets create -p .` (or `version`) from inside that folder.
- <build dir>/kernel: the script with the items already done (every gen_*.jsonl under <gen dir>) pasted in.
"""
import sys, os, json, gzip, glob, base64, html

import pandas as pd

cat_dir, gen_dir, build, user, run = sys.argv[1:6]
p = lambda name: os.path.join(cat_dir, name)
cat = pd.read_parquet(p("catalog_base.parquet"), columns=["asin", "title", "category_l1", "category_l2", "author"])
rules = pd.read_parquet(p("attrs_rules.parquet"), columns=["asin", "brand", "colors", "material", "gender", "attrs"])
cat = cat.merge(rules, on="asin", how="left")
have_vision, have_text = os.path.exists(p("attrs_vision.parquet")), os.path.exists(p("text_tags.parquet"))
if have_vision:
    cat = cat.merge(pd.read_parquet(p("attrs_vision.parquet")), on="asin", how="left")
if have_text:
    cat = cat.merge(pd.read_parquet(p("text_tags.parquet")), on="asin", how="left")
NO_FACT = {"unit_price", "unit_price_per", "price", "mrp"}


def lst(v):
    return [str(x) for x in v] if isinstance(v, (list, tuple)) or hasattr(v, "tolist") else []


def txt(v):
    return v.strip() if isinstance(v, str) else ""


def facts(r):
    out = {"brand": txt(r.brand), "material": txt(r.material), "gender": txt(r.gender)}
    try:
        out.update({k: v for k, v in json.loads(r.attrs).items() if k not in NO_FACT})
    except (TypeError, json.JSONDecodeError):
        pass
    colours = lst(getattr(r, "v_colors", None)) or lst(r.colors)
    if colours:
        out["colours"] = ", ".join(colours)
    if have_vision:
        for k, name in (("v_pattern", "pattern"), ("v_form", "form"), ("v_graphic", "print"),
                        ("v_caption", "photo shows")):
            v = txt(getattr(r, k, None))
            if v and v != "not applicable":
                out[name] = v
        for k, name in (("v_style", "style"), ("v_occasion", "occasion")):
            if lst(getattr(r, k, None)):
                out[name] = ", ".join(lst(getattr(r, k)))
    if have_text:
        for k, name in (("best_for", "suits"), ("topics", "about")):
            if lst(getattr(r, k, None)):
                out[name] = ", ".join(lst(getattr(r, k)))
        if txt(getattr(r, "text_caption", None)):
            out["summary"] = txt(r.text_caption)
    return "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in out.items() if v not in (None, "", [])
                     and v == v)


reviews = pd.read_parquet(p("books_reviews.parquet"))
reviews = reviews.sort_values("helpful_vote", ascending=False).groupby("parent_asin").head(12)
by_book = {a: [{"rating": int(r.rating), "text": " ".join(html.unescape(f"{r.title}. {r.text}").split())[:300]}
               for r in g.itertuples()] for a, g in reviews.groupby("parent_asin")}

data_dir, kern_dir = os.path.join(build, "data"), os.path.join(build, "kernel")
os.makedirs(data_dir, exist_ok=True)
os.makedirs(kern_dir, exist_ok=True)
counts = {"desc": 0, "review": 0}
with gzip.open(os.path.join(data_dir, "products.jsonl.gz"), "wt", encoding="utf-8") as fh:
    for r in cat.itertuples(index=False):
        if r.category_l1 == "books":
            if r.asin in by_book:
                fh.write(json.dumps({"task": "review", "asin": r.asin, "title": r.title, "author": txt(r.author),
                                     "reviews": by_book[r.asin]}, ensure_ascii=False) + "\n")
                counts["review"] += 1
            continue
        fh.write(json.dumps({"task": "desc", "asin": r.asin, "title": r.title, "group": r.category_l1,
                             "sub": r.category_l2, "facts": facts(r)}, ensure_ascii=False) + "\n")
        counts["desc"] += 1
slug = "cartly-s36-input"
with open(os.path.join(data_dir, "dataset-metadata.json"), "w") as fh:
    json.dump({"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}, fh, indent=1)

done = set()
for path in glob.glob(os.path.join(gen_dir, "**", "gen_*.jsonl"), recursive=True):
    with open(path, encoding="utf-8") as fh:
        done.update(f"{r['task']}:{r['asin']}" for r in map(json.loads, fh) if r["json"] is not None)
blob = base64.b64encode(gzip.compress(json.dumps(sorted(done)).encode())).decode()
here = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(here, "s36_text_gen_template.py"), encoding="utf-8").read()
code = code.replace("__DONE__", blob).replace("__RUN__", run)
with open(os.path.join(kern_dir, "s36_text_gen.py"), "w", encoding="utf-8") as fh:
    fh.write(code)
meta = {"id": f"{user}/cartly-s36-text-gen", "title": "cartly-s36-text-gen", "code_file": "s36_text_gen.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [f"{user}/{slug}"], "competition_sources": [],
        "kernel_sources": []}
with open(os.path.join(kern_dir, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(f"{counts} items, {len(done)} already done; vision tags {'in' if have_vision else 'MISSING'}, "
      f"text tags {'in' if have_text else 'MISSING'}")
