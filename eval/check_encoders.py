"""Correctness checks for backend/app/retrieve/encoders.py against the stored Kaggle vectors.

Run from the project root:  python -X utf8 eval/check_encoders.py
1. Document side: rebuild 20 product texts with the s37_build.py template, encode with no instruction, cosine to vec_txt.
2. Image side: encode 20 384px product images, cosine to vec_img.
3. Retrieval sanity: brute-force top 5 over the lite vectors for a few queries.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.retrieve.encoders import ImageEncoder, ImageTextEncoder, TextEncoder  # noqa: E402

LITE = ROOT / "data" / "catalog" / "lite"
FULL = ROOT / "data" / "catalog"
N = 20


def load_template():
    """Take the attrs/template functions straight from s37_build.py so the document text is built the same way."""
    src = (ROOT / "scripts" / "kaggle" / "s37_build.py").read_text(encoding="utf-8")
    start, end = src.index("NO_FACT ="), src.index("def kw(")
    ns = {"json": json, "re": re}
    exec(src[start:end], ns)  # noqa: S102
    return ns["attrs"], ns["template"]


def doc_frame(asins):
    p = lambda n: FULL / n
    cat = pd.read_parquet(p("catalog_base.parquet"), columns=["asin", "title", "category_l1", "category_l2", "image_role",
                                                              "has_image", "image_url", "description"])
    cat = cat[cat.asin.isin(asins)]
    cat = cat.merge(pd.read_parquet(p("attrs_rules.parquet"), columns=["asin", "brand", "colors", "material", "attrs"]),
                    on="asin", how="left")
    for name, cols in (("attrs_vision.parquet", ["asin", "v_caption", "v_colors", "v_pattern"]),
                       ("text_tags.parquet", ["asin", "text_caption", "topics", "best_for"]),
                       ("descriptions.parquet", ["asin", "description", "faithful"])):
        extra = pd.read_parquet(p(name), columns=cols)
        extra = extra[extra.asin.isin(asins)]
        if name == "descriptions.parquet":
            extra = extra[extra.faithful].drop(columns="faithful").rename(columns={"description": "gen_description"})
        cat = cat.merge(extra, on="asin", how="left")
    return cat


def cos_rows(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(1)


def main():
    cat = pd.read_parquet(LITE / "catalog.parquet")
    titles = dict(zip(cat.asin, cat.title))
    vt = np.load(LITE / "vec_txt.npy").astype(np.float32)
    ta = json.load(open(LITE / "vec_txt_asins.json"))
    vi = np.load(LITE / "vec_img.npy").astype(np.float32)
    ia = json.load(open(LITE / "vec_img_asins.json"))
    rng = np.random.default_rng(0)

    # 1. document side ---------------------------------------------------------------------------------------
    attrs, template = load_template()
    pick = [ta[i] for i in rng.choice(len(ta), N, replace=False)]
    frame = doc_frame(set(pick)).set_index("asin").loc[pick].reset_index()
    texts = [template(r, attrs(r)) for r in frame.itertuples(index=False)]
    print("example doc text:", texts[0][:300])
    enc = TextEncoder(threads=8, use_cache=False)
    # Kaggle sorted texts by length and padded per batch; batch of one here removes padding as a variable
    doc = enc.encode_documents(texts, batch_size=1)
    stored = vt[[ta.index(a) for a in pick]]
    c = cos_rows(doc, stored)
    print(f"DOC txt cosine: mean {c.mean():.4f} min {c.min():.4f} max {c.max():.4f}")
    doc_b = enc.encode_documents(texts, batch_size=16)
    cb = cos_rows(doc_b, stored)
    print(f"DOC txt cosine (batched, left pad): mean {cb.mean():.4f} min {cb.min():.4f}")
    # the same 20 with the query instruction, to show the prefix matters (should be lower)
    qi = enc.encode_batch(texts[:5], instruction=True)
    print("with instruction on doc text (first 5):", np.round(cos_rows(qi, stored[:5]), 4))

    # 2. image side ------------------------------------------------------------------------------------------
    from PIL import Image
    imgs_pick = [ia[i] for i in rng.choice(len(ia), N, replace=False)]
    files = dict(zip(cat.asin, cat.image_file))
    ienc = ImageEncoder(threads=8)
    vecs = []
    for a in imgs_pick:
        im = Image.open(ROOT / "data" / "images" / "384" / files[a])
        vecs.append(ienc.encode_image(im))
    ci = cos_rows(np.stack(vecs), vi[[ia.index(a) for a in imgs_pick]])
    print(f"IMG cosine to stored: mean {ci.mean():.4f} min {ci.min():.4f} max {ci.max():.4f}")

    # 3. retrieval sanity ------------------------------------------------------------------------------------
    tenc = TextEncoder(threads=8)
    for q in ["black running shoes for men", "money education books", "16gb ram i5 laptop", "sugar free biscuits"]:
        s = vt @ tenc.encode(q)
        top = np.argsort(-s)[:5]
        print(f"\nTXT '{q}'")
        for j in top:
            print(f"  {s[j]:.3f}  {titles[ta[j]][:100]}")
    itenc = ImageTextEncoder(threads=8)
    for q in ["floral red dress", "blue jeans"]:
        s = vi @ itenc.encode(q)
        top = np.argsort(-s)[:5]
        print(f"\nIMG '{q}'")
        for j in top:
            print(f"  {s[j]:.3f}  {titles[ia[j]][:100]}")


if __name__ == "__main__":
    main()
