"""Step 3.8: write the enriched catalog.parquet from every Phase 3 output (the manifest is s38_manifest.py).

Usage: python -I -X utf8 s38_catalog.py <catalog dir>

Reads from <catalog dir>: catalog_base, scores, attrs_rules, group_fixes (step 3.1b), and, when present,
attrs_vision (3.4), text_tags (3.5), descriptions and review_summaries (3.6), kw_text, vec_txt / vec_img asin lists
and group_fixes_knn (3.7). A missing optional input is named in the report and its columns stay empty, so this can
run at any point to see how complete the catalog is.

How fields are chosen, where two sources exist:
- group: the title-rule fix (s31b) applies; a neighbour flag (3.7) applies only when 9 or 10 of the 10 nearest text
  neighbours agree, or when it names the same group as the title rule. `category_source` records which. The image
  role follows the group.
- brand: the rule brand; when it is empty or only a first-word guess, a single logo the vision model read that also
  appears in the title, then a single logo alone. `brand_source` records which.
- colours: the vision colours, else the rule colours (vision reads the product, the title often lists every colour
  on offer). `color_family` follows.
- caption: the vision caption, else the text caption written for minimal products.
- description: books keep the real one (`text_source` amazon_reviews_2023); others get the generated one only if
  it passed the faithfulness check, else none (`text_source` generated or none).
- diet (grocery): claims read with fixed word rules (veg, vegan, sugar-free, gluten-free, organic, keto, jain, high
  protein, no added sugar; a headline protein amount of 10 to 99 g counts as high protein) from the title and,
  when pack_read.parquet exists, from the words printed on the pack. The pack's veg symbol adds veg (green) or
  non-veg (brown); a non-veg word in the title wins over a green symbol. From the model's own list of printed
  claims only vegan, gluten-free, keto and sugar-free are taken: in the pilot those were never wrong, while its
  organic, high-protein and sugar claims often were. `diet_source` says whether the pack added anything.
  `veg_mark` is the veg or non-veg part of the claims; `genre` is a book's shelf (category_l2). Both are fields
  the category profiles name.
"""
import sys, os, json, re
from collections import Counter

import numpy as np
import pandas as pd

cat_dir = sys.argv[1]
p = lambda name: os.path.join(cat_dir, name)
opt = lambda name: pd.read_parquet(p(name)) if os.path.exists(p(name)) else None
missing = []

cat = pd.read_parquet(p("catalog_base.parquet"))
cat = cat.merge(pd.read_parquet(p("scores.parquet")), on="asin", how="left")
cat = cat.merge(pd.read_parquet(p("attrs_rules.parquet")), on="asin", how="left")
for name in ("attrs_vision.parquet", "text_tags.parquet", "kw_text.parquet"):
    extra = opt(name)
    if extra is None:
        missing.append(name)
    else:
        cat = cat.merge(extra, on="asin", how="left")
desc, summ = opt("descriptions.parquet"), opt("review_summaries.parquet")
summ = summ if summ is not None and len(summ) else None  # an empty file (no reviews merged yet) counts as missing
missing += [n for n, d in (("descriptions.parquet", desc), ("review_summaries.parquet", summ)) if d is None]


def lst(v):
    return [str(x) for x in v] if v is not None and not isinstance(v, (str, float)) else []


def txt(v):
    return v.strip() if isinstance(v, str) else ""


# ---------- group fixes ----------
role_of = cat.groupby("category_l1").image_role.agg(lambda s: s.mode()[0]).to_dict()
cat["category_source"] = "source"
rule_fix = opt("group_fixes.parquet")
knn = opt("group_fixes_knn.parquet")
if knn is None:
    missing.append("group_fixes_knn.parquet")
moves = {}
if rule_fix is not None:
    moves.update({a: (g, "title_rule") for a, g in zip(rule_fix.asin, rule_fix.suggested_group)})
if knn is not None:
    for r in knn.itertuples():
        if r.neighbours_agreeing >= 9 or moves.get(r.asin, (None,))[0] == r.suggested_group:
            moves[r.asin] = (r.suggested_group, "title_rule+neighbours" if r.asin in moves else "neighbours")
fix = cat.asin.map(lambda a: moves.get(a, (None, None)))
moved = fix.map(lambda t: t[0] is not None) & (cat.category_l1 != "books")
cat.loc[moved, "category_l1_before"] = cat.loc[moved, "category_l1"]
cat.loc[moved, "category_l1"] = fix[moved].map(lambda t: t[0])
cat.loc[moved, "category_source"] = fix[moved].map(lambda t: t[1])
cat.loc[moved, "image_role"] = cat.loc[moved, "category_l1"].map(role_of)

# ---------- brand ----------
# A logo the vision model read is only trusted when it is already a brand the rules know from other titles: on G5,
# unchecked logos gave misreads ("Nswmn", "A", "Kenneth") and words ("Ladies"). It must also sit in the title head,
# before "for" or "compatible", so a screen guard "for Vivo" does not become a Vivo product.
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
KNOWN = {norm(b) for b, s in zip(cat.brand.fillna(""), cat.brand_source.fillna("")) if s == "lexicon" and len(norm(b)) >= 3}


def pick_brand(r):
    brand, src = txt(r.brand), txt(r.brand_source)
    logos = [l for l in lst(getattr(r, "v_logo_brands", None)) if norm(l) in KNOWN]
    if brand and src != "first_word":
        return brand, src
    title = re.split(r"\b(?:for|compatible|suitable)\b", txt(r.title).lower(), maxsplit=1)[0]
    in_title = [l for l in logos if re.search(rf"\b{re.escape(l.lower())}\b", title)]
    if len(in_title) == 1:
        return in_title[0].title() if in_title[0].islower() else in_title[0], "logo_in_title"
    if brand:
        return brand, src
    if len(logos) == 1:
        return logos[0].title(), "logo"
    return None, None


b = cat.apply(pick_brand, axis=1, result_type="expand")
cat["brand"], cat["brand_source"] = b[0], b[1]
# the logo filter ("Nike print") keeps the same trusted logos: a known brand, or a word the title itself contains
if "v_logo_brands" in cat:
    cat["v_logo_brands"] = [[l for l in lst(ls) if norm(l) in KNOWN or (len(norm(l)) >= 3 and norm(l) in norm(txt(t)))]
                            for ls, t in zip(cat.v_logo_brands, cat.title)]

# ---------- colours, caption ----------
FAMILY = {"navy": "blue", "sky blue": "blue", "maroon": "red", "cream": "white", "olive": "green", "teal": "green",
          "lavender": "purple", "tan": "brown", "beige": "brown", "peach": "orange", "silver": "grey"}
vis_col = cat["v_colors"].map(lst) if "v_colors" in cat else pd.Series([[]] * len(cat))
cat["colors_source"] = np.where(vis_col.map(len) > 0, "vision", np.where(cat["colors"].map(lst).map(len) > 0, "rules", None))
cat["colors"] = [v if v else lst(r) for v, r in zip(vis_col, cat["colors"])]
cat["color_family"] = cat["colors"].map(lambda cs: list(dict.fromkeys(FAMILY.get(c, c) for c in cs)))
vc = cat["v_caption"].map(txt) if "v_caption" in cat else pd.Series([""] * len(cat))
tc = cat["text_caption"].map(txt) if "text_caption" in cat else pd.Series([""] * len(cat))
cat["caption"] = np.where(vc != "", vc, tc)

# ---------- description, review summary ----------
books = cat.category_l1_before.fillna(cat.category_l1).eq("books") if "category_l1_before" in cat else cat.category_l1.eq("books")
cat["description"] = np.where(books, cat["description"], None)
cat["text_source"] = np.where(books, "amazon_reviews_2023", "none")
if desc is not None:
    good = desc[desc.faithful].set_index("asin").description
    has = ~books & cat.asin.isin(good.index)
    cat.loc[has, "description"] = cat.loc[has, "asin"].map(good)
    cat.loc[has, "text_source"] = "generated"
if summ is not None:
    s = summ.set_index("asin")
    cat["review_summary"] = cat.asin.map(lambda a: json.dumps({
        "pros": list(s.at[a, "pros"]), "cons": list(s.at[a, "cons"]), "aspects": json.loads(s.at[a, "aspects"]),
        "best_for": list(s.at[a, "best_for"]), "review_count_used": int(s.at[a, "review_count_used"])})
        if a in s.index else None)
else:
    cat["review_summary"] = None

# ---------- diet ----------
DIET = [("vegan", r"\bvegan\b"), ("sugar-free", r"\bsugar[\s-]?free\b|\bzero sugar\b"),
        ("no added sugar", r"\bno added sugar\b"), ("gluten-free", r"\bgluten[\s-]?free\b"),
        ("organic", r"\borganic\b"), ("keto", r"\bketo\b"), ("jain", r"\bjain\b"),
        ("high protein", r"\bhigh[\s-]?protein\b|\bprotein[\s-]?rich\b"), ("non-veg", r"\bnon[\s-]?veg\w*\b|\bchicken\b|\bmutton\b|\bfish\b|\begg\b"),
        ("veg", r"\b(?<!non[\s-])veg(?:etarian)?\b|\b100% veg\b|\bplant[\s-]?based\b")]


PROTEIN_G = r"\b[1-9]\d\s?g(?:m|ms)?\s+(?:of\s+)?protein\b"


def claims(t):
    t = txt(t).lower()
    found = {name for name, rx in DIET if re.search(rx, t)}
    if re.search(PROTEIN_G, t):
        found.add("high protein")
    return found


PACK_SAFE = {"vegan", "gluten-free", "keto", "sugar-free"}
pack = opt("pack_read.parquet")
if pack is None:
    missing.append("pack_read.parquet")
    pack_of = {}
else:
    pack_of = {r.asin: r for r in pack.itertuples(index=False) if r.pack_ok}


def diet_of(r):
    if r.category_l1 != "grocery":
        return [], None
    title = claims(r.title)
    found = set(title)
    pk = pack_of.get(r.asin)
    if pk is not None:
        found |= claims(pk.pack_text)
        found |= claims(" ".join(pk.printed_claims)) & PACK_SAFE
        if pk.veg_symbol == "brown":
            found.add("non-veg")
        elif pk.veg_symbol == "green" and "non-veg" not in title:
            found.add("veg")
            found.discard("non-veg")
    if "non-veg" in found:
        found -= {"veg", "vegan"}
    order = [name for name, _ in DIET]
    return sorted(found, key=order.index), ("title+pack" if found - title else "title" if found else None)


_d = cat.apply(diet_of, axis=1)
cat["diet"] = _d.map(lambda x: x[0])
cat["diet_source"] = _d.map(lambda x: x[1])
# the profiles' veg_mark (the green or red dot) is the veg / non-veg part of the claims; books' genre is the shelf
cat["veg_mark"] = cat.diet.map(lambda d: "non-veg" if "non-veg" in d else "veg" if {"veg", "vegan"} & set(d) else None)
cat["genre"] = np.where(cat.category_l1 == "books", cat.category_l2, None)

# ---------- vector flags ----------
for part in ("txt", "img"):
    f = p(f"vec_{part}_asins.json")
    cat[f"has_vec_{part}"] = cat.asin.isin(set(json.load(open(f)))) if os.path.exists(f) else False
    if not os.path.exists(f):
        missing.append(f"vec_{part}_asins.json")

drop = [c for c in ("v_colors", "v_caption", "text_caption", "attr_count", "brand_guess", "vision_role", "text_role")
        if c in cat]
cat = cat.drop(columns=drop).rename(columns={"quality": "quality_score"})
for c in ("v_logo_brands", "v_style", "v_occasion"):
    if c in cat:
        cat = cat.rename(columns={c: c[2:]})
for c in ("v_pattern", "v_image_text", "v_graphic", "v_form"):
    if c in cat:
        cat = cat.rename(columns={c: c[2:]})
out = p("catalog.parquet")
cat.to_parquet(out, index=False)

# ---------- report and manifest ----------
filled = lambda c: int(cat[c].map(lambda v: bool(lst(v)) if not isinstance(v, str) else bool(v.strip())).sum()) if c in cat else 0
report = {"products": len(cat), "columns": len(cat.columns), "missing_inputs": missing,
          "moved_group": int(moved.sum()), "moved_by": dict(Counter(cat.category_source[moved])),
          "filled": {c: filled(c) for c in ("brand", "colors", "pattern", "logo_brands", "caption", "description",
                                             "topics", "best_for", "audience", "review_summary", "diet", "kw_text")},
          "brand_source": dict(Counter(cat.brand_source.fillna("none"))),
          "colors_source": dict(Counter(cat.colors_source.fillna("none"))),
          "diet_source": dict(Counter(cat.diet_source.fillna("none"))),
          "text_source": dict(Counter(cat.text_source)),
          "vectors": {"txt": int(cat.has_vec_txt.sum()), "img": int(cat.has_vec_img.sum())}}
with open(p("catalog_report.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1)

print(json.dumps(report, indent=1))
