"""Build the catalog half of the rule parser's lexicon (Phase 5, step 5.1).

    python -I -X utf8 scripts/understand/build_lexicon.py [--profile full|lite|both]

Reads <data_dir>/catalog.parquet and writes <data_dir>/lexicon.json:

  types     product-type phrase -> [[group, share], ...]: which groups a word like "kurta" or "charger" names,
            counted from attrs.type, plus the title-rule type lists of scripts/catalog/s31_rules.py
  brands    brand key (normalised) -> [brand_key as stored, products, [top groups], weak]
  authors   author key -> [author_key as stored, books]
  vehicles  fits_vehicle values from the catalog, normalised
  price     group -> [p02, p50, p98] of price_inr, for deciding whether a bare number is a budget
  gender    group -> share of products with a gender tag; a gender filter is only hard where most are tagged

A brand that is also an everyday word is dropped unless it is a known brand: a one-word brand is kept only when
at least half of the titles containing that word are that brand's own products, and never when the word is in
the hand lexicon (config/lexicon.yaml) as a colour, type, material or other value. A kept one-word brand is
marked weak when the word is common in the generated product descriptions outside that brand's own products
("just", "nature", "arrow"): the parser then uses it as a ranking boost, never as a filter.
"""

import argparse
import ast
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app import config  # noqa: E402
from backend.app.understand.text import key, tokens  # noqa: E402


def _s31_tables() -> tuple[list, dict]:
    """KNOWN_BRANDS and TYPES from s31_rules.py, read without importing it (the script runs on import)."""
    tree = ast.parse((ROOT / "scripts" / "catalog" / "s31_rules.py").read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)                 and node.targets[0].id in ("KNOWN_BRANDS", "TYPES"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found["KNOWN_BRANDS"], found["TYPES"]


KNOWN_BRANDS, TYPES = _s31_tables()

JUNK_BRANDS = {"generic", "unknown", "na", "n a", "none", "others", "other", "no brand", "unbranded", "brand",
               "amazon brand", "local", "imported", "original", "new", "assorted", "multi", "pack"}
JUNK_AUTHORS = {"anonymous", "various", "various authors", "na", "unknown", "editorial board", "experts"}
NOT_VEHICLE = {"universal", "car", "cars", "bike", "bikes", "scooter", "all cars", "all bikes", "suv", "sedan",
               "hatchback", "motorcycle", "all", "most cars", "car seat"}
MIN_TYPE_SHARE = 0.02
ONE_WORD_BRAND_SHARE = 0.5


def hand_words(lex: dict) -> set[str]:
    """Every phrase the hand lexicon gives a meaning to, so the brand list cannot take it over."""
    out = set()

    def add(x):
        if isinstance(x, str):
            out.add(key(x))
        elif isinstance(x, list):
            for y in x:
                add(y)
        elif isinstance(x, dict):
            for k, v in x.items():
                out.add(key(str(k)))
                add(v)

    for sec in ("colours", "category_terms", "group_terms", "gender", "relations", "patterns", "materials",
                "occasions", "diet", "sizes", "age_bands", "filler", "sort", "features", "resolutions",
                "book_languages", "book_formats", "platforms", "not_price_units", "multipliers", "currency"):
        add(lex.get(sec))
    for ws in TYPES.values():
        add(ws)
    out.discard("")
    return out


def build(profile: str) -> dict:
    t0 = time.time()
    ddir = config.data_dir(profile)
    lex = yaml.safe_load(open(config.CONFIG_DIR / "lexicon.yaml", encoding="utf-8"))
    cols = ["title", "brand", "author", "category_l1", "attrs", "price_inr", "description", "gender"]
    df = pd.read_parquet(ddir / "catalog.parquet", columns=cols)
    attrs = [json.loads(a) if isinstance(a, str) else (a or {}) for a in df["attrs"]]
    groups = df["category_l1"].tolist()

    # ---- types
    tcount: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for g, a in zip(groups, attrs):
        t = a.get("type")
        if isinstance(t, str) and t.strip():
            tcount[key(t)][g] += 1
    types = {}
    for k, c in tcount.items():
        n = sum(c.values())
        if n >= 3:
            types[k] = [[g, round(v / n, 3)] for g, v in c.most_common() if v / n >= MIN_TYPE_SHARE]
    for g, ws in TYPES.items():       # title-rule type words the catalog rarely sets as attrs.type
        for w in ws:
            types.setdefault(key(w), [[g, 1.0]])

    # ---- brands
    known = {key(b): b for b in KNOWN_BRANDS}
    blocked = hand_words(lex)
    title_toks = [tokens(t) for t in df["title"].fillna("")]
    df_one = collections.Counter(w for tt in title_toks for w in set(tt))
    bcount: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    bstored = {}
    for b, g in zip(df["brand"], groups):
        if isinstance(b, str) and b.strip():
            k = key(b)
            bcount[k][g] += 1
            bstored.setdefault(k, b.strip().lower())
    multi = {k for k in bcount if " " in k}
    df_multi = collections.Counter()
    for tt in title_toks:
        seen = set()
        for n in (2, 3, 4):
            for i in range(len(tt) - n + 1):
                p = " ".join(tt[i:i + n])
                if p in multi:
                    seen.add(p)
        df_multi.update(seen)
    one_word = {k for k in bcount if " " not in k}
    df_desc = collections.Counter(w for d in df["description"].fillna("") for w in set(tokens(d)) if w in one_word)
    brands, dropped = {}, collections.Counter()
    for k, c in bcount.items():
        n = sum(c.values())
        why = None
        if k in known:
            pass
        elif k in JUNK_BRANDS or not any(ch.isalpha() for ch in k):
            why = "junk"
        elif k in blocked:
            why = "hand_word"
        elif " " not in k and len(k) < 3:
            why = "short"
        elif " " not in k and n / max(df_one.get(k, 0), 1) < ONE_WORD_BRAND_SHARE:
            why = "common_word"
        elif " " in k and all(w in blocked for w in k.split()):
            why = "hand_words"
        elif " " in k and n / max(df_multi.get(k, 0), 1) < ONE_WORD_BRAND_SHARE / 2:
            why = "common_phrase"
        if why:
            dropped[why] += 1
            continue
        weak = k not in known and " " not in k and n / max(df_desc.get(k, 0), 1) < ONE_WORD_BRAND_SHARE
        brands[k] = [bstored[k], n, [g for g, _ in c.most_common(3)], weak]
    for k in list(brands):           # "house & shields" is typed "house and shields"; "u s polo" as "us polo"
        for alias in {k.replace(" & ", " and "), k.replace(" and ", " & "),
                      " ".join(w for w in k.split() if len(w) > 1) if len(k.split()) > 2 else k}:
            if alias != k and alias and alias not in brands and alias not in blocked:
                brands[alias] = brands[k]
    for k, b in known.items():       # a known brand absent from this catalog still parses
        brands.setdefault(k, [b.lower(), 0, [], False])

    # ---- authors
    acount = collections.Counter(a.strip() for a in df["author"] if isinstance(a, str) and a.strip())
    authors = {}
    for a, n in acount.items():
        k = key(a)
        if k and k not in JUNK_AUTHORS and (" " in k or n >= 2) and k not in blocked:
            authors[k] = [a.lower(), n]

    # ---- vehicles
    vehicles = sorted({key(str(a["fits_vehicle"])) for a in attrs if a.get("fits_vehicle")}
                      - NOT_VEHICLE - {""})
    vehicles = [v for v in vehicles if len(v) >= 3 and len(v.split()) <= 5]

    # ---- price bands
    price = {}
    for g, s in df.groupby("category_l1")["price_inr"]:
        s = s.dropna()
        if len(s):
            price[g] = [float(np.percentile(s, q)) for q in (2, 50, 98)]

    gender = {g: round(float(s.notna().mean()), 3) for g, s in df.groupby("category_l1")["gender"]}

    out = {"version": 1, "profile": profile, "rows": len(df), "types": types, "brands": brands,
           "authors": authors, "vehicles": vehicles, "price": price, "gender": gender}
    path = ddir / "lexicon.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"[{profile}] {len(df):,} rows -> {path.relative_to(ROOT)}: {len(types):,} types, {len(brands):,} brands "
          f"({sum(v[3] for v in brands.values()):,} weak; dropped {dict(dropped)}), {len(authors):,} authors, {len(vehicles)} vehicles, "
          f"{path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["full", "lite", "both"], default="both")
    a = ap.parse_args()
    for p in (["full", "lite"] if a.profile == "both" else [a.profile]):
        build(p)


if __name__ == "__main__":
    main()
