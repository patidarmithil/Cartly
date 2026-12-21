"""G1, the hand-written test set (Phase 5, step 5.3; docs/09 "Test sets", docs/11 for the cases).

    python -I -X utf8 eval/g1.py [--profile full] [--show 20]

The source is hand-written YAML in eval/g1/*.yaml (committed). This script checks it and writes
data/eval/g1/g1.jsonl plus data/eval/g1/report.json. G1 is the judge for Laya and retrieval and is **never
used for training**: nothing under scripts/ reads it, and the build fails if a G1 message also appears in
data/laya/.

One entry per turn, flow-style YAML. Laya labels (the eight questions of backend/app/understand/questions.py):

    q      the shopper's message, exactly as typed
    lang   en (default) or hi (Hinglish)
    case   the docs/11 case it covers (free text, used for the coverage count)
    ctx    the screen when the message is sent: has_results, last_query, focus_product, has_image, last_intent
    i      intent
    r      reference            (default none)
    b      brand_role           (default no_brand)
    v      visual_intent 0/1    (default 0)
    x      needs_explanation 0/1 (default 0)
    bs     budget_strictness 0-3 (default 0)
    s      specificity 0-3      (new_search and refine only; refine counts the last query's details too)
    c      category_l1, or unclear

Retrieval relevance (`rel`, only on turns that run a search). A product is relevant when it meets every hard
key; it is fully relevant (grade 2) when it meets the soft ones too. Keys:

    g        groups it may sit in (list)            t      title regexes, every one must match (list)
    tn       title regexes, none may match (list)   max / min   price in ₹ (no price fails)
    color    any of these colour families           gender  men / women / kids (unisex passes men and women)
    brand    any of these brand keys                logo   any of these logo brands
    diet     every one of these diet claims         material / material_not   any of / none of
    occasion any of these                           pattern  any of these
    author   any of these author keys (substring)   topics  regex over topics, genre and audience
    soft     the keys above that are soft (grade 2 only)

`absent: 1` marks a request the catalog cannot meet: a product the 2023 catalog does not have ("iphone 17"),
or a constraint no product carries (a rupee budget on books, which almost never have one). `rel` then
describes the nearest fair answer, and `note` says why. `eye: 1` is set by this script on 50 searches spread over the groups, for the by-eye check of
the top 10.
"""

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from backend.app.understand.questions import GROUPS, QUESTIONS  # noqa: E402

SRC = ROOT / "eval" / "g1"
OUT = ROOT / "data" / "eval" / "g1"
LAYA = ROOT / "data" / "laya"

INTENTS = list(QUESTIONS["intent"]["criteria"])
REFS = list(QUESTIONS["reference"]["criteria"])
ROLES = list(QUESTIONS["brand_role"]["criteria"])
SEARCHING = {"new_search", "refine", "similar_to"}
CTX_KEYS = {"has_results", "last_query", "focus_product", "has_image", "last_intent"}
REL_KEYS = {"g", "t", "tn", "max", "min", "color", "gender", "brand", "logo", "diet", "material", "material_not",
            "occasion", "pattern", "author", "topics", "soft"}
ENTRY_KEYS = {"q", "lang", "case", "ctx", "i", "r", "b", "v", "x", "bs", "s", "c", "rel", "absent", "note"}
EYE_N = 50


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w₹ ]+", " ", s.lower())).strip()


def _lst(v):
    if v is None:
        return []
    if hasattr(v, "tolist"):
        v = v.tolist()
    return list(v) if isinstance(v, (list, tuple)) else [v]


def key_ok(key: str, want, p: dict) -> bool:
    """One relevance key against a product payload (Qdrant payload or a catalog row with the same keys)."""
    if key == "g":
        return p.get("category_l1") in want
    if key == "t":
        title = (p.get("title") or "").lower()
        return all(re.search(rx, title) for rx in want)
    if key == "tn":
        title = (p.get("title") or "").lower()
        return not any(re.search(rx, title) for rx in want)
    if key in ("max", "min"):
        price = p.get("price_inr")
        if price is None or price != price:
            return False
        return price <= want if key == "max" else price >= want
    if key == "color":
        return bool(set(want) & set(_lst(p.get("color_family"))))
    if key == "gender":
        g = p.get("gender")
        return g == want or (g == "unisex" and want in ("men", "women"))
    if key == "brand":
        return (p.get("brand_key") or "") in want
    if key == "logo":
        return bool(set(want) & {x.lower() for x in _lst(p.get("logo_brands"))})
    if key == "diet":
        return set(want) <= set(_lst(p.get("diet")))
    if key == "material":
        return bool(set(want) & set(_lst(p.get("material"))))
    if key == "material_not":
        return not set(want) & set(_lst(p.get("material")))
    if key == "occasion":
        return bool(set(want) & set(_lst(p.get("occasion"))))
    if key == "pattern":
        return p.get("pattern") in want
    if key == "author":
        a = p.get("author_key") or ""
        return any(w in a for w in want)
    if key == "topics":
        text = " | ".join(_lst(p.get("topics")) + _lst(p.get("genre")) + [p.get("audience") or ""]).lower()
        return bool(re.search(want, text))
    raise KeyError(key)


def grade(p: dict, rel: dict) -> int:
    """0 not relevant, 1 meets the hard keys, 2 meets the soft keys too."""
    soft = set(rel.get("soft") or [])
    keys = [k for k in rel if k != "soft"]
    if not all(key_ok(k, rel[k], p) for k in keys if k not in soft):
        return 0
    return 2 if all(key_ok(k, rel[k], p) for k in keys if k in soft) else 1


def hard_ok(p: dict, rel: dict) -> bool:
    return grade(p, rel) > 0


# ---------------------------------------------------------------- loading and checks

def load_source() -> list[dict]:
    rows = []
    for path in sorted(SRC.glob("*.yaml")):
        part = path.stem
        for n, e in enumerate(yaml.safe_load(path.read_text(encoding="utf-8")) or []):
            e = dict(e)
            e["_where"] = f"{path.name}#{n + 1}"
            e["_part"] = part
            rows.append(e)
    return rows


def check(e: dict) -> list[str]:
    errs = []
    bad = set(e) - ENTRY_KEYS - {"_where", "_part"}
    if bad:
        errs.append(f"unknown keys {sorted(bad)}")
    if not isinstance(e.get("q"), str) or not e["q"].strip():
        errs.append("no message")
    if e.get("lang", "en") not in ("en", "hi"):
        errs.append("lang")
    if e.get("i") not in INTENTS:
        errs.append(f"intent {e.get('i')}")
    if e.get("r", "none") not in REFS:
        errs.append(f"reference {e.get('r')}")
    if e.get("b", "no_brand") not in ROLES:
        errs.append(f"brand_role {e.get('b')}")
    for k in ("v", "x"):
        if e.get(k, 0) not in (0, 1):
            errs.append(k)
    if e.get("bs", 0) not in (0, 1, 2, 3):
        errs.append("bs")
    if e.get("i") in ("new_search", "refine"):
        if e.get("s") not in (0, 1, 2, 3):
            errs.append("specificity missing")
    elif "s" in e:
        errs.append("specificity only on new_search and refine")
    if e.get("c") not in GROUPS + ["unclear"]:
        errs.append(f"category {e.get('c')}")
    ctx = e.get("ctx") or {}
    if set(ctx) - CTX_KEYS:
        errs.append(f"ctx keys {sorted(set(ctx) - CTX_KEYS)}")
    if e.get("r") in ("last_results", "one_shown_product") and not (ctx.get("has_results") or ctx.get("focus_product")):
        errs.append("points at the screen but ctx shows nothing")
    if e.get("r") == "uploaded_image" and not ctx.get("has_image"):
        errs.append("uploaded_image without ctx.has_image")
    if e.get("i") in ("refine", "sort_or_page") and not ctx.get("has_results"):
        errs.append("refine or sort without results on screen")
    rel = e.get("rel")
    if rel is not None:
        if set(rel) - REL_KEYS:
            errs.append(f"rel keys {sorted(set(rel) - REL_KEYS)}")
        if not rel.get("g") or set(rel["g"]) - set(GROUPS):
            errs.append(f"rel.g {rel.get('g')}")
        if set(rel.get("soft") or []) - set(rel):
            errs.append("rel.soft names a key not in rel")
        for rx in (rel.get("t") or []) + (rel.get("tn") or []):
            try:
                re.compile(rx)
            except re.error:
                errs.append(f"bad regex {rx}")
        if e.get("i") not in SEARCHING:
            errs.append("rel on a turn that does not search")
    elif e.get("i") in ("new_search", "refine") and e.get("c") != "unclear":
        errs.append("search turn without rel")
    return errs


def to_row(e: dict, idx: int) -> dict:
    expected = {
        "intent": e["i"], "reference": e.get("r", "none"), "brand_role": e.get("b", "no_brand"),
        "visual_intent": bool(e.get("v", 0)), "needs_explanation": bool(e.get("x", 0)),
        "budget_strictness": e.get("bs", 0), "category_l1": e["c"],
    }
    if "s" in e:
        expected["specificity"] = e["s"]
    row = {"id": f"g1-{idx:03d}", "part": e["_part"], "lang": e.get("lang", "en"), "case": e.get("case", ""),
           "message": e["q"].strip(), "context": e.get("ctx") or {}, "expected": expected}
    if e.get("rel") is not None:
        row["rel"] = e["rel"]
    if e.get("absent"):
        row["absent"] = True
    if e.get("note"):
        row["note"] = e["note"]
    return row


def catalog_rows(profile: str) -> list[dict]:
    import pandas as pd
    from backend.app import config
    path = config.data_dir(profile) / "catalog.parquet"
    cols = ["asin", "title", "category_l1", "price_inr", "color_family", "gender", "brand", "author", "logo_brands",
            "diet", "material", "occasion", "pattern", "topics", "genre", "audience"]
    df = pd.read_parquet(path, columns=cols)
    df["brand_key"] = df["brand"].fillna("").str.strip().str.lower()
    df["author_key"] = df["author"].fillna("").str.strip().str.lower()
    return df.to_dict("records")


def training_messages() -> set[str]:
    out = set()
    for path in LAYA.glob("*.jsonl"):
        with path.open(encoding="utf-8") as f:
            for line in f:
                out.add(norm(json.loads(line)["state"]["message"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    ap.add_argument("--show", type=int, default=20)
    ap.add_argument("--no-catalog", action="store_true", help="skip the catalog match counts")
    args = ap.parse_args()

    src = load_source()
    errors = [(e["_where"], e.get("q"), m) for e in src for m in check(e)]
    seen = collections.Counter(norm(e["q"]) for e in src if isinstance(e.get("q"), str))
    errors += [("-", q, "duplicate message") for q, n in seen.items() if n > 1]
    train = training_messages()
    overlap = [e["q"] for e in src if isinstance(e.get("q"), str) and norm(e["q"]) in train]
    errors += [("-", q, "also in data/laya (training data)") for q in overlap]
    if errors:
        for where, q, m in errors:
            print(f"ERROR {where}: {m} :: {q}")
        sys.exit(1)

    rows = [to_row(e, i + 1) for i, e in enumerate(src)]

    if not args.no_catalog:
        cat = catalog_rows(args.profile)
        thin = []
        for r in rows:
            if "rel" not in r:
                continue
            g = [grade(p, r["rel"]) for p in cat]
            r["catalog_matches"] = {"hard": sum(x > 0 for x in g), "full": sum(x == 2 for x in g)}
            need = 1 if r["expected"].get("specificity") == 3 else 3  # a known item may have one listing
            if r["catalog_matches"]["hard"] < need and not r.get("absent"):
                thin.append(r)
        for r in thin[:args.show]:
            print(f"THIN {r['id']} {r['catalog_matches']} :: {r['message']} :: {r['rel']}")
        print(f"{len(thin)} searches have too few relevant products in the catalog (3, or 1 for a known item)")

    # 50 searches for the by-eye check, spread over groups
    rng = random.Random(53)
    by_group = collections.defaultdict(list)
    for r in rows:
        if "rel" in r:
            by_group[r["expected"]["category_l1"]].append(r)
    picked, groups = [], sorted(by_group)
    for grp in groups:
        rng.shuffle(by_group[grp])
    while len(picked) < EYE_N and any(by_group.values()):
        for grp in groups:
            if by_group[grp] and len(picked) < EYE_N:
                picked.append(by_group[grp].pop())
    for r in picked:
        r["eye"] = True

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "g1.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ex = [r["expected"] for r in rows]
    report = {
        "rows": len(rows),
        "lang": dict(collections.Counter(r["lang"] for r in rows)),
        "intent": dict(collections.Counter(x["intent"] for x in ex).most_common()),
        "reference": dict(collections.Counter(x["reference"] for x in ex).most_common()),
        "brand_role": dict(collections.Counter(x["brand_role"] for x in ex).most_common()),
        "category_l1": dict(collections.Counter(x["category_l1"] for x in ex).most_common()),
        "budget_strictness": dict(sorted(collections.Counter(x["budget_strictness"] for x in ex).items())),
        "specificity": dict(sorted(collections.Counter(x.get("specificity") for x in ex
                                                       if "specificity" in x).items())),
        "visual_intent": sum(x["visual_intent"] for x in ex),
        "needs_explanation": sum(x["needs_explanation"] for x in ex),
        "with_context": sum(bool(r["context"]) for r in rows),
        "searches_with_rel": sum("rel" in r for r in rows),
        "rel_groups": dict(collections.Counter(g for r in rows if "rel" in r for g in r["rel"]["g"][:1]).most_common()),
        "cases": dict(collections.Counter(r["case"] for r in rows).most_common()),
        "eye": len(picked),
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in report.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
