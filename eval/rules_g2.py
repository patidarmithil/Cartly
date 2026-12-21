"""Score the rule parser (Phase 5, step 5.1) on G2: category, brand, colour, gender and budget, plus timing.

    python -X utf8 eval/rules_g2.py [--profile full] [--show 15]

G2 (data/eval/g2/g2.jsonl) gives each query's source group and the constraints the query states (brand_key,
color_family, gender, max_inr). Writes data/eval/rules_g2.json. No Qdrant needed.

Category: "found" is the share of queries where the parser named a group; "right" is the share of those where
its first group is the source group; "in groups" counts the source group anywhere in the parser's list, which
is what the category filter uses. For brand, colour, gender and budget, recall is over queries that state the
constraint and precision over queries where the parser produced one.
"""

import argparse
import collections
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full")
    ap.add_argument("--show", type=int, default=15, help="print this many misses per check")
    a = ap.parse_args()
    os.environ["CARTLY_PROFILE"] = a.profile
    from backend.app.understand import lexicon
    from backend.app.understand.rules import parse

    t0 = time.perf_counter()
    lexicon.load(a.profile)
    load_s = time.perf_counter() - t0
    rows = [json.loads(x) for x in open(ROOT / "data/eval/g2/g2.jsonl", encoding="utf-8")]
    parse("warm up")

    c = collections.Counter()
    by_group = collections.defaultdict(collections.Counter)
    misses = collections.defaultdict(list)
    ms = []
    for r in rows:
        p = parse(r["query"], a.profile)
        ms.append(p.ms)
        cons, g = r["constraints"], r["category_l1"]
        grp = by_group[g]
        grp["n"] += 1
        # category
        if p.group:
            c["cat_found"] += 1
            grp["found"] += 1
            if p.group == g:
                c["cat_right"] += 1
                grp["right"] += 1
            else:
                misses["category"].append((r["query"], g, p.groups))
            if g in p.groups:
                c["cat_in"] += 1
        elif p.group_hint:
            c["hint"] += 1
            c["hint_right"] += p.group_hint == g
        # brand
        makers = set(p.brands)
        anyb = makers | set(p.brands_soft) | set(p.brands_compared) | set(p.logo_brands)
        want = str(cons.get("brand_key") or "").lower() or None
        if want:
            c["brand_n"] += 1
            c["brand_rec_any"] += want in anyb
            c["brand_rec_hard"] += want in makers
            if want not in anyb:
                misses["brand"].append((r["query"], want, sorted(anyb)))
        if makers:
            c["brand_out"] += 1
            ok = want in makers and len(makers) == 1
            c["brand_prec"] += ok
            if not ok:
                misses["brand_fp"].append((r["query"], want, sorted(makers)))
        # colour family
        wc = set(cons.get("color_family") or [])
        pc = set(p.colour_families)
        if wc:
            c["col_n"] += 1
            c["col_rec"] += wc <= pc
            if not wc <= pc:
                misses["colour"].append((r["query"], sorted(wc), sorted(pc)))
        if pc:
            c["col_out"] += 1
            c["col_prec"] += pc <= wc if wc else 0
            if not wc or not pc <= wc:
                misses["colour_fp"].append((r["query"], sorted(wc), sorted(pc)))
        # gender
        wg = cons.get("gender")
        if wg:
            c["gen_n"] += 1
            c["gen_rec"] += p.gender == wg
            if p.gender != wg:
                misses["gender"].append((r["query"], wg, p.gender))
        if p.gender:
            c["gen_out"] += 1
            c["gen_prec"] += p.gender == wg
        # budget
        wp = cons.get("max_inr")
        if wp:
            c["price_n"] += 1
            c["price_rec"] += p.price_max == float(wp)
            if p.price_max != float(wp):
                misses["price"].append((r["query"], wp, p.price_max))
        if p.price_max is not None:
            c["price_out"] += 1
            c["price_prec"] += wp is not None and p.price_max == float(wp)
            if wp is None or p.price_max != float(wp):
                misses["price_fp"].append((r["query"], wp, p.price_max, p.price_guess))

    n = len(rows)
    q = statistics.quantiles(ms, n=100)

    def share(k, d):
        return round(c[k] / c[d], 4) if c[d] else None

    res = {
        "queries": n, "profile": a.profile, "lexicon_load_s": round(load_s, 2),
        "category": {"found": round(c["cat_found"] / n, 4), "right_when_found": share("cat_right", "cat_found"),
                     "source_in_groups": share("cat_in", "cat_found"),
                     "hint_only": c["hint"], "hint_right": share("hint_right", "hint")},
        "brand": {"stated": c["brand_n"], "recall_any_role": share("brand_rec_any", "brand_n"),
                  "recall_as_filter": share("brand_rec_hard", "brand_n"), "filter_precision": share("brand_prec", "brand_out"),
                  "filters_emitted": c["brand_out"]},
        "colour_family": {"stated": c["col_n"], "recall": share("col_rec", "col_n"),
                          "precision": share("col_prec", "col_out")},
        "gender": {"stated": c["gen_n"], "recall": share("gen_rec", "gen_n"), "precision": share("gen_prec", "gen_out")},
        "budget": {"stated": c["price_n"], "recall": share("price_rec", "price_n"),
                   "precision": share("price_prec", "price_out")},
        "ms": {"median": round(statistics.median(ms), 3), "p95": round(q[94], 3), "max": round(max(ms), 3)},
        "by_group": {g: {"n": v["n"], "found": round(v["found"] / v["n"], 3),
                         "right": round(v["right"] / v["found"], 3) if v["found"] else None}
                     for g, v in sorted(by_group.items())},
    }
    out = ROOT / "data/eval/rules_g2.json"
    out.write_text(json.dumps({**res, "misses": {k: v[:200] for k, v in misses.items()}}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(res, indent=1))
    for k, v in misses.items():
        print(f"\n--- {k}: {len(v)} misses")
        for m in v[:a.show]:
            print("  ", m)


if __name__ == "__main__":
    main()
