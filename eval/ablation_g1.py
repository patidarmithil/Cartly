"""G1 ablation (Phase 5, step 5.8; docs/09 rows 5-8) and the filter-or-boost re-check, through the router.

    python -X utf8 eval/ablation_g1.py [--configs 1 2 3 4 5 6 7 8 8_cat 8_look 8_gender 8_all] [--limit N] [--no-eye]

Every G1 turn with `rel` (328) runs against Qdrant (full collection), relaxation on (the zero-result target is about
the system as shipped):

  1-4      the raw message: keyword only, text vectors only, image vectors only, text + keyword (0.5/0.5)
  5        the raw message, text + image + keyword at equal weights, no ranker (as G2 row 5)
  6        + the rule plan: router with Laya off (planner.to_plan, books budget rule), equal weights, no ranker
  7        + Laya: the router with the shipped heads (apply_laya: weights, brand role, budget, category), no ranker
  8        + feature ranker and variety: the full system
  8_cat, 8_look, 8_gender, 8_all
           row 8 with `understand` category, colour and pattern, gender, or all three as filters instead of boosts
  7_no_<part>  row 7 with one `laya_plan` switch off (brand_role, visual_intent, budget_strictness, category_l1)

Turns with a screen get a session first, built with the same configuration: `last_query` is routed to fill the shown
products; `focus_product` is found by keyword search on its title; `has_image` uses the stored image vector of a
catalog product that fully meets the turn's `rel`. The photo is a stand-in: G1 has no real uploads.

Scores (eval/g1.py `grade`, `hard_ok`): nDCG@10 with gains 0/1/2 and the ideal top 10 from `catalog_matches`;
Constraints@10 (share of the top 10 meeting every hard key); zero results (a search that returned nothing) and
turns not searched (the router answered otherwise); Recall@50 over the ranked order (the fused order without the
ranker), hard-relevant found / min(50, hard matches): a G1 view, not G2's single-item Recall@50. Latency: the
engine's `search_total` (no encoding) and Laya ms per turn.

Output: data/eval/ablation_g1.json, eval/ablation_g1.md and data/eval/g1/eye_top10.md (row 8's top 10 for the 50
`eye` turns, for you to read).
"""
import argparse, json, math, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
os.environ.setdefault("CARTLY_PROFILE", "full")

import numpy as np

import g1 as G
from backend.app.memory.session import Session, short_title
from backend.app.retrieve import ids
from backend.app.retrieve.plan import QueryPlan, Weights
from backend.app.understand import router as R

EQUAL = Weights(img=1 / 3, txt=1 / 3, sparse=1 / 3)
NO_RANK = {"rank": False, "variety": False}
FULL = {"rank": True, "variety": True}
RAW = {  # rows 1-5: the raw message, no plan, no ranker (as eval/ablation.py on G2)
    "1": (Weights(img=0, txt=0, sparse=1), ("kw",)),
    "2": (Weights(img=0, txt=1, sparse=0), ("txt",)),
    "3": (Weights(img=1, txt=0, sparse=0), ("img",)),
    "4": (Weights(img=0, txt=0.5, sparse=0.5), ("txt", "kw")),
    "5": (EQUAL, None),
}
LABELS = {
    "1": "Keyword search only",
    "2": "Text vectors only",
    "3": "Image vectors only",
    "4": "Text + keyword",
    "5": "Text + image + keyword, equal weights",
    "6": "+ filters from the rule parser",
    "7": "+ Laya plan (dynamic weights, brand role)",
    "8": "+ feature ranker and variety",
    "8_cat": "Row 8, category as a filter",
    "8_look": "Row 8, colour and pattern as soft filters",
    "8_gender": "Row 8, gender as a filter",
    "8_all": "Row 8, category, look and gender as filters",
    "8_no_device": "Row 8 without the device-ask accessory exclusion",
}
MODES = {"8_cat": {"category": "filter"}, "8_look": {"look": "filter"}, "8_gender": {"gender": "filter"},
         "8_all": {"category": "filter", "look": "filter", "gender": "filter"}}
PARTS = ("brand_role", "visual_intent", "budget_strictness", "category_l1")
K10, K50 = 10, 50


def config_of(name):
    """(laya on, stages, equal weights, modes, laya_plan overrides)."""
    if name == "6":
        return False, NO_RANK, True, None, None
    if name == "7":
        return True, NO_RANK, False, None, None
    if name.startswith("7_no_"):
        return True, NO_RANK, False, None, {name[5:]: False}
    if name == "8":
        return True, FULL, False, None, None
    if name == "8_no_device":
        return True, {**FULL, "device_asks": False}, False, None, None
    if name in MODES:
        return True, FULL, False, MODES[name], None
    raise KeyError(name)


def ndcg(grades, cm):
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(grades[:K10]))
    full, hard = cm.get("full", 0), cm.get("hard", 0)
    ideal = [2] * min(K10, full) + [1] * max(0, min(K10, hard) - min(K10, full))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


class Harness:
    def __init__(self, agent):
        from backend.app.retrieve.engine import payload_cache, search
        self.search, self.cache, self.agent = search, payload_cache("full"), agent

    def payload(self, asin):
        return self.cache.get(ids.point_id(asin))[0]

    def router(self, name):
        laya_on, stages, equal, modes, parts = config_of(name)

        def run(plan, img_vec=None):
            if equal:
                plan = plan.model_copy(update={"weights": EQUAL})
            return self.search(plan, profile="full", img_vec=img_vec, stages=stages)
        return R.Router(laya=self.agent if laya_on else False, search=run, profile="full", modes=modes, cfg=parts)

    def image_stand_in(self, rel):
        for pid, pl in self.cache.payloads.items():
            if pid in self.cache.img_row and G.grade(pl, rel) == 2:
                return self.cache.get(pid)[1]
        return None

    def focus(self, title):
        res = self.search(QueryPlan(search_text=title), profile="full", stages={"lists": ("kw",), **NO_RANK})
        return res["items"][0]["asin"] if res["items"] else None

    def turn(self, name, row):
        """(decision or engine result, laya ms)."""
        if name in RAW:
            w, lists = RAW[name]
            st = {**NO_RANK, **({"lists": lists} if lists else {})}
            res = self.search(QueryPlan(search_text=row["message"], weights=w), profile="full", stages=st)
            return res, None, None
        r = self.router(name)
        s, ctx, img = Session(), row.get("context") or {}, None
        if ctx.get("last_query"):
            r.route(ctx["last_query"], s)
        if ctx.get("focus_product"):
            a = self.focus(ctx["focus_product"])
            s.focus_asin, s.focus_title = a, short_title(ctx["focus_product"])
        if ctx.get("has_image"):
            img = self.image_stand_in(row["rel"])
        if ctx.get("last_intent"):
            s.last_intent = ctx["last_intent"]
        d = r.route(row["message"], s, image_vec=img)
        return d.result, d.timings_ms.get("laya"), d

    def score(self, row, res, laya_ms, d):
        rel, cm = row["rel"], row.get("catalog_matches") or {}
        items = (res or {}).get("items") or []
        pls = [it["payload"] for it in items[:K10]]
        grades = [G.grade(p, rel) for p in pls]
        if res is None:
            order = []
        elif res.get("order") is not None:
            order = res["order"][:K50]
        else:
            order = [self.cache.payloads[pid]["asin"] for pid in res["lists"]["fused"][:K50] if pid in self.cache.payloads]
        hard = cm.get("hard", 0)
        found = sum(G.hard_ok(self.payload(a) or {}, rel) for a in order)
        return {
            "id": row["id"], "lang": row["lang"], "group": (rel.get("g") or [row["expected"]["category_l1"]])[0],
            "absent": bool(row.get("absent")), "eye": bool(row.get("eye")),
            "ndcg10": round(ndcg(grades, cm), 4),
            "constraints10": round(float(np.mean([g > 0 for g in grades])), 4) if grades else 0.0,
            "zero": float(res is not None and not items), "not_searched": float(res is None),
            "recall50": round(found / min(K50, hard), 4) if hard else None,
            "search_total": (res or {}).get("timings_ms", {}).get("search_total"), "laya_ms": laya_ms,
            "route": d.route if d else "search", "kind": d.kind if d else "search",
            "top10": [{"title": p.get("title"), "price_inr": p.get("price_inr"), "brand": p.get("brand"),
                       "color_family": p.get("color_family"), "category_l1": p.get("category_l1"), "grade": g}
                      for p, g in zip(pls, grades)] if row.get("eye") else None,
        }


def agg(sc, keep=lambda s: True):
    xs = [s for s in sc if keep(s)]
    if not xs:
        return {"n": 0}
    m = lambda k: round(float(np.mean([s[k] for s in xs if s[k] is not None])), 4) if any(
        s[k] is not None for s in xs) else None
    return {"n": len(xs), "ndcg10": m("ndcg10"), "constraints10": m("constraints10"), "zero": m("zero"),
            "not_searched": m("not_searched"), "recall50": m("recall50")}


def lat(sc, key):
    v = [s[key] for s in sc if s[key] is not None]
    return {"n": len(v), "median_ms": round(float(np.median(v)), 1), "p95_ms": round(float(np.percentile(v, 95)), 1)} \
        if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["5", "6", "7", "8", "8_cat", "8_look", "8_gender", "8_all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-eye", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "eval", "ablation_g1.json"))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(os.path.join(G.OUT, "g1.jsonl"), encoding="utf-8")]
    rows = [r for r in rows if r.get("rel") is not None][: a.limit or None]
    from backend.app.retrieve.engine import warmup
    from backend.app.understand.laya_agent import load_agent
    warmup("full", encoders=True)
    h = Harness(load_agent())
    old = json.load(open(a.out, encoding="utf-8")) if os.path.exists(a.out) else {"rows": {}}
    out = {"n": len(rows), "relax": True, "rows": dict(old.get("rows") or {})}
    for name in a.configs:
        t0 = time.perf_counter()
        if h.agent:
            h.agent.cache.clear()     # each configuration pays for its own Laya calls
        sc = []
        for row in rows:
            res, laya_ms, d = h.turn(name, row)
            sc.append(h.score(row, res, laya_ms, d))
        groups = sorted({s["group"] for s in sc})
        per_group = {g: agg(sc, lambda s, g=g: s["group"] == g and not s["absent"]) for g in groups}
        weakest = min(per_group, key=lambda g: per_group[g]["ndcg10"])
        r = out["rows"][name] = {
            "label": LABELS.get(name, f"Row 7 without {name[5:]}"), **agg(sc),
            "present": agg(sc, lambda s: not s["absent"]), "absent": agg(sc, lambda s: s["absent"]),
            "en": agg(sc, lambda s: s["lang"] == "en"), "hi": agg(sc, lambda s: s["lang"] == "hi"),
            "per_group": per_group, "weakest_group": [weakest, per_group[weakest]["ndcg10"]],
            "search_total": lat(sc, "search_total"), "laya": lat(sc, "laya_ms"),
            "routes": {k: sum(s["route"] == k for s in sc) for k in sorted({s["route"] for s in sc})},
            "turns": sc,
        }
        print(f"row {name}: nDCG@10 {r['ndcg10']:.3f} C@10 {r['constraints10']:.3f} zero {r['zero']:.3f} "
              f"not searched {r['not_searched']:.3f} R@50 {r['recall50']} weakest {r['weakest_group']} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)
    write_md(out)
    if not a.no_eye and "8" in out["rows"]:
        write_eye(out["rows"]["8"]["turns"], {r["id"]: r for r in rows})


def write_md(out):
    R_ = out["rows"]
    main_rows = [k for k in ("1", "2", "3", "4", "5", "6", "7", "8") if k in R_]
    L = ["# G1 ablation (Phase 5, step 5.8)", "",
         f"The G1 turns that run a search ({out['n']}, of 411) through each configuration on the full collection, "
         "relaxation on. Graded relevance from G1's `rel` (eval/g1.py): nDCG@10 with gains 0/1/2 against the ideal "
         "from the catalog match counts; Constraints@10 = share of the top 10 meeting every hard key; zero = a search "
         "that returned nothing; not searched = the router answered otherwise (a question, ask which, clarify, canned); "
         "Recall@50 = hard-relevant products in the top 50 / min(50, hard matches), a G1 view, not G2's. Latency: "
         "`search_total` (no query encoding) and the Laya pass, per turn, on a busy laptop with Qdrant in Docker. "
         "Turns with a screen get a session built by the same configuration; `has_image` turns use a stored product "
         "photo vector as a stand-in upload. Generated by eval/ablation_g1.py; raw numbers in data/eval/ablation_g1.json.",
         "", "| # | Configuration | nDCG@10 | Constraints@10 | Zero results | Not searched | Recall@50 (G1) | "
         "Weakest group | Search median / p95 ms | Laya median ms |", "|---|---|---|---|---|---|---|---|---|---|"]

    def line(k):
        r = R_[k]
        la = f"{r['laya']['median_ms']:.0f}" if r.get("laya") and r["laya"]["median_ms"] > 0 else "—"
        return (f"| {k} | {r['label']} | {r['ndcg10']:.3f} | {r['constraints10']:.3f} | {r['zero']:.1%} | "
                f"{r['not_searched']:.1%} | {r['recall50']:.3f} | {r['weakest_group'][0]} {r['weakest_group'][1]:.2f} | "
                f"{r['search_total']['median_ms']:.0f} / {r['search_total']['p95_ms']:.0f} | {la} |")
    L += [line(k) for k in main_rows]
    extra = [k for k in R_ if k not in main_rows]
    if extra:
        L += ["", "## Variants", "",
              "The variants were run before the final settings of step 5.8. 7_no_* and 8_cat, 8_gender and 8_all ran "
              "with visual_intent on and look as a boost, when row 7 scored 0.787 and row 8 0.788; compare them with "
              "those numbers. 8_look ran after visual_intent was switched off; it is now row 8.", "",
              "| Variant | Configuration | nDCG@10 | Constraints@10 | Zero results | "
              "Not searched | Recall@50 (G1) | Weakest group | Search median / p95 ms | Laya median ms |",
              "|---|---|---|---|---|---|---|---|---|---|"] + [line(k) for k in extra]
    L += ["", "## By subset (nDCG@10 / Constraints@10)", "", "| # | English | Hinglish | in catalog | `absent` |",
          "|---|---|---|---|---|"]
    for k in R_:
        r = R_[k]
        f = lambda x: f"{x['ndcg10']:.3f} / {x['constraints10']:.3f} (n {x['n']})" if x.get("n") else "—"
        L.append(f"| {k} | {f(r['en'])} | {f(r['hi'])} | {f(r['present'])} | {f(r['absent'])} |")
    if "8" in R_:
        pg = R_["8"]["per_group"]
        L += ["", "## nDCG@10 per group (in-catalog turns)", "", "| Group | n | " + " | ".join(main_rows) + " |",
              "|---|---|" + "---|" * len(main_rows)]
        for g in sorted(pg, key=lambda g: pg[g]["ndcg10"]):
            L.append(f"| {g} | {pg[g]['n']} | " + " | ".join(f"{R_[k]['per_group'][g]['ndcg10']:.2f}"
                                                            for k in main_rows) + " |")
    with open(os.path.join(ROOT, "eval", "ablation_g1.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")


def write_eye(turns, rows):
    L = ["# G1 by-eye check: top 10 of the full system (row 8)", "",
         "For you to read: is each product a sensible answer to the message? The grade column is the G1 `rel` rule's "
         "(2 meets every key, 1 the hard keys only, 0 neither). The last column is for notes; Claude has left it empty. "
         "Generated by eval/ablation_g1.py.", ""]
    for t in turns:
        if not t["top10"] and not t["eye"]:
            continue
        r = rows[t["id"]]
        L += [f"## {t['id']}: \"{r['message']}\"", "",
              f"Route {t['route']}; nDCG@10 {t['ndcg10']:.2f}; `rel` {json.dumps(r['rel'], ensure_ascii=False)}", "",
              "| # | Title | ₹ | Brand | Colour | Group | Grade | Your note |", "|---|---|---|---|---|---|---|---|"]
        for i, p in enumerate(t["top10"] or [], 1):
            title = (p["title"] or "").replace("|", "/")[:90]
            col = ", ".join(p["color_family"] or []) if isinstance(p["color_family"], list) else (p["color_family"] or "")
            price = f"{p['price_inr']:,.0f}" if p["price_inr"] else "—"
            L.append(f"| {i} | {title} | {price} | {p['brand'] or ''} | {col} | {p['category_l1']} | {p['grade']} | |")
        if not t["top10"]:
            L.append("(nothing returned)")
        L.append("")
    with open(os.path.join(G.OUT, "eye_top10.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    main()
