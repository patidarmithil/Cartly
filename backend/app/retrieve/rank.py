"""Step 4 of docs/04-retrieval-ranking.md: rescore fused candidates with stored features, then variety and match reasons.

Arithmetic only. Weights and penalties come from config/retrieval.yaml (ranker, variety); per-group rules
(books, grocery, visual) follow the candidate's own category_l1 profile, so a mixed page is ranked fairly.
"""

import re

import numpy as np

from backend.app import config
from backend.app.retrieve.plan import QueryPlan
from backend.app.retrieve.profiles import get_profile, profile_for_group
from backend.app.retrieve.types import Candidate, Ranked

COLOUR_FIELDS = ("colors", "color_family")
SORT_MIN_KEEP = 12          # a non-relevance sort reorders at least this many top results
SORT_KEEP_SHARE = 0.5       # ... and every result scoring above this share of the best


# ---------- formatting ----------

def inr(x: float) -> str:
    """Indian digit grouping: 3000 -> '3,000', 125000 -> '1,25,000'."""
    s = str(int(round(x)))
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    head = re.sub(r"(\d)(?=(\d{2})+$)", r"\1,", head)
    return f"{head},{tail}"


def count_str(n: int) -> str:
    """950, 1.2k, 12k, 1.1M."""
    if n < 1000:
        return str(n)
    if n < 10_000:
        return f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "k"
    if round(n / 1000) < 1000:
        return f"{round(n / 1000)}k"
    return f"{n / 1e6:.1f}".rstrip("0").rstrip(".") + "M"


def unit_price_str(price: float, per: str) -> str:
    """'₹310 per kg', '₹4.5 per 100 g'."""
    amount = inr(price) if price >= 10 else f"{price:.1f}".rstrip("0").rstrip(".")
    return f"₹{amount} per {per}"


# ---------- features ----------

def _lower(v) -> set:
    if v is None:
        return set()
    vals = v if isinstance(v, list) else [v]
    return {str(x).strip().lower() for x in vals if x not in (None, "")}


def _field(payload: dict, field: str):
    """A payload field, falling back to the attrs JSON for category attributes."""
    if field in payload:
        return payload[field]
    return (payload.get("attrs") or {}).get(field)


def _attribute_match(payload: dict, plan: QueryPlan) -> tuple[float, dict]:
    """Share of soft filters and boosts satisfied, and which values matched per field.
    Logo boosts: vision tag and title both = 1.0, one source = 0.6."""
    wanted = [(f, vs) for d in (plan.soft_filters, plan.boosts) for f, vs in d.items() if vs]
    if not wanted:
        return 0.0, {}
    total, matched = 0.0, {}
    title = (payload.get("title") or "").lower()
    for field, values in wanted:
        want = _lower(values)
        if field == "logo_brands":
            vision = _lower(payload.get("logo_brands"))
            best = 0.0
            for b in want:
                credit = (b in vision) + (b in title)
                if credit:
                    best = max(best, 1.0 if credit == 2 else 0.6)
                    matched.setdefault(field, {})[b] = "vision" if b in vision else "title"
            total += best
        else:
            hit = want & _lower(_field(payload, field))
            if hit:
                total += 1.0
                matched.setdefault(field, {}).update({v: "attr" for v in sorted(hit)})
    return total / len(wanted), matched


def _quality(payload: dict) -> float:
    q = payload.get("quality_score")     # already the neutral group value when quality_known is false
    return 0.5 if q is None else min(1.0, max(0.0, (q - 1) / 4))


def _price_fit(payload: dict, plan: QueryPlan, pf: dict) -> float:
    budget, price = plan.price.max_inr, payload.get("price_inr")
    if not budget:
        v = payload.get("value")
        return pf["no_price"] if v is None else float(v)
    if price is None:
        return 0.0                       # the filter drops these; defensive
    r = price / budget
    if r > 1:
        return max(0.0, 1 - (r - 1) / pf["over_budget_falloff"])
    low = pf["sweet_spot_low"]
    return 1.0 if r >= low else 0.6 + 0.4 * r / low     # very cheap still scores, just lower


def _unit_fits(cands: list[Candidate]) -> dict:
    """Grocery: percentile of unit price among candidates with the same unit (cheaper = higher)."""
    by_unit: dict[str, list] = {}
    for c in cands:
        p = c["payload"]
        if p.get("category_l1") == "grocery" and p.get("unit_price") is not None and p.get("unit_price_per"):
            by_unit.setdefault(p["unit_price_per"], []).append((p["unit_price"], c["asin"]))
    out = {}
    for rows in by_unit.values():
        rows.sort()
        n = len(rows)
        for i, (_, asin) in enumerate(rows):
            out[asin] = 0.5 if n == 1 else 1 - i / (n - 1)
    return out


def _preference(payload: dict, prefs: dict | None) -> float:
    if not prefs:
        return 0.0
    parts = []
    if prefs.get("brands"):
        parts.append(float(payload.get("brand_key") in _lower(prefs["brands"])))
    if prefs.get("gender"):
        parts.append(float(prefs["gender"].lower() in _lower(payload.get("gender"))))
    if prefs.get("price_band"):
        lo, hi = prefs["price_band"]
        p = payload.get("price_inr")
        parts.append(float(p is not None and lo <= p <= hi))
    return sum(parts) / len(parts) if parts else 0.0


def _device_types(plan: QueryPlan) -> set:
    """The device types the plan asks for ("laptop", "smartphone"): plan types with no accessory word."""
    from backend.app.understand.rules import ACCESSORY_WORDS
    vals = set()
    for d in (plan.hard_filters, plan.soft_filters, plan.boosts):
        vals |= _lower(d.get("type"))
    return {v for v in vals if not set(v.split()) & ACCESSORY_WORDS}


def _accessory_for(payload: dict, devices: set) -> bool:
    """True for an accessory of the asked device: its type tag has an accessory word, or, untagged, its title has an
    accessory word before the device word ("laptop bag", "stand for laptop")."""
    from backend.app.understand.rules import ACCESSORY_WORDS
    tags = _lower(_field(payload, "type"))
    if tags:
        return not (tags & devices) and any(set(t.split()) & ACCESSORY_WORDS for t in tags)
    words = _norm_title(payload.get("title")).split()[:14]
    dev = {w for d in devices for w in d.split()}
    for i, w in enumerate(words):
        if w.rstrip("s") in dev or w in dev:
            near = set(words[max(0, i - 3):i]) | set(words[i + 1:i + 3])
            return bool(near & ACCESSORY_WORDS) or (i > 0 and words[i - 1] in ("for", "compatible"))
    return False


def _penalty(payload: dict, prof: dict, pen: dict) -> float:
    out = 0.0
    if prof.get("image_role") == "visual" and not payload.get("has_image"):
        out += pen["missing_image"] * (prof.get("rank", {}).get("imageless_penalty") or 1.0)
    if payload.get("text_source") == "generated" and not payload.get("caption"):
        out += pen["generated_only_text"]
    return out


# ---------- rank ----------

def _sort_key(sort: str):
    def key(r: Ranked):
        p = r["payload"]
        if sort in ("price_asc", "price_desc"):
            v = p.get("price_inr")
            return (v is None, (v or 0) if sort == "price_asc" else -(v or 0))
        if sort == "rating":
            return (p.get("rating") is None, -(p.get("rating") or 0), -(p.get("rating_count") or 0))
        return (p.get("popularity") is None, -(p.get("popularity") or 0))
    return key


def rank(candidates: list[Candidate], plan: QueryPlan, cfg: dict | None = None,
         prefs: dict | None = None) -> list[Ranked]:
    cfg = cfg or config.retrieval()
    rk = cfg["ranker"]
    w, pen, pf = rk["weights"], rk["penalties"], rk["price_fit"]
    if not candidates:
        return []
    fused = [c["fused"] for c in candidates]
    lo, hi = min(fused), max(fused)
    unit_fit = _unit_fits(candidates)
    devices = _device_types(plan)
    out: list[Ranked] = []
    for c in candidates:
        p = c["payload"]
        prof = profile_for_group(p.get("category_l1"))
        mult = prof.get("rank", {})
        attr, matched = _attribute_match(p, plan)
        f = {
            "relevance": 1.0 if hi == lo else (c["fused"] - lo) / (hi - lo),
            "attribute_match": attr,
            "quality": _quality(p),
            "popularity": float(p.get("popularity") or 0.0),
            "price_fit": unit_fit.get(c["asin"], _price_fit(p, plan, pf)),
            "preference": _preference(p, prefs),
            "penalty": _penalty(p, prof, pen),
        }
        if devices and mult.get("device_before_accessory") and _accessory_for(p, devices):
            f["penalty"] += pen.get("accessory_for_device", 0.0)     # "laptop": the laptops before their bags
        w_pop = rk["books"]["popularity_weight"] if prof.get("key") == "books" else w["popularity"]
        score = (w["relevance"] * f["relevance"] + w["attribute_match"] * f["attribute_match"]
                 + w["quality"] * mult.get("quality", 1.0) * f["quality"]
                 + w_pop * mult.get("popularity", 1.0) * f["popularity"]
                 + w["price_fit"] * mult.get("value", 1.0) * f["price_fit"]
                 + w["preference"] * f["preference"] - f["penalty"])
        f["matched"] = matched                     # {field: {value: source}}, read by reasons()
        f["unit_price_fit"] = c["asin"] in unit_fit
        out.append(Ranked(asin=c["asin"], score=round(score, 6), features=f, reasons=[], payload=p))
    out.sort(key=lambda r: -r["score"])

    if plan.sort != "relevance":
        n_keep = max(SORT_MIN_KEEP, sum(r["score"] >= SORT_KEEP_SHARE * out[0]["score"] for r in out))
        out = sorted(out[:n_keep], key=_sort_key(plan.sort)) + out[n_keep:]
    for r in out:
        r["reasons"] = reasons(r, plan)
    return out


# ---------- variety ----------

def _norm_title(t: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def diversify(ranked: list[Ranked], cfg: dict, profile: str | dict | None,
              img_vecs: dict[str, np.ndarray] | None = None, shown: int = 12) -> list[Ranked]:
    """Fill the first page walking down the list; defer (never drop) a product whose brand or author is
    at its cap on the page, or that near-duplicates a product already there. Deferred ones follow the page."""
    prof = profile if isinstance(profile, dict) else get_profile(profile)
    rk, var = cfg["ranker"], cfg["variety"]
    max_brand = rk["grocery"]["max_per_brand"] if prof.get("key") == "grocery" else \
        prof.get("rank", {}).get("max_per_brand", var["max_per_brand"])
    max_author = rk["books"]["max_per_author"]
    near_pen = rk["penalties"]["near_duplicate"]
    vecs = {}
    for asin, v in (img_vecs or {}).items():
        if v is not None:
            v = np.asarray(v, dtype=np.float32)
            n = float(np.linalg.norm(v))
            if n > 0:
                vecs[asin] = v / n

    page, deferred, brands, authors, titles = [], [], {}, {}, set()
    for i, r in enumerate(ranked):
        if len(page) >= shown:
            return page + deferred + ranked[i:]
        p = r["payload"]
        brand, author, title = p.get("brand_key"), p.get("author_key"), _norm_title(p.get("title"))
        books = p.get("category_l1") == "books" or prof.get("key") == "books"
        v = vecs.get(r["asin"])
        near = (title and title in titles) or (v is not None and any(
            float(v @ vecs[q["asin"]]) >= var["near_duplicate_cosine"] for q in page if q["asin"] in vecs))
        if near:
            r["features"]["near_duplicate"] = True
            r["features"]["penalty"] += near_pen
            r["score"] = round(r["score"] - near_pen, 6)
        if near or (brand and brands.get(brand, 0) >= max_brand) or \
                (books and author and authors.get(author, 0) >= max_author):
            deferred.append(r)
            continue
        page.append(r)
        titles.add(title)
        if brand:
            brands[brand] = brands.get(brand, 0) + 1
        if author:
            authors[author] = authors.get(author, 0) + 1
    return page + deferred


# ---------- reasons ----------

def _display(value: str, payload: dict, key: str, name: str) -> str:
    return payload.get(name) if payload.get(key) == value and payload.get(name) else value.title()


def reasons(item: Ranked, plan: QueryPlan) -> list[str]:
    """Up to three short, always-true strings from the features that fired, most specific first."""
    p, f = item["payload"], item["features"]
    matched = f.get("matched", {})
    out = []
    for field in COLOUR_FIELDS:
        out += list(matched.get(field, {}))[:1]
        if out:
            break
    for b, src in matched.get("logo_brands", {}).items():
        if src == "vision":
            out.append(f"{_display(b, p, 'brand_key', 'brand')} logo detected")
            break
    if matched.get("brand_key") and not any(r.endswith("logo detected") for r in out):
        out.append(p.get("brand") or next(iter(matched["brand_key"])).title())
    if p.get("category_l1") == "books" and p.get("author"):
        out.append(f"by {p['author']}")
    if f.get("unit_price_fit") or (p.get("unit_price") is not None and p.get("unit_price_per")
                                   and profile_for_group(p.get("category_l1")).get("rank", {}).get("show_unit_price")):
        out.append(unit_price_str(p["unit_price"], p["unit_price_per"]))
    elif plan.price.max_inr and p.get("price_inr") is not None and p["price_inr"] <= plan.price.max_inr:
        out.append("within budget")
    rating, n = p.get("rating"), p.get("rating_count") or 0
    if rating is not None and rating >= 4.0 and n >= 50:
        out.append(f"{rating:.1f}★ from {count_str(int(n))} ratings")
    out += list(matched.get("topics", {}))[:1]
    return out[:3]


# ---------- known item ----------

def known_item(kw_list_scores: list[tuple], query: str, cfg: dict | None = None):
    """Id of the product a short query names outright: its keyword score clearly beats the runner-up. Else None."""
    ki = (cfg or config.retrieval())["ranker"]["known_item"]
    if not kw_list_scores or len(query.split()) > ki["max_words"]:
        return None
    top = sorted(kw_list_scores, key=lambda x: -x[1])
    if top[0][1] <= 0:
        return None
    if len(top) == 1 or top[1][1] <= 0 or top[0][1] / top[1][1] >= ki["ratio"]:
        return top[0][0]
    return None
