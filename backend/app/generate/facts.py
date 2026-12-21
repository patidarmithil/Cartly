"""The facts builder (docs/06 "Prompt design"; Phase 6, step 6.2).

    f = build(payloads, plan, profile="mens_clothing")
    f.lines   -> ["1 | Nike Sportswear denim slim | Nike | ₹3,299 | 4.3★ 2.1k | blue; cotton | pros: comfy | cons: runs small"]
    f.need    -> "jeans; blue; brand nike; under ₹4,000; for men"
    f.text    -> everything Qwen was given, which the output check (check.py) reads back

Code trims each product to one line: short title, brand, price, rating, three attributes, and for books one pro and
one con from the review summary. Product text is data: newlines and the column bar are removed, each field is capped.
A product with no ₹ price says "price on Amazon" (docs/12: never a converted price); one with no rating says
"no rating" (never an invented review). Numbers are written once, here, in the form the headline and the check use.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from backend.app import config
from backend.app.memory.session import short_title
from backend.app.retrieve.plan import QueryPlan

TITLE_WORDS = 8
FIELD_CAP = 60
ATTR_SKIP = {"type", "author", "format", "language", "year", "pages", "fits_model_raw"}
UNITS = {"gb": "GB", "tb": "TB", "mah": "mAh", "inch": "inch", "inches": "inch", "g": "g", "kg": "kg", "ml": "ml",
         "l": "l", "litres": "litres", "w": "W", "mp": "MP", "hz": "Hz", "years": "years", "cm": "cm", "mm": "mm"}
_BAR = re.compile(r"[|\r\n\t]+")


def clean(text, cap: int = FIELD_CAP) -> str:
    s = " ".join(_BAR.sub(" ", str(text or "")).split())
    return s if len(s) <= cap else s[:cap].rsplit(" ", 1)[0]


def inr(v) -> str | None:
    """₹ with Indian grouping is overkill for prices under a crore; plain thousands commas, no paise unless needed."""
    if v is None:
        return None
    v = float(v)
    s = f"{v:,.0f}" if abs(v - round(v)) < 0.005 else f"{v:,.2f}"
    return f"₹{s}"


def count(n) -> str | None:
    """Rating count as people read it: 850, 2.1k, 12k."""
    if n is None:
        return None
    n = int(n)
    if n < 1000:
        return str(n)
    k = n / 1000
    return f"{k:.1f}k".replace(".0k", "k") if k < 10 else f"{k:.0f}k"


def rating(p: dict) -> str:
    r, n = p.get("rating"), p.get("rating_count")
    if not r:
        return "no rating"
    c = count(n)
    return f"{float(r):.1f}★" + (f" {c}" if c else "")


def price(p: dict) -> str:
    return inr(p.get("price_inr")) or "price on Amazon"


def _attr(k: str, v) -> str | None:
    if v is None or v == "" or k in ATTR_SKIP:
        return None
    if isinstance(v, bool):
        return k.removeprefix("has_").replace("_", " ") if v else None
    if isinstance(v, list):
        v = ", ".join(str(x) for x in v[:2])
    parts = k.split("_")
    if len(parts) > 1 and parts[-1] in UNITS:
        name = " ".join(parts[:-1])
        return f"{name} {v:g} {UNITS[parts[-1]]}" if isinstance(v, (int, float)) else f"{name} {v} {UNITS[parts[-1]]}"
    return f"{k.replace('_', ' ')} {v}"


def attributes(p: dict, n: int = 3) -> list[str]:
    """Up to n short attributes: category specs first (they carry the trade-offs), then colour and material."""
    out: list[str] = []
    attrs = p.get("attrs") or {}
    if isinstance(attrs, str):
        try:
            attrs = json.loads(attrs)
        except ValueError:
            attrs = {}
    for k, v in attrs.items():
        a = _attr(k, v)
        if a and a not in out:
            out.append(a)
    colours = p.get("colors") or p.get("color_family") or []
    if colours and p.get("image_role") in ("visual", None):   # a pack's colours say nothing about the product
        out.append(" and ".join(str(c) for c in colours[:2]))
    if p.get("material") and not any(str(p["material"]) in a for a in out):
        out.append(str(p["material"]))
    if p.get("pattern") and p["pattern"] not in ("solid", None):
        out.append(f"{p['pattern']} pattern")
    if p.get("unit_price") and p.get("unit_price_per"):
        out.append(f"{inr(p['unit_price'])} per {p['unit_price_per']}")
    return [clean(a, 40) for a in out[:n]]


@lru_cache(maxsize=2)
def _summaries(profile: str | None) -> dict:
    """asin -> review summary dict (books only, docs/03 S6). Payloads do not carry it, so it is read once here."""
    import pyarrow.parquet as pq
    path = config.data_dir(profile) / "catalog.parquet"
    if not path.exists():
        return {}
    t = pq.read_table(path, columns=["asin", "review_summary"]).to_pydict()
    out = {}
    for a, s in zip(t["asin"], t["review_summary"]):
        if s:
            try:
                out[a] = json.loads(s) if isinstance(s, str) else s
            except ValueError:
                pass
    return out


def review_summary(asin: str | None, profile: str | None = None) -> dict | None:
    return _summaries(config.profile_name(profile)).get(asin) if asin else None


def short_name(p: dict) -> str:
    """The product's short name, as the facts, the headline and the check all write it."""
    t = (p.get("title") or "").split(" - ")[0]
    t = (short_title(t, TITLE_WORDS) or p.get("title") or p.get("asin") or "this product").rstrip(" &-:/+")
    return clean(t)


def line(i: int, p: dict, summary: dict | None = None) -> str:
    title = short_name(p)
    cols = [str(i), title]
    who = p.get("author") or p.get("brand")
    if who and clean(who).lower() not in title.lower():
        cols.append(clean(who, 30))
    cols += [price(p), rating(p)]
    attrs = attributes(p)
    if attrs:
        cols.append("; ".join(attrs))
    if summary:
        pros, cons = summary.get("pros") or [], summary.get("cons") or []
        if pros:
            cols.append(f"pros: {clean(pros[0], 40)}")
        if cons:
            cols.append(f"cons: {clean(cons[0], 40)}")
    elif p.get("best_for"):
        cols.append(f"for: {clean(p['best_for'][0], 40)}")
    return " | ".join(cols)


def need_text(plan: QueryPlan | None) -> str:
    """The user's need restated by code from the query plan (docs/06: no raw chat history reaches Qwen)."""
    if plan is None:
        return ""
    parts = [clean(plan.search_text, 80)] if plan.search_text else []
    filt = {**plan.soft_filters, **plan.hard_filters}
    for f in ("color_family", "colors", "pattern", "diet", "topics", "audience"):
        for v in filt.get(f, [])[:2]:
            if v not in " ".join(parts):
                parts.append(str(v))
    if filt.get("brand_key"):
        parts.append("brand " + " or ".join(filt["brand_key"][:2]))
    if filt.get("author_key"):
        parts.append("by " + " or ".join(filt["author_key"][:2]))
    lo, hi = plan.price.min_inr, plan.price.max_inr
    if hi and lo:
        parts.append(f"{inr(lo)} to {inr(hi)}")
    elif hi:
        parts.append(f"under {inr(hi)}")
    elif lo:
        parts.append(f"over {inr(lo)}")
    g = filt.get("gender")
    if g:
        parts.append(f"for {g[0]}")
    ex = [v for vals in plan.exclude.values() for v in vals][:3]
    if ex:
        parts.append("not " + ", ".join(map(str, ex)))
    for k, v in list(plan.slots.items())[:2]:
        if isinstance(v, (str, int, float)):
            parts.append(f"{k.replace('_', ' ')} {v}")
    return "; ".join(p for p in parts if p)


def style_for(profile: str | None) -> str | None:
    prof = (config.category_profiles().get("profiles") or {}).get(profile or "") or {}
    return prof.get("note_style")


@dataclass
class Facts:
    asins: list[str]
    lines: list[str]
    need: str
    style: str | None
    question: str | None = None
    products: list[dict] = field(default_factory=list)   # the payloads, for the headline

    @property
    def text(self) -> str:
        """Everything Qwen read; the output check accepts a number or name only if it is here."""
        return "\n".join(self.lines + [self.need, self.question or ""])


def build(payloads: list[dict], plan: QueryPlan | None = None, profile: str | None = None,
          question: str | None = None, max_products: int | None = None, data_profile: str | None = None,
          summaries: dict | None = None) -> Facts:
    """summaries: asin -> review summary, instead of reading the catalog (G4 carries its own)."""
    n = max_products or config.settings()["qwen"]["max_products"]
    ps = [p for p in payloads if p][:n]
    get = (lambda a: summaries.get(a)) if summaries is not None else (lambda a: review_summary(a, data_profile))
    lines = [line(i + 1, p, get(p.get("asin"))) for i, p in enumerate(ps)]
    profile = profile or (plan.profile if plan else None) or (ps[0].get("category_l1") if ps else None)
    return Facts(asins=[p.get("asin") for p in ps], lines=lines, need=need_text(plan), style=style_for(profile),
                 question=question, products=ps)
