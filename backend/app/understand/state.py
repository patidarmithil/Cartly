"""The state Laya reads (docs/05-laya-decision-layer.md, "The state Laya reads").

    {"message": ..., "found": {what the rule parser found}, "context": {what is on screen}}

Training rows (scripts/understand/build_laya_data.py) and the router (step 5.7) both build it here, so the
model sees the same keys, order and wording at run time as in training. Empty values are left out: encoder
time grows with length, and the target is under 120 tokens.
"""

from backend.app.understand.rules import RuleParse

CONTEXT_KEYS = ("has_results", "last_query", "focus_product", "has_image", "last_intent")


def found(p: RuleParse) -> dict:
    out = {}
    if p.type:
        out["category"] = p.type
    if p.colours:
        out["color"] = ", ".join(p.colours)
    brands = p.brands + p.brands_soft + p.brands_compared + p.logo_brands
    if brands:
        out["brand"] = ", ".join(dict.fromkeys(brands))
    if p.authors:
        out["author"] = ", ".join(p.authors)
    if p.gender:
        out["for"] = p.gender
    if p.price_max is not None or p.price_min is not None:
        lo, hi = (None if v is None else int(round(v)) for v in (p.price_min, p.price_max))
        out["budget"] = f"{lo}-{hi}" if lo is not None and hi is not None else (f"max {hi}" if hi is not None
                                                                                 else f"min {lo}")
    if p.exclude:
        out["not"] = ", ".join(v for vals in p.exclude.values() for v in vals)
    if p.sort:
        out["sort"] = p.sort
    if p.command:
        out["command"] = p.command
    if p.named_product:
        out["named"] = p.named_product
    return out


def build(message: str, p: RuleParse, context: dict | None = None) -> dict:
    """context keys: has_results (bool), last_query, focus_product (short title), has_image (bool), last_intent."""
    ctx = {k: (context or {}).get(k) for k in CONTEXT_KEYS}
    ctx = {k: v for k, v in ctx.items() if v not in (None, False, "")}
    state = {"message": message.strip(), "found": found(p)}
    if ctx:
        state["context"] = ctx
    return state
