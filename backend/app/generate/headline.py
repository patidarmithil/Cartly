"""The code-built headline (docs/06 "What the user sees, in order"; Phase 6, step 6.3).

    search(items)            -> "Top pick: Nike Sportswear denim — ₹3,299, 4.3★ 2.1k, blue."
    product(payload)         -> "Nike Sportswear denim: ₹3,299, 4.3★ 2.1k."
    compare(payloads)        -> "Lowest price: HRX graphic jeans (₹1,499). Best rated: Nike Sportswear denim (4.3★)."

Always true: every value comes from the payload, written by the same formatters as the facts lines. It is a full
answer on its own when Qwen is slow, queued, switched off, or its whole note fails the check.
"""

from __future__ import annotations

from backend.app.generate import facts as F

PRICE_REASONS = ("₹", "budget", "price", "★", "rating", "cheap")
MIN_RATINGS = 20      # "best rated" needs enough ratings to mean something


def search(items: list[dict]) -> str | None:
    """items: engine `items` (Ranked: payload plus code-built reasons)."""
    if not items:
        return None
    top = items[0]
    p = top.get("payload") or top
    bits = [F.price(p), F.rating(p)]
    reason = next((r for r in top.get("reasons") or [] if not any(w in r.lower() for w in PRICE_REASONS)), None)
    if reason:
        bits.append(reason)
    return f"Top pick: {F.short_name(p)} — {', '.join(bits)}."


def product(p: dict) -> str:
    return f"{F.short_name(p)}: {F.price(p)}, {F.rating(p)}."


def compare(ps: list[dict]) -> str | None:
    ps = [p for p in ps if p]
    if len(ps) < 2:
        return product(ps[0]) if ps else None
    out = []
    priced = [p for p in ps if p.get("price_inr")]
    if len(priced) >= 2:
        lo = min(priced, key=lambda p: p["price_inr"])
        out.append(f"Lowest price: {F.short_name(lo)} ({F.price(lo)}).")
    rated = [p for p in ps if p.get("rating") and (p.get("rating_count") or 0) >= MIN_RATINGS]
    if len(rated) >= 2:
        hi = max(rated, key=lambda p: (p["rating"], p.get("rating_count") or 0))
        out.append(f"Best rated: {F.short_name(hi)} ({F.rating(hi)}).")
    return " ".join(out) or None
