"""Relaxation (docs/04-retrieval-ranking.md, "Relaxation: never return nothing"): when too few products survive,
the engine walks these steps in order and searches again. Each step says what changed so the reply can say it too.

Each yield is (step, plan_variant, use_soft, price_slack, message):
  use_soft     apply plan_variant.soft_filters as filters (steps 0-1); later steps carry them as boosts
  price_slack  share added to plan_variant.price.max_inr when filtering; the plan keeps the real budget so
               price_fit still prefers products inside it
Steps that would change nothing are skipped. The input plan is never mutated.
"""

from collections.abc import Iterator

from backend.app.retrieve.plan import QueryPlan
from backend.app.retrieve.rank import inr

# Shade -> family. Same table as scripts/catalog/s38_catalog.py, which wrote color_family.
FAMILY = {"navy": "blue", "sky blue": "blue", "maroon": "red", "cream": "white", "olive": "green", "teal": "green",
          "lavender": "purple", "tan": "brown", "beige": "brown", "peach": "orange", "silver": "grey"}


def _merge(d: dict, field: str, values: list) -> None:
    d[field] = list(dict.fromkeys((d.get(field) or []) + list(values)))


def relaxation_steps(plan: QueryPlan, cfg: dict) -> Iterator[tuple[int, QueryPlan, bool, float, str | None]]:
    p = plan.model_copy(deep=True)
    yield 0, p, True, 0.0, None

    # 1: exact shade -> its family (navy and denim count as blue)
    if p.soft_filters.get("colors"):
        p = p.model_copy(deep=True)
        shades = p.soft_filters.pop("colors")
        _merge(p.soft_filters, "color_family", [FAMILY.get(c.lower(), c.lower()) for c in shades])
        yield 1, p, True, 0.0, None

    # 2: soft filters stop filtering and only score (exact values from the original plan, so shades still count)
    if plan.soft_filters:
        p = p.model_copy(deep=True)
        for field, values in plan.soft_filters.items():
            _merge(p.boosts, field, values)
        p.soft_filters = {}
        yield 2, p, False, 0.0, "Showing close matches"

    # 3: a stated budget is raised, never silently
    slack = 0.0
    if p.price.max_inr and p.price.filter and p.price.relax:
        slack = cfg["relaxation"]["budget_raise"]
        yield 3, p.model_copy(deep=True), False, slack, f"A few are slightly over ₹{inr(p.price.max_inr)}"

    # 4: category one level up (jeans -> its category_l1)
    if "category_l2" in p.hard_filters:
        p = p.model_copy(deep=True)
        del p.hard_filters["category_l2"]
        yield 4, p, False, slack, "No exact matches. Showing similar items"

    # 5: only category_l1 (and the raised budget) left; rank by relevance
    keep = {k: v for k, v in p.hard_filters.items() if k == "category_l1"}
    if keep != p.hard_filters or p.boosts or p.soft_filters:
        p = p.model_copy(deep=True)
        p.hard_filters, p.boosts, p.soft_filters = keep, {}, {}
        yield 5, p, False, slack, "Closest we have"
