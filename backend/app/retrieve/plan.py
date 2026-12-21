"""The query plan (docs/04-retrieval-ranking.md, step 1). Everything downstream reads only this.

Filter dicts map a payload field to a list of allowed values, for example {"category_l1": ["footwear"]}.
Field names are the payload keys listed in backend/app/retrieve/payload.py. String values are compared
lower-case for the *_key fields (brand_key, author_key) and as stored for the rest.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


class Price(BaseModel):
    max_inr: float | None = None
    min_inr: float | None = None
    # Laya's budget_strictness (step 5.7): filter False makes the budget a ranking preference only (price_fit);
    # relax False keeps relaxation from raising it.
    filter: bool = True
    relax: bool = True


class Anchor(BaseModel):
    asin: str
    use: Literal["image", "text", "both"] = "both"


class Weights(BaseModel):
    img: float = 0.30
    txt: float = 0.45
    sparse: float = 0.25


class QueryPlan(BaseModel):
    intent: str = "new_search"
    search_text: str = ""
    hard_filters: dict[str, list[str]] = Field(default_factory=dict)
    soft_filters: dict[str, list[str]] = Field(default_factory=dict)
    boosts: dict[str, list[str]] = Field(default_factory=dict)
    exclude: dict[str, list[str]] = Field(default_factory=dict)
    profile: str | None = None        # a key of config/category_profiles.yaml; None means "default" preset
    price: Price = Field(default_factory=Price)
    anchor: Anchor | None = None
    weights: Weights | None = None    # None: taken from the profile, else the "default" preset
    sort: Literal["relevance", "price_asc", "price_desc", "rating", "popularity"] = "relevance"
    page: int = 1
    # Constraints on fields Qdrant does not index (specs, sizes, fits, age, book and digital slots, excluded
    # materials), from the rule parser (backend/app/understand/planner.py). Search ignores them; the ranker
    # reads them from Phase 5.8.
    slots: dict[str, Any] = Field(default_factory=dict)
