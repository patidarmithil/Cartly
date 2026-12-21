"""Rule parse -> QueryPlan (docs/04-retrieval-ranking.md, step 1), before Laya has a say.

Which list a value goes to:

  hard_filters   a maker brand, an author, a diet claim
  boosts         category_l1, colour, pattern and gender (by default, see below), weak or off-group brands,
                 logo brands, material, occasion, type, a "veg" wish
  exclude        negated values on indexed fields (brand_key, color_family, pattern, diet)
  slots          everything else: specs, sizes, fits, age, book and digital slots, and negated values on fields
                 Qdrant does not index (exclude_material, exclude_type)
  price, sort    budget and sort words

config/retrieval.yaml `understand` can turn category, colour and pattern, and gender back into filters:
category_l1 as a hard filter; colour (family words as color_family, exact shades as colors) and pattern as soft
filters; gender hard where the profile makes it hard and at least 90% of the group carries a gender tag (else a
missing tag would hide the product), soft otherwise. On G2 the boosts kept recall and nDCG@10 that the filters
lost (eval/rules_filters_g2.py); Phase 5.8 re-checks on G1.

Laya (Phase 5.4 onwards) later changes the brand role, intent and weights; this module only reads rules.
"""

from backend.app import config
from backend.app.retrieve.plan import Price, QueryPlan
from backend.app.retrieve.profiles import get_profile
from backend.app.understand import lexicon as lx
from backend.app.understand.rules import RuleParse, parse

INDEXED_EXCLUDE = {"brand_key", "color_family", "colors", "pattern", "diet"}
FAMILY_WORDS = {"black", "white", "blue", "grey", "red", "green", "brown", "gold", "pink", "transparent", "yellow",
                "orange", "multicolour", "purple"}
GENDER_VALUES = {"men": ["men", "unisex"], "women": ["women", "unisex"], "kids": ["kids"], "unisex": ["unisex"]}
HARD_GENDER_COVERAGE = 0.9


def _merge(d: dict, field: str, values: list) -> None:
    d[field] = list(dict.fromkeys((d.get(field) or []) + list(values)))


def to_plan(p: RuleParse, profile: str | None = None, modes: dict | None = None) -> QueryPlan:
    """modes overrides config/retrieval.yaml `understand` ({"category": "filter", ...})."""
    lex = lx.load(profile) if profile else lx.load()
    m = {"category": "boost", "look": "boost", "gender": "boost", **(config.retrieval().get("understand") or {}),
         **(modes or {})}
    hard, soft, boosts, exclude = {}, {}, {}, {}
    slots = dict(p.slots)
    prof = get_profile(p.group)
    if p.groups:
        (hard if m["category"] == "filter" else boosts)["category_l1"] = list(p.groups)
    if p.brands:
        hard["brand_key"] = list(p.brands)
    if p.brands_soft:
        boosts["brand_key"] = list(p.brands_soft)
    if p.logo_brands:
        boosts["logo_brands"] = list(p.logo_brands)
    if p.authors:
        hard["author_key"] = list(p.authors)
    diet = [d for d in p.diet if d != "veg"]
    if diet:
        hard["diet"] = diet
    if "veg" in p.diet:
        boosts["veg_mark"] = ["veg"]
    if p.gender:
        gv = GENDER_VALUES[p.gender]
        is_hard = "gender" in (prof.get("hard_by_default") or []) and \
            lex.gender_coverage.get(p.group or "", 0) >= HARD_GENDER_COVERAGE and p.gender != "unisex"
        if m["gender"] == "filter":
            (hard if is_hard else soft)["gender"] = gv
        else:
            boosts["gender"] = gv
    fams = [f for f, c in zip(p.colour_families, p.colours) if c in FAMILY_WORDS]
    shades = [c for c in p.colours if c not in FAMILY_WORDS]
    look = soft if m["look"] == "filter" else boosts
    if fams:
        _merge(look, "color_family", fams)
    if shades:
        _merge(look, "colors", shades)
    if p.patterns:
        _merge(look, "pattern", p.patterns)
    if p.materials:
        boosts["material"] = list(p.materials)
    if p.occasions:
        boosts["occasion"] = list(p.occasions)
    if p.type and p.group:
        boosts["type"] = [p.type]
    for f, vals in p.exclude.items():
        if f in INDEXED_EXCLUDE:
            exclude[f] = list(vals)
        else:
            slots[f"exclude_{f}"] = list(vals)
    sort = {"price_asc": "price_asc", "price_desc": "price_desc", "rating": "rating",
            "popularity": "popularity"}.get(p.sort or "", "relevance")
    if p.price_guess:
        slots["price_guess"] = True
    if p.named_product:
        slots["named_product"] = p.named_product
    return QueryPlan(
        intent="sort_or_page" if p.command_only else "new_search",
        search_text=p.search_text or p.norm,
        hard_filters=hard, soft_filters=soft, boosts=boosts, exclude=exclude,
        profile=p.group or None,
        price=Price(max_inr=p.price_max, min_inr=p.price_min),
        sort=sort, slots=slots,
    )


def plan_text(text: str, profile: str | None = None) -> tuple[RuleParse, QueryPlan]:
    p = parse(text, profile)
    return p, to_plan(p, profile)
