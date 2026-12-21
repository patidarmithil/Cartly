"""Rule parser tests (Phase 5, step 5.1): English and Hinglish cases from docs/11-query-cases-by-category.md.

Cases that need brands, authors or the catalog's type counts read <data_dir>/lexicon.json (built by
scripts/understand/build_lexicon.py) and are skipped when it is missing.
"""

import pytest

from backend.app import config
from backend.app.understand.planner import plan_text, to_plan
from backend.app.understand.rules import parse
from backend.app.understand.text import normalize

PROFILE = "full" if (config.data_dir("full") / "lexicon.json").exists() else "lite"
HAS_CATALOG = (config.data_dir(PROFILE) / "lexicon.json").exists()
needs_catalog = pytest.mark.skipif(not HAS_CATALOG, reason="lexicon.json not built")


def P(text):
    return parse(text, PROFILE)


# ---------- normalisation

@pytest.mark.parametrize("text,norm", [
    ("Nike ₹3,000 ke andar, 8GB/128GB!", "nike ₹ 3000 ke andar 8 gb / 128 gb"),
    ("rs.2999 earbuds", "rs 2999 earbuds"),
    ('55" 4K TV', "55 inch 4k tv"),
    ("Levi’s 511", "levi's 511"),
    ("2000-5000", "2000 - 5000"),
])
def test_normalize(text, norm):
    assert normalize(text) == norm


# ---------- budget

@pytest.mark.parametrize("text,lo,hi", [
    ("black running shoes under 3000", None, 3000),
    ("shoes below 3k", None, 3000),
    ("between 2000 and 5000", 2000, 5000),
    ("kurti 500 to 800", 500, 800),
    ("rs 500-1000 tshirt", 500, 1000),
    ("3000 ke andar", None, 3000),
    ("5000 se kam ka phone", None, 5000),
    ("neela kurta 500 tak", None, 500),
    ("kaale joote 2000 se 3000 ke beech", 2000, 3000),
    ("laptop under 2 lakh", None, 200000),
    ("watch 2 hazar ke andar", None, 2000),
    ("headphones above 5000", 5000, None),
    ("papa ke liye gift 2000 ke aas paas", 1600, 2400),
    ("safed sneakers under 2.5k", None, 2500),
    ("₹999 tshirt", None, 999),
])
def test_budget(text, lo, hi):
    p = P(text)
    assert (p.price_min, p.price_max) == (lo, hi)
    assert not p.price_guess


@pytest.mark.parametrize("text,hi", [
    ("3000 se upar bilkul nahi", 3000),
    ("2500 se upar ek rupaya bhi nahi", 2500),
    ("not a rupee over 3000", 3000),
    ("absolutely nothing above 450", 450),
    ("can't go above 3000 for shoes", 3000),
])
def test_denied_above_is_a_strict_cap(text, hi):
    p = P(text)
    assert (p.price_min, p.price_max) == (None, hi)
    assert "nahi" not in p.search_text and "nothing" not in p.search_text


def test_above_with_a_later_negation_stays_a_floor():
    p = P("shoes above 2000 not nike")
    assert p.price_min == 2000 and p.price_max is None


@pytest.mark.parametrize("text", [
    "nike air max 90 white running shoes", "upsc book published in 2019", "22k gold coin 8 gram",
    "i5 12th gen 16GB 512 SSD laptop", "neckband 40 hour battery", "wireless keyboard with 104 keys",
    "redmi note 13 pro", "class 10 maths ncert", "yoga mat 6mm",
])
def test_numbers_that_are_not_budgets(text):
    p = P(text)
    assert p.price_max is None and p.price_min is None


@needs_catalog
def test_bare_number_is_a_guessed_budget():
    p = P("shoes 2000")
    assert p.price_max == 2000 and p.price_guess


@needs_catalog
def test_bare_number_is_face_value_for_gift_cards():
    p = P("Amazon gift card 500")
    assert p.group == "digital" and p.slots["face_value"] == 500 and p.price_max is None


# ---------- category and the head-noun rule

@needs_catalog
@pytest.mark.parametrize("text,group,typ", [
    ("black running shoes", "footwear", "running shoes"),
    ("chappal for daily use", "footwear", "slippers"),
    ("kaale joote", "footwear", "shoes"),
    ("oxidised jhumka", "jewellery", "jhumka"),
    ("red saree for wedding", "womens_clothing", "saree"),
    ("mard ke liye kurta", "mens_clothing", "kurta"),
    ("earbuds with ANC under 2000", "audio", "earbuds"),
    ("55 inch 4K TV", "tv_cameras_wearables", "tv"),
    ("basmati rice 5kg", "grocery", "basmati rice"),
    ("chawal 5 kg", "grocery", "rice"),
    ("hindi novels", "books", "novel"),
    ("seat cover for Swift", "car_bike", "seat cover"),
    ("sunscreen for oily skin SPF 50", "beauty", "sunscreen"),
    ("mobile 15000 ke andar 8gb ram", "mobiles", "smartphone"),
    ("phone with 5000 mah battery and 50 mp camera", "mobiles", "smartphone"),
    ("cover with ring holder", "mobiles", "cover"),
    ("joote office ke liye", "footwear", "shoes"),
])
def test_category(text, group, typ):
    p = P(text)
    assert p.group == group and p.type == typ


@needs_catalog
def test_head_noun_accessory_gets_fits_model():
    p = P("iphone 15 cover")
    assert p.group == "mobiles" and p.type == "cover"
    assert p.slots["fits_model"] == "iphone 15"
    assert "apple" not in p.brands          # Apple does not make the cover


@needs_catalog
def test_phone_model_alone_is_the_phone():
    p = P("redmi note 13 pro")
    assert p.group == "mobiles" and p.type == "smartphone" and p.brands == ["redmi"]


@needs_catalog
def test_ambiguous_type_keeps_both_groups():
    p = P("laptop charger")
    assert p.groups[0] == "laptops_computers" and "mobiles" in p.groups


# ---------- values

@needs_catalog
@pytest.mark.parametrize("text,shades,families", [
    ("neela kurta", ["blue"], ["blue"]),
    ("navy blue shirt", ["navy"], ["blue"]),
    ("laal saree", ["red"], ["red"]),
    ("cream and pink saree", ["cream", "pink"], ["white", "pink"]),
])
def test_colours(text, shades, families):
    p = P(text)
    assert p.colours == shades and p.colour_families == families


def test_colour_words_that_are_not_colours():
    assert P("green tea bags").colours == []
    assert P("black pepper powder").colours == []


@pytest.mark.parametrize("text,gender", [
    ("running shoes for men", "men"),
    ("ladies watch", "women"),
    ("toys for kids", "kids"),
    ("mere bhai ke liye watch", "men"),
    ("gift for mom", "women"),
    ("aurat ke liye saree", "women"),
])
def test_gender(text, gender):
    assert P(text).gender == gender


def test_relation_word_needs_a_cue():
    assert P("bhai koi accha phone dikhao").gender is None


@needs_catalog
@pytest.mark.parametrize("text,slots", [
    ("8GB RAM 128GB 5G phone", {"ram_gb": 8, "storage_gb": 128, "has_5g": True}),
    ("8/128 phone", {"ram_gb": 8, "storage_gb": 128}),
    ("i5 12th gen 16GB 512 SSD laptop", {"processor": "i5", "cpu_gen": 12, "ram_gb": 16, "storage_gb": 512}),
    ("mixer grinder 750 watt 3 jar", {"wattage": 750, "jars": 3}),
    ("yoga mat 6mm", {"thickness_mm": 6}),
    ("diapers size M pack of 50", {"size": "M", "pack_count": 50}),
    ("dumbbells 5kg pair", {"weight_kg": 5}),
    ("basmati rice 5kg", {"pack_weight_g": 5000}),
    ("neckband 40 hour battery", {"battery_hours": {"min": 40}}),
    ("short books under 200 pages", {"pages": {"max": 200}}),
    ("antivirus 1 year 3 devices", {"licence_years": 1, "devices": 3}),
    ("MS Office for Mac", {"platform": "mac"}),
    ("toys for 3 year old", {"age": {"min": 3.0, "max": 3.0}}),
    ("seat cover for Swift", {"fits_vehicle": "swift"}),
    ("sunscreen SPF 50", {"spf": 50}),
    ("paraben free face wash", {"free_from": ["paraben"]}),
    ("TV for a small bedroom", {"screen_inches": {"min": 32, "max": 43, "guess": True}}),
])
def test_slots(text, slots):
    got = P(text).slots
    for k, v in slots.items():
        assert got.get(k) == v, (k, got)


@needs_catalog
@pytest.mark.parametrize("text,diet", [
    ("sugar free biscuits", ["sugar-free"]),
    ("green tea without sugar", ["sugar-free"]),
    ("jain namkeen", ["jain"]),
    ("no onion no garlic snacks", ["jain"]),
    ("vegan protein powder", ["vegan"]),
])
def test_diet(text, diet):
    assert P(text).diet == diet


# ---------- negation

@pytest.mark.parametrize("text,field,value", [
    ("winter jacket not leather", "material", "leather"),
    ("no polyester saree", "material", "polyester"),
    ("shirt but not black", "color_family", "black"),
    ("kurta leather nahi", "material", "leather"),
])
def test_negation(text, field, value):
    p = P(text)
    assert value in p.exclude.get(field, [])
    assert value not in p.search_text


@needs_catalog
def test_negated_brand():
    p = P("shoes nike nahi")
    assert p.exclude.get("brand_key") == ["nike"] and not p.brands


# ---------- brands and their roles

@needs_catalog
@pytest.mark.parametrize("text,field,value", [
    ("boAt earbuds", "brands", "boat"),
    ("blue jeans having nike design", "logo_brands", "nike"),
    ("like nike but cheaper", "brands_compared", "nike"),
    ("apple juice", "brands_soft", "apple"),          # Apple in grocery is the fruit: boost, never a filter
    ("pepe jeans tshirt for men", "brands", "pepe jeans"),
])
def test_brand_roles(text, field, value):
    p = P(text)
    assert value in getattr(p, field)


@needs_catalog
def test_author_and_named_product():
    assert P("books by Morgan Housel").authors == ["morgan housel"]
    p = P("books like Atomic Habits")
    assert p.named_product == "atomic habits" and p.group == "books"
    assert P("phones like the OnePlus Nord").named_product == "oneplus nord"


@pytest.mark.parametrize("text", ["something like this photo", "more like these", "shoes like this one"])
def test_like_this_is_not_a_named_product(text):
    assert P(text).named_product is None


# ---------- commands and whole-message checks

@pytest.mark.parametrize("text,sort,command", [
    ("sort by rating", "rating", None),
    ("sabse sasta wala", "price_asc", None),
    ("sasta wala dikhao", "price_asc", None),
    ("show more", None, "more"),
    ("aur dikhao", None, "more"),
])
def test_command_only(text, sort, command):
    p = P(text)
    assert p.command_only and p.sort == sort and p.command == command


def test_sort_inside_a_search_is_not_command_only():
    p = P("cheapest 1tb ssd")
    assert p.sort == "price_asc" and not p.command_only


def test_off_topic_and_medical():
    assert P("write my essay on pollution").off_topic
    assert P("is this safe in pregnancy?").medical
    assert not P("red saree").off_topic


def test_hinglish_search_text_is_english():
    assert P("neela kurta 500 tak").search_text == "blue kurta"
    assert P("safed sneakers under 2.5k").search_text == "white sneakers"


# ---------- plan

FILTERS = {"category": "filter", "look": "filter", "gender": "filter"}
BOOSTS = {"category": "boost", "look": "boost", "gender": "boost"}


@needs_catalog
def test_plan_boost_mode():
    plan = to_plan(P("mard ke liye neela kurta 1000 ke andar not polyester"), PROFILE, BOOSTS)
    assert plan.boosts["category_l1"] == ["mens_clothing"]
    assert plan.boosts["gender"] == ["men", "unisex"] and plan.boosts["color_family"] == ["blue"]
    assert not plan.soft_filters and "category_l1" not in plan.hard_filters
    assert plan.price.max_inr == 1000
    assert plan.slots["exclude_material"] == ["polyester"]
    assert plan.profile == "mens_clothing"


@needs_catalog
def test_plan_filter_mode():
    plan = to_plan(P("mard ke liye neela kurta 1000 ke andar"), PROFILE, FILTERS)
    assert plan.hard_filters["category_l1"] == ["mens_clothing"]
    assert plan.hard_filters["gender"] == ["men", "unisex"]      # clothing is fully gender-tagged
    assert plan.soft_filters["color_family"] == ["blue"]
    plan = to_plan(P("toys for kids"), PROFILE, FILTERS)
    assert "gender" not in plan.hard_filters and plan.soft_filters["gender"] == ["kids"]


@needs_catalog
def test_plan_brand_always_filters():
    _, plan = plan_text("boAt earbuds under 2000", PROFILE)
    assert plan.hard_filters["brand_key"] == ["boat"] and plan.price.max_inr == 2000


def test_plan_command():
    plan = to_plan(P("sort by rating"), PROFILE)
    assert plan.intent == "sort_or_page" and plan.sort == "rating"


def test_speed():
    P("warm up")
    ms = sorted(P("kaale joote 2000 se 3000 ke beech for men not leather").ms for _ in range(50))
    assert ms[25] < 5.0
