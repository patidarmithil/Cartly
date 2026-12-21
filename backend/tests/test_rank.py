"""Ranking layer tests on synthetic candidates (no Qdrant, no models)."""

import numpy as np
import pytest

from backend.app import config
from backend.app.retrieve.plan import Price, QueryPlan, Weights
from backend.app.retrieve.profiles import get_profile, weights_for
from backend.app.retrieve.rank import (_price_fit, count_str, diversify, inr, known_item, rank, reasons,
                                       unit_price_str)
from backend.app.retrieve.relax import relaxation_steps

CFG = config.retrieval()


def cand(asin, fused=0.5, vec=None, **payload):
    p = {"asin": asin, "category_l1": "footwear", "title": f"Product {asin}", "brand": None, "brand_key": None,
         "author_key": None, "price_inr": 1000.0, "rating": 4.0, "rating_count": 100, "quality_score": 4.0,
         "popularity": 0.5, "has_image": True, "text_source": "generated", "caption": "a shoe",
         "colors": [], "color_family": [], "logo_brands": [], "topics": []}
    p.update(payload)
    if p.get("brand") and not payload.get("brand_key"):
        p["brand_key"] = p["brand"].lower()
    return {"id": 0, "asin": asin, "payload": p, "fused": fused, "ranks": {}, "img_vec": vec}


def by_asin(ranked):
    return {r["asin"]: r for r in ranked}


# ---------- features ----------

def test_fused_scaled_0_1():
    out = by_asin(rank([cand("a", 0.02), cand("b", 0.03), cand("c", 0.04)], QueryPlan()))
    assert out["a"]["features"]["relevance"] == 0.0
    assert out["b"]["features"]["relevance"] == pytest.approx(0.5)
    assert out["c"]["features"]["relevance"] == 1.0
    assert by_asin(rank([cand("x", 0.3)], QueryPlan()))["x"]["features"]["relevance"] == 1.0


def test_budget_price_fit_shape():
    pf, plan = CFG["ranker"]["price_fit"], QueryPlan(price=Price(max_inr=3000))
    fit = lambda price: _price_fit({"price_inr": price}, plan, pf)
    assert fit(1800) == fit(3000) == 1.0               # 60-100% of budget
    assert 0.6 <= fit(300) < fit(1500) < 1.0           # cheaper falls off gently
    assert 0 < fit(3200) < 1.0                         # just over
    assert fit(3450) == pytest.approx(0.0, abs=1e-9)   # 15% over
    assert fit(4000) == 0.0
    assert _price_fit({"price_inr": None}, plan, pf) == 0.0


def test_no_price_neutral_without_budget():
    pf = CFG["ranker"]["price_fit"]
    assert _price_fit({"price_inr": None, "value": None}, QueryPlan(), pf) == pf["no_price"]
    assert _price_fit({"price_inr": 500, "value": 0.8}, QueryPlan(), pf) == 0.8


def test_logo_two_source_credit():
    plan = QueryPlan(boosts={"logo_brands": ["nike"]})
    out = by_asin(rank([
        cand("both", logo_brands=["nike"], title="Nike Air running shoe"),
        cand("vision", logo_brands=["nike"], title="Running shoe"),
        cand("title", title="Nike style running shoe"),
        cand("none", title="Running shoe"),
    ], plan))
    assert out["both"]["features"]["attribute_match"] == 1.0
    assert out["vision"]["features"]["attribute_match"] == 0.6
    assert out["title"]["features"]["attribute_match"] == 0.6
    assert out["none"]["features"]["attribute_match"] == 0.0
    assert "Nike logo detected" in out["vision"]["reasons"]
    assert not any("logo" in r for r in out["title"]["reasons"])


def test_attribute_match_list_overlap_and_case():
    plan = QueryPlan(soft_filters={"color_family": ["Blue"]}, boosts={"pattern": ["solid"]})
    out = by_asin(rank([cand("a", color_family=["red", "blue"], pattern="solid"),
                        cand("b", color_family=["red"], pattern="solid")], plan))
    assert out["a"]["features"]["attribute_match"] == 1.0
    assert out["b"]["features"]["attribute_match"] == 0.5
    assert out["a"]["reasons"][0] == "blue"


def test_grocery_unit_price_replaces_price_fit():
    g = dict(category_l1="grocery", unit_price_per="kg")
    out = by_asin(rank([cand("cheap", unit_price=200.0, **g), cand("mid", unit_price=300.0, **g),
                        cand("dear", unit_price=400.0, **g)], QueryPlan(profile="grocery")))
    assert [out[a]["features"]["price_fit"] for a in ("cheap", "mid", "dear")] == [1.0, 0.5, 0.0]
    assert "₹200 per kg" in out["cheap"]["reasons"]


def test_missing_image_penalty_only_visual():
    vis = by_asin(rank([cand("a", has_image=False)], QueryPlan()))["a"]["features"]["penalty"]
    mini = by_asin(rank([cand("a", has_image=False, category_l1="grocery")], QueryPlan()))["a"]["features"]["penalty"]
    assert vis > 0 and mini == 0


# ---------- sort modes ----------

def test_sort_modes_reorder_top_and_no_price_last():
    cands = [cand(f"p{i}", 1.0 - i * 0.01, price_inr=float(1000 + 100 * (i % 5)), rating=3.5 + 0.1 * i)
             for i in range(14)]
    cands.append(cand("noprice", 0.995, price_inr=None))
    asc = rank(cands, QueryPlan(sort="price_asc"))
    prices = [r["payload"]["price_inr"] for r in asc]
    cut = prices.index(None)                       # the reordered top block ends with the no-price product
    assert cut >= 11 and prices[:cut] == sorted(prices[:cut])
    assert len(asc) == len(cands)                  # the tail is kept, in score order
    desc = rank(cands, QueryPlan(sort="price_desc"))
    assert desc[0]["payload"]["price_inr"] == 1400.0
    ratings = [r["payload"]["rating"] for r in rank(cands, QueryPlan(sort="rating"))[:12]]
    assert ratings == sorted(ratings, reverse=True)
    assert rank(cands, QueryPlan(sort="relevance"))[0]["asin"] == "p0"


# ---------- variety ----------

def test_brand_cap_defers_not_drops():
    cands = [cand(f"n{i}", 1 - i * 0.01, brand="Nike") for i in range(5)] + \
            [cand(f"o{i}", 0.5 - i * 0.01, brand=f"Other{i}") for i in range(3)]
    out = diversify(rank(cands, QueryPlan()), CFG, "footwear", shown=6)
    asins = [r["asin"] for r in out]
    assert len(out) == 8
    assert [a for a in asins[:6] if a.startswith("n")] == ["n0", "n1", "n2"]
    assert set(asins[6:]) == {"n3", "n4"}


def test_grocery_brand_cap_two():
    cands = [cand(f"g{i}", 1 - i * 0.01, brand="Tata", category_l1="grocery") for i in range(3)] + \
            [cand("x", 0.1, brand="Amul", category_l1="grocery")]
    out = diversify(rank(cands, QueryPlan(profile="grocery")), CFG, "grocery", shown=3)
    assert [r["asin"] for r in out] == ["g0", "g1", "x", "g2"]


def test_books_author_cap():
    cands = [cand(f"b{i}", 1 - i * 0.01, category_l1="books", author="Ruskin Bond", author_key="ruskin bond")
             for i in range(4)] + [cand("other", 0.1, category_l1="books", author="R K Narayan",
                                        author_key="r k narayan")]
    out = diversify(rank(cands, QueryPlan(profile="books")), CFG, "books", shown=3)
    assert [r["asin"] for r in out] == ["b0", "b1", "other", "b2", "b3"]
    assert "by Ruskin Bond" in out[0]["reasons"]


def test_near_duplicate_defer_and_penalty():
    v = np.ones(8, dtype=np.float32)
    w = v.copy()
    w[0] = 1.05                                   # cosine ~0.999
    u = np.eye(8, dtype=np.float32)[0]
    cands = [cand("a", 1.0, brand="A"), cand("dup", 0.9, brand="B"), cand("c", 0.5, brand="C"),
             cand("t1", 0.4, brand="D", title="Same Title!"), cand("t2", 0.3, brand="E", title="same  title")]
    ranked = rank(cands, QueryPlan())
    before = by_asin(ranked)["dup"]["score"]
    out = diversify(ranked, CFG, "footwear", {"a": v, "dup": w, "c": u}, shown=3)
    asins = [r["asin"] for r in out]
    assert asins[:3] == ["a", "c", "t1"] and set(asins[3:]) == {"dup", "t2"}
    d = by_asin(out)["dup"]
    assert d["features"]["near_duplicate"] and d["score"] < before


# ---------- reasons ----------

def test_count_and_money_formats():
    assert [count_str(n) for n in (950, 1000, 1234, 12000, 12499, 999_999, 1_100_000)] == \
        ["950", "1k", "1.2k", "12k", "12k", "1M", "1.1M"]
    assert inr(3000) == "3,000" and inr(125000) == "1,25,000" and inr(999) == "999"
    assert unit_price_str(123.4, "kg") == "₹123 per kg"
    assert unit_price_str(4.5, "100 g") == "₹4.5 per 100 g"


def test_reasons_rating_budget_and_limit():
    plan = QueryPlan(price=Price(max_inr=3000), soft_filters={"colors": ["navy"]}, boosts={"brand_key": ["nike"]})
    r = by_asin(rank([cand("a", brand="Nike", colors=["navy"], price_inr=2500.0, rating=4.3,
                           rating_count=12000)], plan))["a"]
    assert r["reasons"] == ["navy", "Nike", "within budget"]
    r2 = by_asin(rank([cand("b", rating=4.3, rating_count=12000)], QueryPlan()))["b"]
    assert r2["reasons"] == ["4.3★ from 12k ratings"]
    r3 = by_asin(rank([cand("c", rating=4.6, rating_count=40)], QueryPlan()))["c"]
    assert r3["reasons"] == []                     # too few ratings to quote
    assert reasons(r2, QueryPlan()) == r2["reasons"]


# ---------- known item ----------

def test_known_item():
    assert known_item([(1, 30.0), (2, 12.0)], "rich dad poor dad", CFG) == 1
    assert known_item([(1, 30.0), (2, 25.0)], "rich dad poor dad", CFG) is None
    assert known_item([(1, 30.0), (2, 12.0)], "a very long query with many words in it", CFG) is None
    assert known_item([], "x", CFG) is None


# ---------- relaxation ----------

def test_relaxation_order_and_messages():
    plan = QueryPlan(hard_filters={"category_l1": ["mens_clothing"], "category_l2": ["jeans"], "gender": ["men"]},
                     soft_filters={"colors": ["navy"]}, price=Price(max_inr=3000))
    steps = list(relaxation_steps(plan, CFG))
    assert [s[0] for s in steps] == [0, 1, 2, 3, 4, 5]
    assert steps[1][1].soft_filters == {"color_family": ["blue"]}
    assert steps[2][1].boosts == {"colors": ["navy"]} and steps[2][2] is False
    assert [s[4] for s in steps] == [None, None, "Showing close matches", "A few are slightly over ₹3,000",
                                     "No exact matches. Showing similar items", "Closest we have"]
    assert steps[3][3] == pytest.approx(0.15) and steps[5][3] == pytest.approx(0.15)
    assert steps[5][1].hard_filters == {"category_l1": ["mens_clothing"]}
    assert steps[5][1].price.max_inr == 3000
    assert plan.soft_filters == {"colors": ["navy"]} and "category_l2" in plan.hard_filters   # not mutated


def test_relaxation_skips_noop_steps():
    plan = QueryPlan(hard_filters={"category_l1": ["books"]}, soft_filters={"color_family": ["blue"]})
    assert [s[0] for s in relaxation_steps(plan, CFG)] == [0, 2, 5]
    bare = QueryPlan(hard_filters={"category_l1": ["books"]})
    assert [s[0] for s in relaxation_steps(bare, CFG)] == [0]


# ---------- profiles ----------

def test_weights_for_minimal_and_fallbacks():
    presets = CFG["presets"]
    assert weights_for(QueryPlan(profile="books"), presets)["img"] == 0.0
    forced = weights_for(QueryPlan(profile="grocery", weights=Weights(img=0.3, txt=0.4, sparse=0.3)), presets)
    assert forced == {"img": 0.0, "txt": 0.4, "sparse": 0.3}
    assert weights_for(QueryPlan(profile="footwear"), presets) == {"img": 0.40, "txt": 0.40, "sparse": 0.20}
    assert weights_for(QueryPlan(), presets) == presets["default"]


def test_profile_merged_over_defaults():
    p = get_profile("footwear")
    assert p["rank"]["max_per_brand"] == 3 and p["rank"]["imageless_penalty"] == 0.15
    assert "price" in p["hard_by_default"] and "gender" in p["hard_by_default"]
    assert get_profile(None)["key"] is None


def test_accessory_of_the_asked_device_goes_below_the_device():
    from backend.app.retrieve.rank import _accessory_for, _device_types
    plan = QueryPlan(search_text="laptop", boosts={"type": ["laptop"]})
    assert _device_types(plan) == {"laptop"}
    assert _device_types(QueryPlan(search_text="x", boosts={"type": ["laptop bag"]})) == set()
    dev = {"laptop"}
    assert _accessory_for({"attrs": {"type": "adapter"}}, dev)
    assert not _accessory_for({"attrs": {"type": "laptop"}}, dev)
    assert _accessory_for({"title": "Wildcraft Laptop Bag 15.6 inch"}, dev)
    assert _accessory_for({"title": "Adjustable Stand for Laptop, Aluminium"}, dev)
    assert not _accessory_for({"title": "HP 15s Laptop, Intel i5, 16GB, 512GB SSD, Backlit Keyboard"}, dev)
    ends = [cand("HI", fused=1.0, category_l1="audio"), cand("LO", fused=0.0, category_l1="audio")]
    cands = ends + [cand("BAG", fused=0.65, category_l1="laptops_computers", title="Laptop Bag Waterproof", attrs={}),
                    cand("LAP", fused=0.6, category_l1="laptops_computers", title="Lenovo IdeaPad Laptop", attrs={})]
    order = [r["asin"] for r in rank(cands, plan)]
    assert order.index("LAP") < order.index("BAG")
    # a profile without the rule keeps fused order
    other = [cand("BAG", fused=0.9, category_l1="bags_watches_accessories", title="Laptop Bag", attrs={}),
             cand("LAP", fused=0.6, category_l1="laptops_computers", title="Lenovo IdeaPad Laptop", attrs={})]
    assert rank(other, plan)[0]["asin"] == "BAG"


def test_device_ask_keeps_accessory_categories_out_until_relaxed():
    from backend.app.retrieve.search import accessory_exclusion, build_filter
    cfg = config.retrieval()
    assert "Cases & Covers" in accessory_exclusion("phone under 15000 with best camera", cfg)["l2"]
    assert accessory_exclusion("6gb 128gb 6000mah phone", cfg)          # a spec noun is not an accessory ask
    for q in ("oneplus nord 3 ka cover", "phone charger", "laptop bag", "tv stand", "power bank 20000mah",
              "red saree for wedding", "soundbar for a 43 inch tv", "laptop ke liye 2 saal ka antivirus",
              "do any of these work with an iphone?", "will my 15.6 inch laptop fit in it?", "spiral notebook"):
        assert accessory_exclusion(q, cfg) == {}, q
    assert accessory_exclusion("antivirus laptop", cfg, "digital") == {}     # the plan's group wins
    assert accessory_exclusion("laptop for coding", cfg, "laptops_computers")
    plan = QueryPlan(search_text="iphone")
    dev = accessory_exclusion("iphone", cfg)
    assert dev["groups"] == ["mobiles"]
    flt = build_filter(plan, use_soft=True, device=dev)
    assert flt.must and len(flt.must_not) == 2
    assert build_filter(plan, use_soft=False, device=dev) is None     # relaxed with the soft filters
