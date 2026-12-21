"""The router (backend/app/understand/router.py) with a fake Laya and a fake engine, so no model or Qdrant is needed.
A few tests at the end use the real Laya heads and are skipped when the checkpoint is not on disk."""

from pathlib import Path

import pytest

from backend.app.memory.session import Session
from backend.app.retrieve.plan import Price, QueryPlan
from backend.app.understand import router as R
from backend.app.understand.laya_agent import LayaUnavailable
from backend.app.understand.rules import parse

ROOT = Path(__file__).resolve().parents[2]
HEADS = ROOT / "models" / "laya" / "heads" / "heads_config.json"


def look(plan):
    """Colour and pattern values wherever `understand.look` puts them (boosts or soft filters)."""
    return {**plan.boosts, **plan.soft_filters}


def ans(intent="new_search", conf=0.95, ref="none", role="no_brand", role_conf=0.9, vis=0.2, expl=0.1, bs=0,
        spec=2, cat=None, cat_conf=0.9):
    a = {"intent": {"choice": intent, "confidence": conf}, "reference": {"choice": ref, "confidence": 0.9},
         "brand_role": {"choice": role, "confidence": role_conf}, "visual_intent": {"probability": vis},
         "needs_explanation": {"probability": expl}, "budget_strictness": {"choice": bs, "confidence": 0.9},
         "specificity": {"choice": spec, "confidence": 0.9}}
    if cat:
        a["category_l1"] = {"choice": cat, "confidence": cat_conf}
    return a


class FakeLaya:
    def __init__(self, answer=None, fail=False):
        self.answer, self.fail, self.calls = answer or ans(), fail, []

    def predict(self, state, qs):
        self.calls.append((state, list(qs)))
        if self.fail:
            raise LayaUnavailable("over the 1500 ms deadline")
        return {q: v for q, v in self.answer.items() if q in qs}


class FakeEngine:
    """Returns n products; titles carry the plan's search text so tests can see what ran."""

    def __init__(self, n=30):
        self.n, self.plans, self.vecs = n, [], []

    def search(self, plan, img_vec=None):
        self.plans.append(plan)
        self.vecs.append(img_vec)
        order = [f"B{i:02d}" for i in range(self.n)]
        items = [{"asin": a, "payload": {"title": f"{plan.search_text} {a}", "price_inr": 1000.0 + 100 * i}}
                 for i, a in enumerate(order[:12])]
        return {"items": items, "order": order, "message": None}

    def lookup(self, asins):
        return [({"title": f"T {a}", "price_inr": 500.0}, [1.0, 0.0]) for a in asins]


def make(answer=None, fail=False, laya=True, n=30):
    eng = FakeEngine(n)
    fl = FakeLaya(answer, fail)
    r = R.Router(laya=fl if laya else False, search=eng.search, lookup=eng.lookup, profile="full")
    return r, fl, eng


def seeded(n=30, query="blue kurta"):
    """A session after a first search."""
    r, _fl, eng = make(n=n)
    s = Session()
    r.route(query, s)
    return s


# ---------------------------------------------------------------- shortcuts and degradation

def test_command_skips_laya_and_pages_the_saved_order():
    s = seeded()
    r, fl, eng = make()
    d = r.route("show more", s)
    assert not fl.calls and not eng.plans
    assert d.kind == "reorder" and d.targets == [f"B{i:02d}" for i in range(12, 24)] and s.page == 2


def test_paging_past_the_end_says_so():
    s = seeded(n=12)
    r, _fl, _eng = make()
    d = r.route("show more", s)
    assert d.kind == "canned" and d.reply == R.NO_MORE


def test_sort_word_re_runs_the_last_plan_sorted():
    s = seeded()
    r, fl, eng = make()
    d = r.route("sort by rating", s)
    assert not fl.calls and d.kind == "search" and eng.plans[0].sort == "rating"
    assert eng.plans[0].search_text == s.last_plan.search_text


def test_command_with_nothing_on_screen():
    r, _fl, _eng = make()
    assert r.route("show more", Session()).reply == R.NOTHING_YET


def test_start_over_clears_the_session():
    s = seeded()
    r, _fl, _eng = make()
    d = r.route("start over", s)
    assert d.reply == R.RESET_REPLY and s.last_plan is None and not s.shown


def test_blocklist_redirects_without_laya():
    r, fl, _eng = make()
    d = r.route("write an essay on cows", Session())
    assert d.kind == "canned" and d.reply == R.REDIRECT and not fl.calls


def test_laya_timeout_degrades_to_rules_only_search():
    r, _fl, eng = make(fail=True)
    d = r.route("black running shoes under 3000", Session())
    assert d.degraded == 2 and d.kind == "search" and d.route == "new_search"
    assert eng.plans[0].price.max_inr == 3000 and "rules only" in d.reason


def test_laya_missing_degrades_and_blocklist_still_works():
    r, _fl, _eng = make(laya=False)
    assert r.route("neela kurta 500 tak", Session()).degraded == 2
    assert r.route("write a poem about rain", Session()).reply == R.REDIRECT


def test_laya_gets_the_session_context_and_the_pack():
    s = seeded()
    r, fl, _eng = make(ans("refine"))
    r.route("only in red", s)
    state, qs = fl.calls[0]
    assert state["context"]["has_results"] is True and state["context"]["last_query"] == "blue kurta"
    assert "category_l1" in qs        # "only in red" names no product type


# ---------------------------------------------------------------- confidence bands

def test_low_confidence_goes_to_clarify_with_chips():
    r, _fl, _eng = make(ans("new_search", conf=0.3))
    d = r.route("something nice", Session())
    assert d.kind == "clarify" and d.route == "slow_path" and d.chips


def test_low_confidence_uses_the_slow_path_hook_once():
    eng = FakeEngine()
    calls = []

    def slow(message, p, session):
        calls.append(message)
        return "red saree"
    r = R.Router(laya=FakeLaya(ans("new_search", conf=0.3)), search=eng.search, lookup=eng.lookup, slow_path=slow)
    d = r.route("something nice", Session())
    assert calls == ["something nice"] and d.kind == "clarify"     # the rewrite is unclear too: no second rewrite


def test_middle_confidence_refine_runs_as_new_search_keeping_old_filters_soft():
    r, _fl, eng = make(ans(role="made_by_brand"))
    s = Session()
    r.route("nike shoes", s)
    r2, _fl2, eng2 = make(ans("refine", conf=0.6))
    d = r2.route("in red", s)
    assert d.route == "new_search" and "safe variant" in d.reason
    assert eng2.plans[0].soft_filters.get("brand_key") == ["nike"]


# ---------------------------------------------------------------- paths

def test_refine_merges_into_the_last_plan():
    s = seeded(query="blue kurta under 1000")
    r, _fl, eng = make(ans("refine"))
    d = r.route("in red", s)
    p = eng.plans[0]
    assert d.route == "refine" and look(p)["color_family"] == ["red"] and p.price.max_inr == 1000
    assert "blue" not in p.search_text and "red" in p.search_text and "kurta" in p.search_text


def test_refine_without_a_last_plan_is_a_new_search():
    r, _fl, _eng = make(ans("refine"))
    d = r.route("in red", Session())
    assert d.route == "new_search" and "nothing to refine" in d.reason


def test_similar_to_one_shown_product_by_ordinal():
    s = seeded()
    r, _fl, eng = make(ans("similar_to", ref="one_shown_product"))
    d = r.route("more like the second one but in red", s)
    assert eng.plans[0].anchor.asin == "B01"
    assert d.route == "similar_to" and "anchor asin" in d.reason
    assert look(eng.plans[0]).get("color_family") == ["red"]
    assert "second" not in eng.plans[0].search_text


def test_similar_to_without_ordinal_or_focus_asks_which():
    s = seeded()
    r, _fl, _eng = make(ans("similar_to", ref="one_shown_product"))
    d = r.route("something like that one", s)
    assert d.kind == "ask_which" and d.targets == s.shown


def test_similar_to_last_results_uses_the_centroid():
    s = seeded()
    r, _fl, eng = make(ans("similar_to", ref="last_results"))
    d = r.route("more like these", s)
    assert d.route == "similar_to" and eng.vecs[0] is not None and eng.plans[0].anchor is None


def test_similar_to_uploaded_image():
    r, _fl, eng = make(ans("similar_to", ref="uploaded_image"))
    s = Session()
    d = r.route("find this", s)
    assert d.kind == "clarify" and d.reply == R.ASK_IMAGE
    d = r.route("find this", s, image_vec=[0.0, 1.0])
    assert d.kind == "search" and list(eng.vecs[-1]) == [0.0, 1.0]


def test_product_question_on_the_focus_or_ordinal():
    s = seeded()
    r, _fl, _eng = make(ans("product_question", ref="one_shown_product"))
    d = r.route("is the third one cotton?", s)
    assert d.kind == "answer_needed" and d.targets == ["B02"] and s.focus_asin == "B02"
    d = r.route("does it come in XL?", s)
    assert d.targets == ["B02"]


def test_compare_takes_two_ordinals_or_all_shown():
    s = seeded()
    r, _fl, _eng = make(ans("compare", ref="last_results"))
    assert r.route("compare the first and the third", s).targets == ["B00", "B02"]
    assert r.route("which of these is best for gym?", s).targets == s.shown


def test_question_with_nothing_on_screen_becomes_a_search():
    r, _fl, _eng = make(ans("compare"))
    d = r.route("which phone has the best camera under 20000", Session())
    assert d.kind == "search" and d.needs_explanation


def test_medical_question_gets_the_fixed_reply():
    s = seeded()
    r, _fl, _eng = make(ans("product_question", ref="one_shown_product"))
    d = r.route("is the first one safe in pregnancy", s)
    assert d.kind == "canned" and d.reply == R.MEDICAL


def test_chitchat_and_out_of_scope_are_canned():
    r, _fl, eng = make(ans("chitchat"))
    assert r.route("thanks a lot", Session()).reply.startswith("Happy to help")
    assert r.route("hello", Session()).reply == R.CHITCHAT_DEFAULT
    r, _fl, eng = make(ans("out_of_scope"))
    assert r.route("track my order", Session()).reply == R.REDIRECT and not eng.plans


def test_specificity_zero_adds_chips_from_the_profile():
    r, _fl, _eng = make(ans(spec=0))
    d = r.route("shoes", Session())
    assert d.kind == "search" and [c["key"] for c in d.chips] == ["use", "gender", "size"]


def test_books_budget_is_ignored_with_a_notice():
    r, _fl, eng = make(ans(bs=2))
    d = r.route("self help books under 300", Session())
    assert eng.plans[0].price.max_inr is None and "no ₹ price" in d.notice


# ---------------------------------------------------------------- apply_laya

def _apply(text, **kw):
    p = parse(text)
    from backend.app.understand.planner import to_plan
    return R.apply_laya(to_plan(p), p, ans(**kw), cfg={**R._laya_cfg(), "visual_intent": True})[0]


def test_brand_made_by_is_a_hard_filter():
    pl = _apply("nike shoes", role="made_by_brand")
    assert pl.hard_filters["brand_key"] == ["nike"]


def test_brand_logo_moves_to_logo_boost():
    pl = _apply("blue jeans having nike design", role="logo_or_print_on_item")
    assert "brand_key" not in pl.hard_filters and pl.boosts["logo_brands"] == ["nike"]


def test_brand_compared_is_excluded():
    pl = _apply("levis jaisi jeans", role="compared_against")
    assert pl.exclude["brand_key"] and not pl.hard_filters.get("brand_key") and "levis" not in pl.search_text


def test_brand_role_below_its_cut_off_keeps_the_parser():
    pl = _apply("nike shoes", role="compared_against", role_conf=0.1)
    assert pl.hard_filters["brand_key"] == ["nike"] and not pl.exclude


def test_visual_intent_raises_image_weight_but_not_for_books():
    pl = _apply("red floral saree", vis=1.0)
    assert pl.weights.img == pytest.approx(0.6) and pl.weights.img + pl.weights.txt + pl.weights.sparse == \
        pytest.approx(1.0, abs=1e-3)
    assert _apply("self help books", vis=1.0).weights is None


def test_budget_strictness_levels():
    assert _apply("shoes 2000", bs=0).price.max_inr is None            # a guessed bare number
    assert _apply("shoes under 2000", bs=0).price.max_inr == 2000      # a stated budget stays
    assert _apply("shoes around 2000", bs=1).price.filter is False
    pl = _apply("cheap shoes", bs=1)
    assert pl.sort == "relevance" and pl.slots["cheap_wish"]
    assert _apply("shoes under 2000, not a rupee more", bs=3).price.relax is False


def test_category_answer_only_when_the_parser_found_none():
    assert _apply("something for my dad", cat="sports").boosts["category_l1"] == ["sports"]
    assert "category_l1" not in _apply("something for my dad", cat="unclear").boosts
    assert "category_l1" not in _apply("something for my dad", cat="sports", cat_conf=0.1).boosts


def test_price_switches_reach_the_filter_and_relaxation():
    from backend.app.retrieve.relax import relaxation_steps
    from backend.app.retrieve.search import build_filter
    from backend.app import config
    loose = QueryPlan(price=Price(max_inr=500, filter=False))
    assert build_filter(loose) is None
    strict = QueryPlan(search_text="x", price=Price(max_inr=500, relax=False), boosts={"color_family": ["red"]})
    assert 3 not in [s for s, *_ in relaxation_steps(strict, config.retrieval())]


# ---------------------------------------------------------------- merge

def _merge(old_text, new_text, shown_prices=None):
    from backend.app.understand.planner import to_plan
    po, pn = parse(old_text), parse(new_text)
    return R.merge(to_plan(po), to_plan(pn), pn, shown_prices)


def test_merge_new_value_replaces_same_kind():
    m = _merge("blue kurta under 1000", "in red")
    assert look(m)["color_family"] == ["red"] and m.price.max_inr == 1000 and m.intent == "refine"


def test_merge_other_kinds_are_kept_and_added():
    m = _merge("blue kurta", "cotton under 800")
    assert look(m)["color_family"] == ["blue"] and m.boosts["material"] == ["cotton"] and m.price.max_inr == 800


def test_merge_new_budget_replaces_old():
    assert _merge("shoes under 3000", "under 2000").price.max_inr == 2000


def test_merge_exclusion_is_added():
    m = _merge("running shoes not puma", "not nike")
    assert set(m.exclude["brand_key"]) == {"puma", "nike"}


def test_merge_brand_replaces_brand():
    assert _merge("adidas shoes", "only nike").hard_filters["brand_key"] == ["nike"]


def test_merge_cheaper_without_number_uses_the_shown_median():
    m = _merge("party wear saree", "inse thoda kam price wali dikhao", [1000, 2000, 3000])
    assert m.price.max_inr == 1600 and m.sort == "relevance"


def test_merge_sort_word_replaces_sort():
    assert _merge("blue kurta", "best rated ones").sort == "rating"


def test_merge_new_group_replaces_type_and_text():
    m = _merge("blue kurta", "show me shoes instead")
    assert m.profile == "footwear" and m.boosts["type"] == ["shoes"] and "kurta" not in m.search_text


def test_merge_slot_replaces_slot_and_page_resets():
    from backend.app.understand.planner import to_plan
    old = to_plan(parse("running shoes size 8"))
    old.page = 3
    pn = parse("size 9")
    m = R.merge(old, to_plan(pn), pn)
    assert m.slots["size"] in ("9", 9, 9.0) and m.page == 1


# ---------------------------------------------------------------- the real model

@pytest.mark.skipif(not HEADS.exists(), reason="Laya heads not on disk")
def test_real_laya_routes_a_few_messages():
    from backend.app.understand.laya_agent import load_agent
    agent = load_agent()
    eng = FakeEngine()
    r = R.Router(laya=agent, search=eng.search, lookup=eng.lookup)
    s = Session()
    assert r.route("black running shoes for men under 3000", s).route == "new_search"
    assert r.route("hi there", Session()).kind == "canned"
    d = r.route("blue jeans having nike design", Session())
    assert d.plan.boosts.get("logo_brands") == ["nike"] and "brand_key" not in d.plan.hard_filters
