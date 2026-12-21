"""Laya question pack, state and training data (Phase 5, step 5.2).

The data checks read data/laya/*.jsonl (built by scripts/understand/build_laya_data.py) and are skipped when it
is missing.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from backend.app.understand import state as st
from backend.app.understand.questions import ALWAYS, GROUPS, QUESTIONS, pack
from backend.app.understand.rules import parse

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/laya"
SPLITS = ("train", "calib", "dev", "dev_unseen")
needs_data = pytest.mark.skipif(not (DATA / "train.jsonl").exists(), reason="data/laya not built")


def test_pack_asks_category_only_when_rules_found_none():
    assert list(pack(True)) == ALWAYS
    assert list(pack(False)) == ALWAYS + ["category_l1"]
    assert QUESTIONS["category_l1"]["criteria"] == GROUPS + ["unclear"]
    assert len(GROUPS) == 18


def test_choice_questions_stay_under_twenty_options():
    for q in QUESTIONS.values():
        if q["type"] == "choice":
            assert len(q["criteria"]) <= 20


def test_state_is_short_and_drops_empty_context():
    s = st.build("kaale joote 2000 se 3000 ke beech", parse("kaale joote 2000 se 3000 ke beech"),
                 {"has_results": False, "last_query": "", "focus_product": None})
    assert s == {"message": "kaale joote 2000 se 3000 ke beech",
                 "found": {"category": "shoes", "color": "black", "budget": "2000-3000"}}


def test_state_keeps_context_in_a_fixed_order():
    s = st.build("only nike", parse("only nike"), {"last_intent": "new_search", "has_results": True,
                                                    "last_query": "running shoes"})
    assert list(s["context"]) == ["has_results", "last_query", "last_intent"]


def rows():
    return [json.loads(line) for s in SPLITS for line in open(DATA / f"{s}.jsonl", encoding="utf-8")]


@needs_data
def test_every_label_is_an_option_of_its_question():
    for r in rows():
        assert set(r["expected"]) <= set(r["questions"])
        for k, v in r["expected"].items():
            q = QUESTIONS[k]
            assert r["questions"][k] == q
            if q["type"] == "choice":
                assert v in q["criteria"], (r["id"], k, v)
            elif q["type"] == "score":
                assert v in range(len(q["criteria"])), (r["id"], k, v)
            else:
                assert isinstance(v, bool)


@needs_data
def test_category_question_matches_run_time():
    for r in rows():
        if "category" not in r["state"]["found"] and r["parser_group"] is None:
            assert "category_l1" in r["questions"]


@needs_data
def test_no_g2_holdout_product_and_no_product_across_splits():
    holdout = set(json.loads((ROOT / "data/eval/g2/holdout_asins.json").read_text(encoding="utf-8")))
    seen = {}
    for r in rows():
        assert r["asin"] not in holdout
        if r["asin"] and r["split"] != "dev_unseen":
            assert seen.setdefault(r["asin"], r["split"]) == r["split"], r["asin"]


@needs_data
def test_unseen_phrase_families_never_reach_train():
    rs = rows()
    unseen = {r["tid"] for r in rs if r["split"] == "dev_unseen"}
    assert unseen and not unseen & {r["tid"] for r in rs if r["split"] == "train"}


@needs_data
def test_balance():
    rs = rows()
    share = Counter(r["intent"] for r in rs)
    assert all(v / len(rs) >= 0.05 for v in share.values()), share
    assert set(share) == set(QUESTIONS["intent"]["criteria"])
    roles = Counter(r["expected"]["brand_role"] for r in rs)
    assert roles["logo_or_print_on_item"] / len(rs) >= 0.05 and roles["compared_against"] / len(rs) >= 0.05
    assert 0.15 <= sum(r["lang"] == "hi" for r in rs) / len(rs) <= 0.35
    assert sum(len(r["expected"]) for r in rs) >= 20000
