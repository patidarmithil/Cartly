"""G1, the hand-written test set (Phase 5, step 5.3): the source is valid, it never leaks into training, and
the relevance rule behaves.

The overlap check reads data/laya/*.jsonl and is skipped when it is missing. The catalog match counts live in
eval/g1.py, not here, because they need the full catalog.
"""

import collections
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

import g1  # noqa: E402

SRC = g1.load_source()


def test_every_entry_is_valid():
    errors = [(e["_where"], e.get("q"), m) for e in SRC for m in g1.check(e)]
    assert not errors


def test_messages_are_unique():
    dup = [q for q, n in collections.Counter(g1.norm(e["q"]) for e in SRC).items() if n > 1]
    assert not dup


def test_size_and_spread():
    assert len(SRC) >= 300
    hi = sum(e.get("lang") == "hi" for e in SRC)
    assert hi >= 100
    per_group = collections.Counter(e["c"] for e in SRC)
    assert all(per_group[grp] >= 10 for grp in g1.GROUPS)
    intents = collections.Counter(e["i"] for e in SRC)
    assert all(intents[i] >= 10 for i in g1.INTENTS)
    roles = collections.Counter(e.get("b", "no_brand") for e in SRC)
    assert all(roles[r] >= 10 for r in g1.ROLES)


@pytest.mark.skipif(not (g1.LAYA / "train.jsonl").exists(), reason="data/laya not built")
def test_no_g1_message_is_in_the_training_data():
    train = g1.training_messages()
    assert not [e["q"] for e in SRC if g1.norm(e["q"]) in train]


def test_nothing_that_builds_training_data_reads_g1():
    for path in (ROOT / "scripts").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "eval/g1" not in text and "eval\\g1" not in text and "g1.jsonl" not in text, path


def test_grade():
    rel = {"g": ["footwear"], "t": ["shoe|sneaker"], "max": 3000, "color": ["black"], "soft": ["color"]}
    shoe = {"category_l1": "footwear", "title": "Campus Men's Running Shoes", "price_inr": 1499,
            "color_family": ["black", "white"]}
    assert g1.grade(shoe, rel) == 2
    assert g1.grade({**shoe, "color_family": ["blue"]}, rel) == 1          # soft key missed
    assert g1.grade({**shoe, "price_inr": 3500}, rel) == 0                 # over budget
    assert g1.grade({**shoe, "price_inr": None}, rel) == 0                 # no price fails a budget
    assert g1.grade({**shoe, "category_l1": "sports"}, rel) == 0
    assert g1.grade({**shoe, "title": "Shoe Rack 4 Shelves"}, {**rel, "tn": ["rack"]}) == 0


def test_gender_and_brand_keys():
    p = {"category_l1": "mens_clothing", "title": "jeans", "gender": "unisex", "brand_key": "levi's"}
    assert g1.key_ok("gender", "men", p)
    assert not g1.key_ok("gender", "kids", p)
    assert g1.key_ok("brand", ["levi's"], p)
    assert g1.key_ok("diet", ["veg"], {"diet": ["veg", "organic"]})
    assert not g1.key_ok("diet", ["veg", "vegan"], {"diet": ["veg"]})
    assert g1.key_ok("material_not", ["leather"], {"material": ["cotton"]})
    assert g1.key_ok("topics", "financ", {"topics": ["personal finance"], "genre": None})
