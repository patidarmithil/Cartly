"""Session state and store (backend/app/memory/session.py)."""

import time

from backend.app.memory.session import Session, SessionStore, short_title
from backend.app.understand.state import CONTEXT_KEYS


def _items(n):
    return [{"asin": f"A{i}", "payload": {"title": f"Product {i} (Blue, Large)", "price_inr": 100.0 * (i + 1)}}
            for i in range(n)]


def test_context_has_exactly_the_training_keys():
    s = Session()
    assert tuple(s.context()) == CONTEXT_KEYS
    assert s.context() == {"has_results": False, "last_query": None, "focus_product": None, "has_image": False,
                           "last_intent": None}


def test_results_focus_and_image_reach_the_context():
    s = Session(last_query="blue kurta", last_intent="new_search")
    s.set_results(_items(3), ["A0", "A1", "A2", "A3"])
    s.set_focus("A1")
    s.image_vec = [0.1, 0.2]
    c = s.context()
    assert c["has_results"] and c["has_image"] and c["focus_product"] == "Product 1"
    assert s.shown_prices == [100.0, 200.0, 300.0] and s.result_ids == ["A0", "A1", "A2", "A3"]


def test_short_title_cuts_at_brackets_and_word_count():
    assert short_title("Campus Men's Running Shoes (Black, 8 UK)") == "Campus Men's Running Shoes"
    assert short_title("one two three four five six seven eight") == "one two three four five six"
    assert short_title(None) is None


def test_session_round_trips_as_json():
    s = Session(last_query="x")
    s.set_results(_items(2), None)
    t = Session.model_validate_json(s.model_dump_json())
    assert t.shown == ["A0", "A1"] and t.last_query == "x"


def test_reset_keeps_id_and_turns():
    s = Session(last_query="x")
    s.note_message("hello")
    s.set_results(_items(2), None)
    sid = s.id
    s.reset()
    assert s.id == sid and s.turns == 1 and not s.shown and s.last_query is None


def test_store_evicts_least_recent_over_the_cap():
    st = SessionStore(cap=2)
    a, b = st.get("a"), st.get("b")
    st.get("a")
    st.get("c")
    assert len(st) == 2 and st.get("a") is a
    assert st.get("b") is not b


def test_store_expires_after_ttl():
    st = SessionStore(ttl_s=10)
    s = st.get("x")
    s.last_query = "kurta"
    s.updated_at = time.time() - 11
    assert st.get("x").last_query is None
