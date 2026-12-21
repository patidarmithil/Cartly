"""The local API and its SQLite store (backend/app/api/server.py, backend/app/memory/store.py; Phase 7).

The router and the writer are replaced by fakes, so these run without Qdrant, Laya or Qwen.
"""

import io
import json

import pytest
from fastapi.testclient import TestClient

from backend.app.api import server
from backend.app.memory.session import Session, SessionStore
from backend.app.memory.store import Store
from backend.app.understand.router import Decision


def _items(n):
    return [{"asin": f"A{i}", "payload": {"title": f"Shoe {i}", "price_inr": 999.0 + i}, "reasons": ["blue"]}
            for i in range(n)]


class FakeWriter:
    async def for_decision(self, d, s=None):
        yield {"event": "headline", "text": "3 blue shoes."}
        yield {"event": "note", "delta": " The first is cheapest."}
        yield {"event": "note_end"}

    def lookup(self, asins):
        return [{"title": a} for a in asins]


@pytest.fixture
def api(tmp_path, monkeypatch):
    calls = []

    def fake_route(text, s, image_vec=None):
        calls.append({"text": text, "focus": s.focus_asin, "image": image_vec is not None})
        s.note_message(text)
        s.set_results(_items(3), None)
        return Decision("search", "new_search", result={"items": _items(3)}, timings_ms={"search": 12})

    import backend.app.generate.writer as writer
    import backend.app.understand.router as router
    monkeypatch.setattr(router, "route", fake_route)
    monkeypatch.setattr(writer, "get_writer", lambda: FakeWriter())
    st = Store(tmp_path / "cartly.db")
    monkeypatch.setattr(server, "store", st)
    monkeypatch.setattr(server, "sessions", SessionStore())
    monkeypatch.setattr(server, "limits", server.RateLimit(20, 500))
    yield TestClient(server.app, base_url="http://127.0.0.1"), st, calls
    st.close()


def events(r) -> list[tuple[str, dict]]:
    out = []
    for block in r.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_turn_streams_the_contract_in_order_and_saves_after(api):
    c, st, _ = api
    ev = events(c.post("/turn", json={"text": "blue running shoes"}))
    names = [e for e, _ in ev]
    assert names[0] == "session" and names[-1] == "done"
    assert names.index("filters") < names.index("cards") < names.index("note") < names.index("suggestions")
    sid = ev[0][1]["id"]
    st.flush()
    conv = c.get("/history").json()["conversations"]
    assert conv[0]["id"] == sid and conv[0]["title"] == "blue running shoes" and conv[0]["turns"] == 1
    t = c.get(f"/history/{sid}").json()["turns"][0]
    assert t["asins"] == ["A0", "A1", "A2"] and t["note"] == "3 blue shoes. The first is cheapest."
    assert t["kind"] == "search" and t["timings"]["searched_ms"] == 12


def test_long_message_is_cut_and_the_user_told(api):
    c, _, calls = api
    ev = events(c.post("/turn", json={"text": "x" * 400}))
    assert ev[1][0] == "notice" and "300" in ev[1][1]["text"]
    assert len(calls[0]["text"]) == 300


def test_more_like_sets_the_focus(api):
    c, _, calls = api
    sid = events(c.post("/turn", json={"text": "shoes"}))[0][1]["id"]
    c.post("/turn", json={"text": "", "session_id": sid, "more_like": "A1"})
    assert calls[1] == {"text": server.MORE_LIKE_TEXT, "focus": "A1", "image": False}


def test_session_is_restored_from_the_file_after_a_restart(api, monkeypatch):
    c, st, _ = api
    sid = events(c.post("/turn", json={"text": "shoes"}))[0][1]["id"]
    st.flush()
    monkeypatch.setattr(server, "sessions", SessionStore())      # the process restarted
    s = server.get_session(sid)
    assert s.id == sid and s.shown == ["A0", "A1", "A2"] and s.turns == 1


def test_clear_history_one_and_all(api):
    c, st, _ = api
    a = events(c.post("/turn", json={"text": "shoes"}))[0][1]["id"]
    b = events(c.post("/turn", json={"text": "kurta"}))[0][1]["id"]
    c.post("/feedback", json={"asin": "A0", "value": 1, "session_id": a})
    st.flush()
    assert c.delete("/history", params={"session_id": a}).json() == {"cleared": a}
    assert [x["id"] for x in c.get("/history").json()["conversations"]] == [b]
    assert st.feedback(a) == [] and st.load_session(a) is None
    c.delete("/history")
    assert c.get("/history").json()["conversations"] == []


def test_feedback_links_to_the_latest_turn_and_checks_value(api):
    c, st, _ = api
    sid = events(c.post("/turn", json={"text": "shoes"}))[0][1]["id"]
    assert c.post("/feedback", json={"asin": "A2", "value": -1, "session_id": sid}).json() == {"ok": True}
    assert c.post("/feedback", json={"asin": "A2", "value": 5}).status_code == 422
    st.flush()
    fb = st.feedback(sid)
    assert len(fb) == 1 and fb[0]["value"] == -1 and fb[0]["turn_id"] is not None


def test_preferences_round_trip(api):
    c, st, _ = api
    c.put("/preferences", json={"size_shoe_uk": 9, "brands_avoid": ["x"]})
    st.flush()
    assert c.get("/preferences").json() == {"size_shoe_uk": 9, "brands_avoid": ["x"]}


def test_rate_limit_stops_a_looping_tab(api, monkeypatch):
    c, _, calls = api
    monkeypatch.setattr(server, "limits", server.RateLimit(2, 500))
    sid = events(c.post("/turn", json={"text": "a"}))[0][1]["id"]
    c.post("/turn", json={"text": "b", "session_id": sid})
    ev = events(c.post("/turn", json={"text": "c", "session_id": sid}))
    assert [e for e, _ in ev] == ["session", "notice", "done"] and len(calls) == 2


def test_rate_limit_window():
    r = server.RateLimit(2, 3)
    assert r.allow("s", 0) and r.allow("s", 1) and not r.allow("s", 2)
    assert r.allow("s", 70) and not r.allow("s", 75)        # the day cap of 3
    assert r.allow("s", 86400 + 1)


def test_image_checks_before_decoding(api):
    c, _, calls = api
    big = b"\xff\xd8\xff" + b"0" * (server.CFG["image_max_bytes"] + 1)
    assert c.post("/turn/image", files={"file": ("a.jpg", big)}).status_code == 413
    assert c.post("/turn/image", files={"file": ("a.gif", b"GIF89a....")}).status_code == 415
    assert c.post("/turn/image", files={"file": ("a.jpg", b"\xff\xd8\xff garbage")}).status_code == 400
    assert calls == []


def test_image_upload_reaches_the_router_as_a_vector(api, monkeypatch):
    from PIL import Image
    c, _, calls = api
    seen = {}

    def fake_encode(data):
        seen["size"] = server.open_image(data, server.CFG["image_side"]).size
        return [0.1] * 4

    monkeypatch.setattr(server, "encode_photo", fake_encode)
    buf = io.BytesIO()
    Image.new("RGB", (1200, 800), "blue").save(buf, "PNG")
    ev = events(c.post("/turn/image", files={"file": ("a.png", buf.getvalue())}))
    assert ev[-1][0] == "done" and calls[0] == {"text": server.PHOTO_TEXT, "focus": None, "image": True}
    assert max(seen["size"]) == server.CFG["image_side"]


def test_check_image_types():
    assert server.check_image(b"\x89PNG\r\n\x1a\nrest") == "png"
    assert server.check_image(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "webp"
    assert server.check_image(b"<svg") is None


def test_g3_runner_reads_the_stream_and_checks(api):
    from eval import g3
    c, _, _ = api

    class Api:
        def turn(self, body):
            return c.post("/turn", json=body).text

    script = {"id": "t", "turns": [{"text": "shoes", "expect": {"route": "new_search", "cards": 3, "note": True,
                                                                 "max_price": 1000}},
                                   {"more_like": 2, "expect": {"route": "similar_to", "note_words": ["cheapest"]}}]}
    r = g3.run_script(Api(), script)
    assert not r["passed"]
    assert r["turns"][0]["failed"] == ["1 cards over ₹1000"]
    assert r["turns"][1]["failed"] == ["route new_search not in ['similar_to']"] and not r["turns"][1]["route_ok"]
    assert g3.check({"cards": False, "chips": ["Blue"]}, {**g3.summarise([]), "chips": ["blue"]}) == []


def test_store_survives_a_bad_saved_state(tmp_path):
    st = Store(tmp_path / "x.db")
    st.save_turn(Session(id="s1"), "hi", "canned", "chitchat", [], "Hello!", {})
    st.flush()
    import sqlite3
    con = sqlite3.connect(tmp_path / "x.db")
    con.execute("UPDATE sessions SET state = '{bad' WHERE id = 's1'")
    con.commit()
    con.close()
    assert st.load_session("s1") is None and st.turns("s1")[0]["note"] == "Hello!"
    st.close()


def test_other_hosts_and_cross_site_writes_are_refused(api):
    c, _st, _calls = api
    assert c.get("/history", headers={"host": "evil.example"}).status_code == 400      # DNS rebinding
    r = c.post("/feedback", json={"asin": "B0", "value": 1}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    assert c.post("/feedback", json={"asin": "B0", "value": 1},
                  headers={"origin": "http://127.0.0.1:8000"}).status_code == 200
