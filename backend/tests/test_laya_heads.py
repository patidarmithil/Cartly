"""One-pass Laya heads (backend/app/understand/laya_heads.py): output layout, labels, state encoding, model shape."""

import json
from pathlib import Path

import pytest

from backend.app.understand import laya_heads as H
from backend.app.understand.questions import QUESTIONS

ROOT = Path(__file__).resolve().parents[2]
TOK = ROOT / "models" / "laya" / "ml-base" / "tokenizer"


def test_spec_follows_the_pack():
    spec = H.make_spec(QUESTIONS)
    assert [s[0] for s in spec] == list(QUESTIONS)
    d = {q: (t, o) for q, t, o in spec}
    assert d["intent"][1][0] == "new_search" and len(d["intent"][1]) == 8
    assert d["visual_intent"] == ("noul", ["false", "true"])
    assert d["budget_strictness"][1] == ["0", "1", "2", "3"]
    assert len(d["category_l1"][1]) == 19


def test_label_index():
    spec = {s[0]: s for s in H.make_spec(QUESTIONS)}
    assert H.label_index(spec["intent"], "refine") == 1
    assert H.label_index(spec["needs_explanation"], True) == 1
    assert H.label_index(spec["needs_explanation"], False) == 0
    assert H.label_index(spec["specificity"], 2) == 2
    assert H.label_index(spec["category_l1"], "unclear") == 18


def test_split_cuts_in_spec_order():
    spec = H.make_spec(QUESTIONS)
    n = sum(len(o) for _q, _t, o in spec)
    parts = H.split(list(range(n)), spec)
    assert parts["intent"] == [float(i) for i in range(8)]
    assert parts["reference"][0] == 8.0
    assert sum(len(v) for v in parts.values()) == n


def test_state_text_is_what_laya_reads():
    st = {"message": "neela kurta 500 tak", "found": {"budget": "max 500"}, "context": {}}
    assert H.state_text(st) == json.dumps(st, ensure_ascii=False)
    assert H.state_text("plain") == "plain"


@pytest.mark.skipif(not TOK.exists(), reason="ml-base tokenizer not on disk")
def test_encode_wraps_and_caps():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOK))
    ids = H.encode(tok, {"message": "red saree " * 300})
    assert ids[0] == tok.cls_token_id and ids[-1] == tok.sep_token_id
    assert len(ids) == H.MAX_LEN


def test_model_output_width():
    torch = pytest.importorskip("torch")
    from transformers import ModernBertConfig, ModernBertModel
    cfg = ModernBertConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=2, pad_token_id=0)
    spec = H.make_spec(QUESTIONS)
    m = H.HeadsModel(ModernBertModel(cfg), spec).eval()
    ids = torch.randint(1, 100, (3, 7))
    att = torch.ones_like(ids)
    att[2, 4:] = 0
    with torch.no_grad():
        z = m(ids, att)
    assert z.shape == (3, sum(len(o) for _q, _t, o in spec))
