"""Scores for Laya decisions (eval/laya_metrics.py), which the training kernel and eval/laya_g1.py share."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

import laya_metrics as M  # noqa: E402


def rec(qid, t, y, z, lang="en"):
    opts = ["false", "true"] if t == "noul" else [str(i) for i in range(len(z))]
    return {"id": "r", "qid": qid, "t": t, "opts": opts, "y": y, "z": z, "lang": lang}


def test_auc_known_values():
    assert M.auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert M.auc([0.2, 0.2, 0.9, 0.9], [0, 0, 1, 1]) == 1.0
    assert M.auc([0.5, 0.5], [0, 1]) == 0.5                      # a tie counts half
    assert M.auc([0.5, 0.6], [1, 1]) is None                     # one class only


def test_softmax_temperature_flattens():
    z = [2.0, 0.0, -1.0]
    assert M.softmax(z).sum() == pytest.approx(1.0)
    assert M.softmax(z, 3.0).max() < M.softmax(z, 1.0).max()


def test_ece_and_reliability_bins():
    conf, ok = [0.9, 0.9, 0.9, 0.9], [1, 1, 1, 0]
    e, table = M.ece(conf, ok)
    assert e == pytest.approx(0.15)
    assert sum(b["n"] for b in table) == 4 and len(table) == 10
    assert M.ece([1.0], [1])[0] == 0.0                           # a confidence of exactly 1.0 lands in the last bin


def test_score_question_choice_noul_score():
    choice = [rec("intent", "choice", 0, [3, 0, 0]), rec("intent", "choice", 1, [3, 0, 0])]
    assert M.score_question(choice)["accuracy"] == 0.5
    noul = [rec("visual_intent", "noul", 1, [0, 2]), rec("visual_intent", "noul", 0, [2, 0]),
            rec("visual_intent", "noul", 1, [2, 0])]
    s = M.score_question(noul)
    assert s["auc"] == 0.75 and s["positives"] == 2
    score = [rec("specificity", "score", 2, [0, 0, 5, 0]), rec("specificity", "score", 0, [0, 0, 5, 0])]
    s = M.score_question(score)
    assert s["mae"] == 1.0 and s["accuracy"] == 0.5


def test_score_all_splits_languages_and_uses_temperature():
    recs = [rec("intent", "choice", 0, [1, 0], "en"), rec("intent", "choice", 0, [0, 1], "hi")]
    out = M.score_all(recs)
    assert out["per_language"]["en"]["intent"]["accuracy"] == 1.0
    assert out["per_language"]["hi"]["intent"]["accuracy"] == 0.0
    hot = M.score_all(recs, {"choice": 10.0})["per_question"]["intent"]["mean_confidence"]
    assert hot < out["per_question"]["intent"]["mean_confidence"]


def test_selection_key_prefers_intent_then_mean_choice_accuracy():
    a = {"intent": {"accuracy": 0.9, "n": 5}, "reference": {"accuracy": 0.7, "n": 5}}
    b = {"intent": {"accuracy": 0.9, "n": 5}, "reference": {"accuracy": 0.8, "n": 5}}
    c = {"intent": {"accuracy": 0.91, "n": 5}, "reference": {"accuracy": 0.1, "n": 5}}
    assert M.selection_key(b) > M.selection_key(a)
    assert M.selection_key(c) > M.selection_key(b)


def test_confusion_counts():
    recs = [rec("intent", "choice", 0, [1, 0]), rec("intent", "choice", 0, [0, 1]), rec("intent", "choice", 1, [0, 1])]
    assert M.confusion(recs)["matrix"] == [[1, 1], [0, 1]]
