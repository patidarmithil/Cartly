"""Scores for Laya decisions, numpy only.

Shared by the Kaggle training kernel (scripts/kaggle/s54_build.py pastes this file into the kernel script, so it must
stay free of imports from this repository) and by eval/laya_g1.py on the laptop.

A prediction record is one decision (one question on one row):

    {"id": row id, "qid": "intent", "t": "choice" | "noul" | "score", "opts": [labels in canonical order],
     "y": index of the true option, "z": [raw logit per option], "lang": "en" | "hi"}

Raw logits, not probabilities: the temperatures of step 5.5 are fitted on them. `noul` has options ["false", "true"]
and `score` has the level numbers as labels.
"""
import math

import numpy as np

CHOICE = ("intent", "reference", "brand_role", "category_l1")
NOUL = ("visual_intent", "needs_explanation")
SCORE = ("budget_strictness", "specificity")


def softmax(z, temperature=1.0):
    z = np.asarray(z, dtype=float) / temperature
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def auc(scores, labels):
    """Area under the ROC curve by rank sums (ties get average ranks). None if one class is missing."""
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels, dtype=bool)
    pos, neg = int(labels.sum()), int((~labels).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    return float((r[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def ece(conf, correct, bins=10):
    """Expected calibration error and the reliability table (equal-width bins on confidence)."""
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    table, total = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf >= lo) & ((conf < hi) if b < bins - 1 else (conf <= hi))
        n = int(m.sum())
        if n:
            gap = abs(conf[m].mean() - correct[m].mean())
            total += gap * n
            table.append({"lo": lo, "hi": hi, "n": n, "mean_conf": round(float(conf[m].mean()), 4),
                          "correct": round(float(correct[m].mean()), 4)})
        else:
            table.append({"lo": lo, "hi": hi, "n": 0, "mean_conf": None, "correct": None})
    return (total / len(conf) if len(conf) else None), table


def top(rec, temperature=1.0):
    """(index of the top option, its probability) for one record."""
    p = softmax(rec["z"], temperature)
    i = int(p.argmax())
    return i, float(p[i])


def score_question(recs, temperature=1.0):
    """Metrics for the records of one question."""
    if not recs:
        return {"n": 0}
    t = recs[0]["t"]
    y = np.array([r["y"] for r in recs])
    P = [softmax(r["z"], temperature) for r in recs]
    pred = np.array([int(p.argmax()) for p in P])
    conf = np.array([float(p.max()) for p in P])
    out = {"n": len(recs), "accuracy": round(float((pred == y).mean()), 4),
           "mean_confidence": round(float(conf.mean()), 4)}
    if t == "noul":
        a = auc([p[1] for p in P], y == 1)
        out["auc"] = None if a is None else round(a, 4)
        out["positives"] = int((y == 1).sum())
    if t == "score":
        out["mae"] = round(float(np.abs(pred - y).mean()), 4)
        ev = np.array([float((p * np.arange(len(p))).sum()) for p in P])
        out["mae_expected"] = round(float(np.abs(ev - y).mean()), 4)
    e, _ = ece(conf, pred == y)
    out["ece"] = None if e is None else round(e, 4)
    return out


def score_all(recs, temperatures=None):
    """Per question and per language metrics. `temperatures` maps question type (choice/noul/score) to T."""
    temperatures = temperatures or {}
    out = {"per_question": {}, "per_language": {}}
    by_q = {}
    for r in recs:
        by_q.setdefault(r["qid"], []).append(r)
    for qid, rs in by_q.items():
        T = temperatures.get(qid, temperatures.get(rs[0]["t"], 1.0))
        out["per_question"][qid] = score_question(rs, T)
        for lang in sorted({r.get("lang") for r in rs if r.get("lang")}):
            out["per_language"].setdefault(lang, {})[qid] = score_question([r for r in rs if r.get("lang") == lang], T)
    return out


def selection_key(per_question):
    """Epoch choice (step 5.4): dev intent accuracy, ties by mean accuracy over the choice questions."""
    intent = per_question.get("intent", {}).get("accuracy", 0.0)
    ch = [per_question[q]["accuracy"] for q in CHOICE if per_question.get(q, {}).get("n")]
    return (intent, sum(ch) / len(ch) if ch else 0.0)


def confusion(recs, temperature=1.0):
    """Counts of true option (rows) against predicted option (columns) for one choice question."""
    if not recs:
        return {}
    opts = recs[0]["opts"]
    m = [[0] * len(opts) for _ in opts]
    for r in recs:
        m[r["y"]][int(softmax(r["z"], temperature).argmax())] += 1
    return {"options": opts, "matrix": m}
