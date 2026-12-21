"""Temperature fitting and cut-off picking for Laya (eval/laya_calibrate.py, step 5.5)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

import laya_calibrate as C  # noqa: E402


def sample(T_true, n=600, k=4, seed=0):
    """Records whose labels are drawn from softmax(z / T_true): the NLL fit should find T_true."""
    rng = np.random.default_rng(seed)
    recs = []
    for _ in range(n):
        z = rng.normal(0, 6, k)
        p = np.exp(z / T_true - (z / T_true).max())
        p /= p.sum()
        recs.append({"qid": "intent", "t": "choice", "z": list(z), "y": int(rng.choice(k, p=p))})
    return recs


def test_fit_recovers_temperature():
    assert C.fit_T(sample(3.0)) == pytest.approx(3.0, rel=0.15)


def test_fit_stays_in_range():
    # a perfectly separable set wants T as small as allowed
    recs = [{"qid": "q", "t": "noul", "z": [-5.0, 5.0], "y": 1}] * 50
    assert 0.5 <= C.fit_T(recs) <= 0.6


def test_flat_sweep_has_no_knee():
    rows = [{"t": t, "error_as_is": 0.02} for t in C.CUTS]
    assert C.pick_high(rows) is None


def test_knee_where_gain_drops_under_a_point():
    errs = [0.20, 0.15, 0.11, 0.105, 0.10] + [0.10] * (len(C.CUTS) - 5)
    rows = [{"t": t, "error_as_is": e} for t, e in zip(C.CUTS, errs)]
    assert C.pick_high(rows) == C.CUTS[2]


def test_trust_cut_is_lowest_t_with_90_percent_above():
    recs = [{"qid": "brand_role", "t": "choice", "z": [4.0, 0.0], "y": 0}] * 9 + \
           [{"qid": "brand_role", "t": "choice", "z": [0.2, 0.0], "y": 1}] * 3
    cut, _ = C.trust_cut(recs, 1.0)
    assert cut == 0.55  # the wrong answers sit at 0.55 confidence; the first cut above them keeps only right ones
