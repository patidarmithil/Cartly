"""Temperatures and routing cut-offs for a Laya candidate (Phase 5, step 5.5).

    python -I -X utf8 eval/laya_calibrate.py --name en-base [--per-question] [--preds-tag ""]

Reads the raw logits that eval/laya_g1.py wrote (data/eval/laya/<name>_<split>_preds.jsonl) and

1. fits one temperature per question type (choice, score, noul) on the calib split by negative log-likelihood
   (softmax(z / T); a noul question has logits [false, true], so the same softmax is sigmoid of the margin / T).
   `--per-question` fits one per question instead. Search: log T on a grid over [0.5, 10], then a golden-section
   refinement around the best grid point. Types with fewer than 150 calib decisions are fitted on calib + dev;
2. reports ECE before and after on calib, dev, dev_unseen and G1, and the 0.8 bin (confidence 0.75 to 0.85);
3. sweeps the intent cut-off t from 0.30 to 0.95 on calibrated calib + dev: share routed as is, its routing error,
   share in the safe band, share in the slow path; picks the high cut-off at the knee and the low one where the top
   intent is right less than half the time below it;
4. picks the cut-offs above which `category_l1` and `brand_role` are trusted over the parser: the lowest t where
   accuracy among decisions at or above t is at least 90% on calib + dev.

G1 only reports; nothing is fitted on it. Output: config/laya_calibration/<name>.json and a printed summary.
"""
import argparse, json, math, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "eval"))

import numpy as np

import laya_metrics as M

PRED_DIR = os.path.join(ROOT, "data", "eval", "laya")
OUT_DIR = os.path.join(ROOT, "config", "laya_calibration")
SPLITS = ("calib", "dev", "dev_unseen", "g1")
MIN_FIT = 150
CUTS = [round(0.30 + 0.05 * i, 2) for i in range(14)]


def load(name, split, tag=""):
    path = os.path.join(PRED_DIR, f"{name}{tag}_{split}_preds.jsonl")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def nll(recs, T):
    total = 0.0
    for r in recs:
        z = np.asarray(r["z"], dtype=float) / T
        z = z - z.max()
        total -= z[r["y"]] - math.log(np.exp(z).sum())
    return total / len(recs)


def fit_T(recs):
    """T in [0.5, 10] minimising NLL: grid on log T, then golden-section search between the grid neighbours."""
    grid = np.exp(np.linspace(math.log(0.5), math.log(10.0), 61))
    vals = [nll(recs, T) for T in grid]
    i = int(np.argmin(vals))
    lo, hi = math.log(grid[max(0, i - 1)]), math.log(grid[min(len(grid) - 1, i + 1)])
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = nll(recs, math.exp(a)), nll(recs, math.exp(b))
    for _ in range(40):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = nll(recs, math.exp(a))
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = nll(recs, math.exp(b))
    return float(math.exp((lo + hi) / 2))


def temp_of(r, temps):
    return temps.get(r["qid"], temps.get(r["t"], 1.0))


def ece_of(recs, temps):
    conf, ok = [], []
    for r in recs:
        i, c = M.top(r, temp_of(r, temps))
        conf.append(c)
        ok.append(i == r["y"])
    e, _ = M.ece(conf, ok)
    mid = [o for c, o in zip(conf, ok) if 0.75 <= c < 0.85]
    return {"ece": round(e, 4), "nll": round(sum(nll([r], temp_of(r, temps)) for r in recs) / len(recs), 4),
            "bin_0_8": {"n": len(mid), "share_correct": round(float(np.mean(mid)), 4) if mid else None}}


def sweep(recs, T):
    """Intent cut-off sweep: rows of (t, share routed as is, routing error among them, safe share, slow share)."""
    tops = [M.top(r, T) for r in recs]
    conf = np.array([c for _, c in tops])
    ok = np.array([i == r["y"] for (i, _), r in zip(tops, recs)])
    rows = []
    for t in CUTS:
        a = conf >= t
        rows.append({"t": t, "as_is": round(float(a.mean()), 4),
                     "error_as_is": round(float((~ok[a]).mean()), 4) if a.any() else None,
                     "below": round(float((~a).mean()), 4),
                     "correct_below": round(float(ok[~a].mean()), 4) if (~a).any() else None,
                     "n_below": int((~a).sum())})
    return rows, conf, ok


def band_accuracy(conf, ok, lo, hi):
    m = (conf >= lo) & (conf < hi)
    return (round(float(ok[m].mean()), 4) if m.any() else None), int(m.sum())


PLACEHOLDER = {"intent_high": 0.75, "intent_low": 0.45}  # docs/05, used when the sweep shows no knee


def pick_high(rows):
    """The knee: the lowest t from which every further 0.05 step lowers the routing error by under one point.

    None when the curve is flat from the start (no step gains a point) or still gains a point at the top of the
    range: the data then cannot place the cut-off.
    """
    pairs = [(a["t"], a["error_as_is"] - b["error_as_is"]) for a, b in zip(rows, rows[1:])
             if a["error_as_is"] is not None and b["error_as_is"] is not None]
    if not pairs or max(g for _t, g in pairs) < 0.01 or pairs[-1][1] >= 0.01:
        return None
    last_big = max(i for i, (_t, g) in enumerate(pairs) if g >= 0.01)
    return pairs[last_big + 1][0]


def pick_low(conf, ok, high):
    """The highest t under `high` such that turns in [t - 0.05, t) are right less than half the time; a floor of 0.30.

    Below the low cut-off a turn goes to the slow path, so the cut-off sits where the top intent stops being better
    than a coin flip. With few turns in a band (well-trained models put almost none in the middle) the band is widened
    to everything under t."""
    best = CUTS[0]
    for t in CUTS:
        if t >= high:
            break
        acc, n = band_accuracy(conf, ok, t - 0.05, t)
        if n < 5:
            acc, n = band_accuracy(conf, ok, 0.0, t)
        if n and acc is not None and acc < 0.5:
            best = t
    return best


def trust_cut(recs, T, floor=0.9):
    tops = [M.top(r, T) for r in recs]
    conf = np.array([c for _, c in tops])
    ok = np.array([i == r["y"] for (i, _), r in zip(tops, recs)])
    table = []
    chosen = None
    for t in CUTS:
        a = conf >= t
        acc = float(ok[a].mean()) if a.any() else None
        table.append({"t": t, "share_above": round(float(a.mean()), 4), "accuracy_above": None if acc is None else round(acc, 4)})
        if chosen is None and acc is not None and acc >= floor:
            chosen = t
    return chosen, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", default="", help="suffix of the preds files, for example _onnx_w8")
    ap.add_argument("--per-question", action="store_true")
    ap.add_argument("--checkpoint-sha", default="252308516cf822307c47f6d349f64e2ac379eb27")
    ap.add_argument("--fit-on", default="calib", help="comma list of splits the temperatures are fitted on (never g1)")
    ap.add_argument("--sweep-on", default="calib,dev", help="comma list of splits for the cut-offs (never g1)")
    a = ap.parse_args()
    data = {s: load(a.name, s, a.tag) for s in SPLITS}
    fit_on, sweep_on = a.fit_on.split(","), a.sweep_on.split(",")
    assert "g1" not in fit_on + sweep_on, "G1 only reports"
    calib = [r for sp in fit_on for r in data[sp]]
    dev = data["dev"] if fit_on == ["calib"] else []
    keys = sorted({r["qid"] for r in calib}) if a.per_question else ("choice", "score", "noul")
    field = "qid" if a.per_question else "t"
    temps, fitted_on = {}, {}
    for k in keys:
        rs = [r for r in calib if r[field] == k]
        src = "+".join(fit_on)
        if len(rs) < MIN_FIT:
            rs = rs + [r for r in dev if r[field] == k]
            src = "calib+dev"
        temps[k] = round(fit_T(rs), 4)
        fitted_on[k] = {"on": src, "decisions": len(rs)}
    report = {}
    for s, recs in data.items():
        if recs:
            report[s] = {"before": ece_of(recs, {}), "after": ece_of(recs, temps)}
    cd = [r for sp in sweep_on for r in data[sp]]
    intent = [r for r in cd if r["qid"] == "intent"]
    T_int = temp_of(intent[0], temps)
    rows, conf, ok = sweep(intent, T_int)
    high = pick_high(rows)
    note = None
    if high is None:
        high, low = PLACEHOLDER["intent_high"], PLACEHOLDER["intent_low"]
        note = "no knee in the sweep (flat, or still gaining a point per 0.05 at the top); docs/05 placeholders kept"
    else:
        low = pick_low(conf, ok, high)
    cat_cut, cat_tab = trust_cut([r for r in cd if r["qid"] == "category_l1"], temp_of({"qid": "category_l1", "t": "choice"}, temps))
    br_cut, br_tab = trust_cut([r for r in cd if r["qid"] == "brand_role"], temp_of({"qid": "brand_role", "t": "choice"}, temps))
    g1_int = [r for r in (data["g1"] or []) if r["qid"] == "intent"]
    g1_rows = sweep(g1_int, T_int)[0] if g1_int else None
    out = {"candidate": a.name, "fit_on": fit_on, "sweep_on": sweep_on, "checkpoint_sha": a.checkpoint_sha, "preds": a.tag or "torch fp32",
           "temperatures": temps, "per": "question" if a.per_question else "type", "fitted_on": fitted_on,
           "ece": report,
           "thresholds": {"intent_high": high, "intent_low": low, "category_l1_trust": cat_cut,
                          "brand_role_trust": br_cut, "note": note, "found_on": "+".join(sweep_on) + ", calibrated"},
           "intent_sweep_calib_dev": rows, "intent_sweep_g1_report_only": g1_rows,
           "category_l1_trust_table": cat_tab, "brand_role_trust_table": br_tab}
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{a.name}{a.tag}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"{a.name}{a.tag}: temperatures {temps} ({fitted_on})")
    for s, v in report.items():
        print(f"  {s:10s} ECE {v['before']['ece']} -> {v['after']['ece']}  NLL {v['before']['nll']} -> {v['after']['nll']}"
              f"  0.8 bin {v['before']['bin_0_8']} -> {v['after']['bin_0_8']}")
    print(f"  intent cut-offs high {high} low {low} ({note or 'knee'}); category_l1 trust {cat_cut}; brand_role trust {br_cut}")
    print("  t     as_is  err    below  ok_below n_below")
    for r in rows:
        print(f"  {r['t']:.2f}  {r['as_is']:.3f}  {r['error_as_is']}  {r['below']:.3f}  {r['correct_below']}  {r['n_below']}")
    print("  wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
