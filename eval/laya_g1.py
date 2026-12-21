"""Score a Laya checkpoint on G1, dev, dev_unseen or calib (Phase 5, steps 5.4 to 5.6, 5.8).

    python -I -X utf8 eval/laya_g1.py --model models/laya/en-base [--split g1|dev|dev_unseen|calib] [--name en-base]
        [--onnx path.onnx] [--temps config/laya_calibration.json] [--preds preds_dev.jsonl] [--threads 8] [--limit N]
        [--md]

Run it with the Python that has `laya` (the .venv-laya environment): it needs torch and the repository's rule parser.

For every row the state is built the way the router will: `rules.parse(message)`, then `state.build(message, parse,
context)`, and the pack is `questions.pack(category_found=bool(parse.type))`. For rows from data/laya/ the state and
the pack are rebuilt as well and compared with what the row holds (proof that the router path equals training).

`--preds` skips the model and scores raw logits written by the Kaggle kernel (fp32, preds_<split>.jsonl); use it for
dev, dev_unseen and calib. G1 is always run on the laptop, since it never goes to Kaggle.

Output: data/eval/laya/<name>_<split>.json (metrics, per language, confusion matrices, reliability tables, timing, the
30 most confident wrong answers) and <name>_<split>_preds.jsonl (raw logits, reused by step 5.5 calibration).
Only decisions with a label count: `specificity` only where the row has it, `category_l1` only when the pack asks it.

With torch, the logits come straight from the model forward (eval/laya_infer.py), because the package rounds its
probabilities to four decimals and a fine-tuned model's answers then tie at 1.0 or 0.0, which lowers AUC. The timing
(`--time-rows`) still goes through the package: one full pack per turn, batch 1, 2 threads, as the router calls it.
With --onnx the package's rounded probabilities are used (logits as log p); --temps rescales the logits.
"""
import argparse, json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))

os.environ.setdefault("CARTLY_PROFILE", "full")  # the training data was built with the full catalog lexicon

import numpy as np

import laya_metrics as M
from backend.app.understand import rules, state as st
from backend.app.understand.questions import QUESTIONS, pack

OUT_DIR = os.path.join(ROOT, "data", "eval", "laya")


def load_rows(split):
    path = (os.path.join(ROOT, "data", "eval", "g1", "g1.jsonl") if split == "g1"
            else os.path.join(ROOT, "data", "laya", f"{split}.jsonl"))
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def prepare(row, split):
    """(state, pack, expected, note) for one row; note is 'mismatch' when a data/laya row does not rebuild."""
    if split == "g1":
        message, ctx = row["message"], row.get("context") or {}
    else:
        message, ctx = row["state"]["message"], row["state"].get("context") or {}
    p = rules.parse(message)
    state = st.build(message, p, ctx)
    qs = pack(category_found=bool(p.type))
    note = None
    # Training rows ask category_l1 on some turns where the parser found a category and leave it out on turns where
    # the answer is unclear, so the packs may differ in that one question only.
    if split != "g1" and (state != row["state"] or (set(qs) ^ set(row["questions"])) - {"category_l1"}):
        note = "mismatch"
    return state, qs, row["expected"], note


def labels(qid):
    q = QUESTIONS[qid]
    if q["type"] == "noul":
        return ["false", "true"]
    c = q["criteria"]
    if q["type"] == "choice":
        return list(c)
    return [str(i) for i in range(len(c))]


def true_index(qid, value):
    opts = labels(qid)
    if QUESTIONS[qid]["type"] == "noul":
        return 1 if value else 0
    return opts.index(str(value))


def logits_from_answer(qid, ans):
    opts = labels(qid)
    if QUESTIONS[qid]["type"] == "noul":
        p = min(max(float(ans["noul"]), 1e-6), 1 - 1e-6)
        return [float(np.log(1 - p)), float(np.log(p))]
    pr = ans["probabilities"]
    return [float(np.log(max(float(pr.get(o, pr.get(int(o) if o.isdigit() else o, 0.0))), 1e-6))) for o in opts]


def load_agent(model, onnx):
    import laya
    if onnx:
        return laya.load(model, backend="onnx", onnx_path=onnx)
    return laya.load(model, device="cpu")


def read_temps(path):
    if not path:
        return {}
    t = json.load(open(path, encoding="utf-8"))
    return t.get("temperatures", t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--split", default="g1", choices=["g1", "dev", "dev_unseen", "calib"])
    ap.add_argument("--name")
    ap.add_argument("--onnx")
    ap.add_argument("--temps")
    ap.add_argument("--preds", help="raw logits from the Kaggle kernel, instead of running the model")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--time-rows", type=int, default=30, help="rows re-timed at 2 threads after the main pass")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--md", action="store_true", help="only rewrite eval/laya_g1.md from the saved results")
    a = ap.parse_args()
    if a.md:
        write_md()
        return
    name = a.name or os.path.basename(os.path.normpath(a.model or "preds"))
    rows = load_rows(a.split)[: a.limit or None]
    temps = read_temps(a.temps)
    prepared = [prepare(r, a.split) for r in rows]
    mismatches = [r["id"] for r, p in zip(rows, prepared) if p[3]]

    recs, msgs, ms = [], {}, []
    if a.preds:
        by = {}
        for l in open(a.preds, encoding="utf-8"):
            r = json.loads(l)
            by[(r["id"], r["qid"])] = r
        for r, (state, qs, exp, _n) in zip(rows, prepared):
            msgs[r["id"]] = state["message"]
            for qid in qs:
                if qid in exp and (r["id"], qid) in by:
                    got = by[(r["id"], qid)]
                    assert got["y"] == true_index(qid, exp[qid]), (r["id"], qid)
                    recs.append(got)
    elif not a.onnx:
        # exact logits from the model forward, batched (the package rounds probabilities to 4 decimals)
        import torch
        import laya_infer
        if a.threads:
            torch.set_num_threads(a.threads)
        model, tok, cfg = laya_infer.load(a.model)
        turns = [(r["id"], r.get("lang"), state, qs, {q: v for q, v in exp.items() if q in qs})
                 for r, (state, qs, exp, _n) in zip(rows, prepared)]
        msgs = {r["id"]: s[0]["message"] for r, s in zip(rows, prepared)}
        t = time.perf_counter()
        recs = laya_infer.predict_records(model, tok, cfg, laya_infer.build_items(
            tok, turns, cfg.get("max_len", 512), cfg.get("head_max_len", 192)))
        for r in recs:
            assert r["opts"] == labels(r["qid"]), r["qid"]
        timing = {"batched_pass_s": round(time.perf_counter() - t, 1), "threads": torch.get_num_threads()}
        del model
        if a.time_rows:
            agent = load_agent(a.model, None)
            agent.predict(prepared[0][0], prepared[0][1])  # warm-up
    else:
        import torch
        if a.threads:
            torch.set_num_threads(a.threads)
        agent = load_agent(a.model, a.onnx)
        agent.predict(prepared[0][0], prepared[0][1])  # warm-up
        for r, (state, qs, exp, _n) in zip(rows, prepared):
            t = time.perf_counter()
            res = agent.predict(state, qs)["answers"]
            ms.append((time.perf_counter() - t) * 1000)
            msgs[r["id"]] = state["message"]
            for qid in qs:
                if qid in exp:
                    recs.append({"id": r["id"], "qid": qid, "t": QUESTIONS[qid]["type"], "opts": labels(qid),
                                 "y": true_index(qid, exp[qid]), "z": logits_from_answer(qid, res[qid]),
                                 "lang": r.get("lang")})
        timing = {"all_rows_ms": {"threads": a.threads or torch.get_num_threads(),
                                  "median": round(float(np.median(ms)), 1), "p95": round(float(np.percentile(ms, 95)), 1)}}
    if not a.preds and a.time_rows:
        # one full pack per turn through the package, batch 1, 2 threads, as the router will call it
        torch.set_num_threads(2)
        m2 = []
        for state, qs, _e, _n in prepared[: a.time_rows]:
            t = time.perf_counter()
            agent.predict(state, qs)
            m2.append((time.perf_counter() - t) * 1000)
        timing["two_threads_ms"] = {"rows": len(m2), "median": round(float(np.median(m2)), 1),
                                    "p95": round(float(np.percentile(m2, 95)), 1)}
    out = report(recs, msgs, temps)
    out.update(name=name, split=a.split, rows=len(rows), model=a.model, onnx=a.onnx, temps=a.temps or None,
               rebuild_mismatches=len(mismatches), mismatch_ids=mismatches[:20])
    if not a.preds:
        out["timing"] = timing
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{name}_{a.split}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(OUT_DIR, f"{name}_{a.split}_preds.jsonl"), "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    show(out)


def temp_for(r, temps):
    return temps.get(r["qid"], temps.get(r["t"], 1.0))


def report(recs, msgs, temps):
    out = M.score_all(recs, temps)
    by_q = {}
    for r in recs:
        by_q.setdefault(r["qid"], []).append(r)
    out["confusion"] = {q: M.confusion(by_q[q], temps.get(q, temps.get("choice", 1.0)))
                        for q in M.CHOICE if q in by_q}
    allc, allok, intc, intok, wrong = [], [], [], [], []
    for r in recs:
        i, conf = M.top(r, temp_for(r, temps))
        ok = i == r["y"]
        allc.append(conf)
        allok.append(ok)
        if r["qid"] == "intent":
            intc.append(conf)
            intok.append(ok)
        if r["t"] == "choice" and not ok:
            wrong.append({"id": r["id"], "qid": r["qid"], "message": msgs.get(r["id"]),
                          "expected": r["opts"][r["y"]], "predicted": r["opts"][i], "confidence": round(conf, 3)})
    e_all, tab_all = M.ece(allc, allok)
    e_int, tab_int = M.ece(intc, intok)
    out["reliability"] = {"all_decisions": {"ece": None if e_all is None else round(e_all, 4), "bins": tab_all},
                          "intent": {"ece": None if e_int is None else round(e_int, 4), "bins": tab_int}}
    mid = [ok for c, ok in zip(allc, allok) if 0.75 <= c < 0.85]
    out["bin_0_8"] = {"n": len(mid), "share_correct": round(float(np.mean(mid)), 4) if mid else None}
    wrong.sort(key=lambda w: -w["confidence"])
    out["worst_misses"] = wrong[:30]
    return out


def show(o):
    print(f"{o['name']} on {o['split']} ({o['rows']} rows, {o['rebuild_mismatches']} rows differ from a rebuilt state)")
    for q, v in o["per_question"].items():
        extra = "".join(f"  {k} {v[k]}" for k in ("auc", "mae") if v.get(k) is not None)
        print(f"  {q:18s} n {v['n']:5d}  acc {v['accuracy']:.3f}{extra}  conf {v['mean_confidence']:.3f}  ece {v['ece']}")
    for lang, qs in o["per_language"].items():
        print(f"  [{lang}] " + "  ".join(f"{q} {v['accuracy']:.3f}(n{v['n']})" for q, v in qs.items()
                                         if q in ("intent", "reference", "brand_role")))
    print(f"  ece all {o['reliability']['all_decisions']['ece']}, intent {o['reliability']['intent']['ece']}; "
          f"0.8 bin {o['bin_0_8']}")
    if "timing" in o:
        print("  timing", o["timing"])


def write_md():
    import glob
    lines = ["# Laya on G1 and dev (Phase 5)", "",
             "Generated by `eval/laya_g1.py --md` from data/eval/laya/*.json. Probabilities are those of the named "
             "calibration (`temps`); none means the checkpoint's raw softmax.", ""]
    for split in ("g1", "dev", "dev_unseen"):
        files = sorted(glob.glob(os.path.join(OUT_DIR, f"*_{split}.json")))
        if not files:
            continue
        lines += [f"## {split}", "", "| Candidate | temps | rows | intent | reference | brand_role | category_l1 | "
                  "visual AUC | explain AUC | budget acc / MAE | specificity acc / MAE | ECE | 0.8 bin |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for f in files:
            o = json.load(open(f, encoding="utf-8"))
            if "per_question" not in o:      # e.g. gate_g1.json from eval/laya_gate.py
                continue
            pq = o["per_question"]

            def acc(q):
                return f"{pq[q]['accuracy']:.3f} (n{pq[q]['n']})" if q in pq else "-"

            def auc_(q):
                return f"{pq[q]['auc']:.3f}" if q in pq and pq[q].get("auc") is not None else "-"

            def am(q):
                return f"{pq[q]['accuracy']:.3f} / {pq[q]['mae']:.2f}" if q in pq else "-"
            lines.append(f"| {o['name']} | {os.path.basename(o['temps']) if o.get('temps') else 'none'} | {o['rows']} | "
                         f"{acc('intent')} | {acc('reference')} | {acc('brand_role')} | {acc('category_l1')} | "
                         f"{auc_('visual_intent')} | {auc_('needs_explanation')} | {am('budget_strictness')} | "
                         f"{am('specificity')} | {o['reliability']['all_decisions']['ece']} | "
                         f"{o['bin_0_8']['share_correct']} (n{o['bin_0_8']['n']}) |")
        lines.append("")
    shipped = os.path.join(OUT_DIR, "heads_shipped_g1.json")
    if os.path.exists(shipped):
        o = json.load(open(shipped, encoding="utf-8"))
        lines += ["## Per class, shipped model on G1 (heads_shipped: ONNX fp32, calibrated)", "",
                  "Recall of each true option (right / n). Small classes are noisy; the counts are next to each.", "",
                  "| Question | Option | n | right | recall | predicted as this (precision) |", "|---|---|---|---|---|---|"]
        for q, c in o.get("confusion", {}).items():
            m = c["matrix"]
            for i, opt in enumerate(c["options"]):
                n, ok = sum(m[i]), m[i][i]
                col = sum(row[i] for row in m)
                if not n and not col:
                    continue
                prec = f"{ok / col:.2f} (of {col})" if col else "-"
                lines.append(f"| {q} | {opt} | {n} | {ok} | {ok / n:.2f} | {prec} |" if n else
                             f"| {q} | {opt} | 0 | 0 | - | {prec} |")
        lines.append("")
    with open(os.path.join(ROOT, "eval", "laya_g1.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote eval/laya_g1.md")


if __name__ == "__main__":
    main()
