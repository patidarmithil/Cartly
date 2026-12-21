"""Run an ONNX copy of a Laya candidate: parity with torch, raw logits for scoring, and laptop speed (step 5.5).

    .venv-laya\\Scripts\\python.exe -I -X utf8 eval/laya_onnx.py --name ml-base --variant w8 --split dev [--threads 2]
        [--limit N] [--layout seq|padded] [--questions intent,reference,...]

For every row the state and the pack are built the way the router builds them (eval/laya_g1.py `prepare`), the items
are encoded with the package's own `encode_state` / `make_item` / `encode_item` (eval/laya_infer.py) and run through
models/onnx/laya/<name>_<variant>.onnx with ONNX Runtime at `--threads` intra-op threads.

- `--layout seq` runs one question per call, so nothing is padded (the default, and the fastest on CPU);
  `padded` runs the whole pack as one batch padded to its longest question, as the package does.
- Timing is one full pack per row, tokenizer included, batch 1: median and p95 in ms, plus the process's resident
  memory after the run.
- Parity: when data/eval/laya/<name>_<split>_preds.jsonl (torch fp32) exists, the share of decisions whose top option
  is the same and the largest probability difference (raw softmax, T = 1) are printed.

Writes data/eval/laya/<name>_onnx_<variant>_<split>_preds.jsonl, which eval/laya_g1.py --preds and
eval/laya_calibrate.py --tag _onnx_<variant> read.
"""
import argparse, json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
os.environ.setdefault("CARTLY_PROFILE", "full")

import numpy as np

import laya_g1 as G
import laya_infer
import laya_metrics as M

OUT_DIR = os.path.join(ROOT, "data", "eval", "laya")


def session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def feed(batch):
    mp, mm = batch["marker_pos"].numpy().astype(np.int64), batch["marker_mask"].numpy().astype(bool)
    if mp.shape[1] < 2:
        mp, mm = np.pad(mp, ((0, 0), (0, 2 - mp.shape[1]))), np.pad(mm, ((0, 0), (0, 2 - mm.shape[1])))
    return {"input_ids": batch["input_ids"].numpy().astype(np.int64),
            "attention_mask": batch["attention_mask"].numpy().astype(np.int64),
            "marker_pos": mp, "marker_mask": mm, "qtype": batch["qtype"].numpy().astype(np.int64)}


def rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e6)
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", default="w8")
    ap.add_argument("--split", default="dev", choices=["g1", "dev", "dev_unseen", "calib"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--layout", default="seq", choices=["seq", "padded"])
    ap.add_argument("--questions", default="", help="comma list: ask only these (speed experiments)")
    a = ap.parse_args()

    from laya.common import collate_items
    from laya.train import encode_item
    from laya.train import load_checkpoint  # noqa: F401 (tokenizer and config come from the checkpoint)
    from transformers import AutoTokenizer

    model_dir = os.path.join(ROOT, "models", "laya", a.name)
    cfg = json.load(open(os.path.join(model_dir, "rl_agent_config.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
    ML, HL = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    sess = session(os.path.join(ROOT, "models", "onnx", "laya", f"{a.name}_{a.variant}.onnx"), a.threads)
    rows = G.load_rows(a.split)[: a.limit or None]
    only = set(filter(None, a.questions.split(",")))

    recs, ms = [], []
    for n, r in enumerate(rows):
        state, qs, exp, _ = G.prepare(r, a.split)
        if only:
            qs = {k: v for k, v in qs.items() if k in only}
        # every asked question gets an item; unlabelled ones carry a dummy target and are not scored
        lab = {q: exp[q] if q in exp else G.labels(q)[0] if G.QUESTIONS[q]["type"] != "noul" else False for q in qs}
        lab = {q: (int(v) if G.QUESTIONS[q]["type"] == "score" else v) for q, v in lab.items()}
        t0 = time.perf_counter()
        items = laya_infer.build_items(tok, [(r["id"], r.get("lang"), state, qs, lab)], ML, HL)
        enc = [encode_item(tok, it, ML, HL) for it in items]
        if a.layout == "padded":
            outs = [sess.run(["logits"], feed(collate_items([enc], tok.pad_token_id)))[0]]
            logits = list(outs[0])
        else:
            logits = [sess.run(["logits"], feed(collate_items([[e]], tok.pad_token_id)))[0][0] for e in enc]
        if n:  # the first call warms the session up
            ms.append((time.perf_counter() - t0) * 1000)
        for it, z in zip(items, logits):
            if it["qid"] in exp:
                recs.append({"id": r["id"], "qid": it["qid"], "t": it["t"], "opts": it["opts"], "y": it["y"],
                             "z": [round(float(v), 5) for v in z[: it["k"]]], "lang": r.get("lang")})

    out = {"name": a.name, "variant": a.variant, "split": a.split, "rows": len(rows), "layout": a.layout,
           "threads": a.threads, "questions": sorted(only) or "pack",
           "ms_per_pack": {"median": round(float(np.median(ms)), 1), "p95": round(float(np.percentile(ms, 95)), 1)},
           "rss_mb": rss_mb()}
    ref_path = os.path.join(OUT_DIR, f"{a.name}_{a.split}_preds.jsonl")
    if os.path.exists(ref_path) and not only:
        ref = {(x["id"], x["qid"]): x for x in map(json.loads, open(ref_path, encoding="utf-8"))}
        same, diff, n = 0, 0.0, 0
        for x in recs:
            y = ref.get((x["id"], x["qid"]))
            if y is None:
                continue
            p, q = M.softmax(x["z"]), M.softmax(y["z"])
            same += int(p.argmax() == q.argmax())
            diff = max(diff, float(np.abs(p - q).max()))
            n += 1
        out["parity"] = {"decisions": n, "top_same": round(same / n, 4) if n else None, "max_prob_diff": round(diff, 4)}
    if not only:
        with open(os.path.join(OUT_DIR, f"{a.name}_onnx_{a.variant}_{a.split}_preds.jsonl"), "w", encoding="utf-8") as fh:
            for x in recs:
                fh.write(json.dumps(x) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
