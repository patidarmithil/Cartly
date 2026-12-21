"""Score the one-pass Laya heads (backend/app/understand/laya_heads.py) on G1, dev, dev_unseen or calib (step 5.5).

    python -I -X utf8 eval/laya_heads_eval.py --model models/laya/heads [--split g1] [--onnx models/onnx/laya/heads_fp32.onnx]
        [--name heads] [--temps config/laya_calibration/heads.json] [--threads 2] [--limit N]

Runs in the main Python (torch and transformers for the torch path; onnxruntime for --onnx). Every row goes through
the router path: `rules.parse`, `state.build`, `questions.pack(category_found=...)`, as eval/laya_g1.py does, and
only questions in that pack with a label count. All heads come out of one pass, so the pack decides only which are
scored. Timing: one state per call (batch 1, tokenizer included) at `--threads`, after one warm-up call.

Output: data/eval/laya/<name>_<split>.json and _preds.jsonl, the same shapes as eval/laya_g1.py.
"""
import argparse, json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval"))
os.environ.setdefault("CARTLY_PROFILE", "full")

import numpy as np

import laya_g1 as G
from backend.app.understand import laya_heads as H


class Runner:
    """Logits for one state, from torch or from an ONNX file."""

    def __init__(self, model_dir, onnx_path, threads):
        from transformers import AutoTokenizer
        self.cfg = json.load(open(os.path.join(model_dir, "heads_config.json"), encoding="utf-8"))
        self.spec = [tuple(s) for s in self.cfg["spec"]]
        self.tok = AutoTokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"))
        if onnx_path:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
            self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
            self.model = None
        else:
            import torch
            torch.set_num_threads(threads)
            self.model, _tok, _cfg = H.load(model_dir)
            self.sess = None

    def __call__(self, state):
        ids = H.encode(self.tok, state)
        if self.sess is not None:
            x = np.array([ids], dtype=np.int64)
            z = self.sess.run(["logits"], {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0]
        else:
            import torch
            with torch.no_grad():
                x = torch.tensor([ids])
                z = self.model(x, torch.ones_like(x))[0].numpy()
        return H.split(z, self.spec)


def rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 1e6)
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "laya", "heads"))
    ap.add_argument("--split", default="g1", choices=["g1", "dev", "dev_unseen", "calib"])
    ap.add_argument("--onnx")
    ap.add_argument("--name")
    ap.add_argument("--temps")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    name = a.name or ("heads_onnx" if a.onnx else "heads")
    run = Runner(a.model, a.onnx, a.threads)
    spec = {q: (q, t, o) for q, t, o in run.spec}
    rows = G.load_rows(a.split)[: a.limit or None]
    recs, msgs, ms = [], {}, []
    for n, r in enumerate(rows):
        state, qs, exp, _note = G.prepare(r, a.split)
        t0 = time.perf_counter()
        z = run(state)
        if n:
            ms.append((time.perf_counter() - t0) * 1000)
        msgs[r["id"]] = state["message"]
        for qid in qs:
            if qid in exp:
                recs.append({"id": r["id"], "qid": qid, "t": spec[qid][1], "opts": spec[qid][2],
                             "y": H.label_index(spec[qid], exp[qid]), "z": [round(v, 5) for v in z[qid]],
                             "lang": r.get("lang")})
    out = G.report(recs, msgs, G.read_temps(a.temps))
    out.update(name=name, split=a.split, rows=len(rows), model=a.model, onnx=a.onnx, temps=a.temps or None,
               rebuild_mismatches=0, mismatch_ids=[],
               timing={"one_pass_ms": {"threads": a.threads, "median": round(float(np.median(ms)), 1),
                                       "p95": round(float(np.percentile(ms, 95)), 1)}, "rss_mb": rss_mb()})
    os.makedirs(G.OUT_DIR, exist_ok=True)
    with open(os.path.join(G.OUT_DIR, f"{name}_{a.split}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(G.OUT_DIR, f"{name}_{a.split}_preds.jsonl"), "w", encoding="utf-8") as fh:
        for x in recs:
            fh.write(json.dumps(x) + "\n")
    G.show(out)


if __name__ == "__main__":
    main()
