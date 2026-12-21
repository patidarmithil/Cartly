"""Compare ONNX encoder variants with the torch fp32 encoders: cosine on real queries, batch-1 latency, memory.

    python -X utf8 scripts/onnx/bench_onnx.py [--n 100] [--variants fp32,w8,w4,dyn8]

Queries are the first n of G2. Torch reference vectors are cached in build/onnx/ref_<model>.npy. Each variant runs
in its own process so memory numbers are clean. Results go to data/eval/bench_onnx.json.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
D = ROOT / "models" / "onnx"
REF = ROOT / "build" / "onnx"


def queries(n):
    with open(ROOT / "data" / "eval" / "g2" / "g2.jsonl", encoding="utf-8") as f:
        return [json.loads(line)["query"] for line in f][:n]


def reference(model, qs):
    path = REF / f"ref_{model}_{len(qs)}.npy"
    if path.exists():
        return np.load(path)
    from backend.app.retrieve.encoders import ImageTextEncoder, TextEncoder
    enc = TextEncoder(use_cache=False) if model == "qwen3_emb" else ImageTextEncoder(use_cache=False)
    v = enc.encode_batch(qs, batch_size=16)
    REF.mkdir(parents=True, exist_ok=True)
    np.save(path, v)
    return v


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def run_variant(model, variant, n):
    """Child process: load one session, time it, print one JSON line."""
    import onnxruntime as ort
    from transformers import AutoTokenizer

    from backend.app.config import settings
    cfg = settings()["encoders"]
    qs = queries(n)
    if model == "qwen3_emb":
        tok = AutoTokenizer.from_pretrained(cfg["txt_model"], padding_side="left")
        texts = [f"Instruct: {cfg['txt_instruction']}\nQuery:{' '.join(q.split())}" for q in qs]

        def feed(t):
            e = tok(t, padding=True, truncation=True, max_length=int(cfg["txt_max_tokens"]), return_tensors="np")
            return {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)}
    else:
        tok = AutoTokenizer.from_pretrained(cfg["img_model"])
        texts = [" ".join(q.split()).lower() for q in qs]

        def feed(t):
            e = tok(t, padding="max_length", max_length=64, truncation=True, return_tensors="np")
            return {"input_ids": e["input_ids"].astype(np.int64)}

    base = rss_mb()
    out = {"model": model, "variant": variant}
    for threads in (2, 8):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.perf_counter()
        sess = ort.InferenceSession(str(D / f"{model}_{variant}.onnx"), so, providers=["CPUExecutionProvider"])
        out[f"load_s_t{threads}"] = round(time.perf_counter() - t0, 1)
        for t in texts[:5]:
            sess.run(None, feed([t]))
        vecs, ts = [], []
        for t in texts:
            f = feed([t])
            s = time.perf_counter()
            vecs.append(sess.run(None, f)[0][0])
            ts.append((time.perf_counter() - s) * 1000)
        ts.sort()
        out[f"t{threads}"] = {"median_ms": round(statistics.median(ts), 1), "p95_ms": round(ts[int(0.95 * len(ts)) - 1], 1)}
        out["rss_mb"] = round(rss_mb() - base)
        if threads == 2:
            np.save(REF / f"out_{model}_{variant}.npy", np.array(vecs))
        del sess
    # batch throughput at 8 threads (evaluation runs)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(D / f"{model}_{variant}.onnx"), so, providers=["CPUExecutionProvider"])
    s = time.perf_counter()
    for i in range(0, len(texts), 16):
        sess.run(None, feed(texts[i:i + 16]))
    out["batch16_qps_t8"] = round(len(texts) / (time.perf_counter() - s), 1)
    print("RESULT " + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--models", default="qwen3_emb,siglip2_text")
    ap.add_argument("--variants", default="fp32,w8,w4,dyn8")
    ap.add_argument("--child", nargs=2)
    a = ap.parse_args()
    if a.child:
        return run_variant(a.child[0], a.child[1], a.n)

    qs = queries(a.n)
    results = []
    for model in a.models.split(","):
        ref = reference(model, qs)
        for variant in a.variants.split(","):
            if not (D / f"{model}_{variant}.onnx").exists():
                continue
            p = subprocess.run([sys.executable, "-X", "utf8", __file__, "--n", str(a.n), "--child", model, variant],
                               capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"})
            line = next((x for x in p.stdout.splitlines() if x.startswith("RESULT ")), None)
            if not line:
                print(model, variant, "FAILED\n", p.stderr[-2000:])
                continue
            r = json.loads(line[7:])
            v = np.load(REF / f"out_{model}_{variant}.npy")
            cos = (v * ref).sum(1) / np.linalg.norm(v, axis=1) / np.linalg.norm(ref, axis=1)
            r["cosine_vs_torch"] = {"mean": round(float(cos.mean()), 4), "min": round(float(cos.min()), 4)}
            results.append(r)
            print(json.dumps(r), flush=True)
    out = ROOT / "data" / "eval" / "bench_onnx.json"
    old = json.loads(out.read_text()) if out.exists() else []
    keep = [o for o in old if (o["model"], o["variant"]) not in {(r["model"], r["variant"]) for r in results}]
    out.write_text(json.dumps(keep + results, indent=1))


if __name__ == "__main__":
    main()
