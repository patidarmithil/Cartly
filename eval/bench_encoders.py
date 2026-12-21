"""Latency / memory / throughput benchmark for the query encoders. Writes data/eval/bench_encoders.json.

Run from the project root:  python -X utf8 eval/bench_encoders.py
Each (model, precision) runs in its own subprocess so peak RSS is per model. Cosine of int8 to fp32 is
computed on 100 queries.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "eval" / "bench_encoders.json"
N_LAT, N_BATCH = 100, 2000


def make_queries(n, seed=1):
    import pandas as pd
    rng = np.random.default_rng(seed)
    cat = pd.read_parquet(ROOT / "data" / "catalog" / "lite" / "catalog.parquet", columns=["title", "category_l2", "brand", "colors", "gender"])
    adjs = ["black", "red", "blue", "cheap", "best", "premium", "wireless", "lightweight", "organic", "sugar free",
            "16gb", "waterproof", "cotton", "leather", "small", "large", "stainless steel", "for kids"]
    who = ["men", "women", "kids", "boys", "girls", "office", "gym", "home", "travel", "gift", "monsoon", "winter"]
    out, seen = [], set()
    cats = [str(c).replace("_", " ") for c in cat.category_l2.dropna().unique()]
    titles = [t for t in cat.title.dropna() if len(t.split()) >= 3]
    while len(out) < n:
        r = rng.random()
        if r < 0.4:
            q = f"{rng.choice(adjs)} {rng.choice(cats)} for {rng.choice(who)}"
        elif r < 0.8:
            t = titles[rng.integers(len(titles))].lower().split()
            q = " ".join(t[:int(rng.integers(2, 7))])
        else:
            q = f"{rng.choice(cats)} under {int(rng.choice([199, 499, 999, 1999, 4999, 9999]))}"
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out


def pct(a, p):
    return float(np.percentile(a, p))


def worker(kind, int8, out_npy):
    import psutil
    import torch
    from backend.app.retrieve.encoders import ImageTextEncoder, TextEncoder
    proc = psutil.Process()
    qs = make_queries(N_BATCH)
    cls = TextEncoder if kind == "txt" else ImageTextEncoder
    enc = cls(threads=2, int8=int8, use_cache=False)
    t0 = time.perf_counter()
    enc.encode("warmup query")
    res = {"load_s": round(time.perf_counter() - t0, 2), "rss_after_load_mb": round(proc.memory_info().rss / 2**20)}
    lat = {}
    for th in (2, 8):
        enc.set_threads(th)
        for q in qs[:5]:
            enc.encode(q)
        ts = []
        for q in qs[:N_LAT]:
            t = time.perf_counter()
            enc.encode(q)
            ts.append((time.perf_counter() - t) * 1000)
        lat[f"threads{th}"] = {"median_ms": round(pct(ts, 50), 1), "p95_ms": round(pct(ts, 95), 1)}
    res["latency"] = lat
    np.save(out_npy, enc.encode_batch(qs[:N_LAT], batch_size=32))
    enc.set_threads(8)
    t = time.perf_counter()
    enc.encode_batch(qs, batch_size=32)
    dt = time.perf_counter() - t
    res["batch_threads8"] = {"queries": len(qs), "seconds": round(dt, 1), "qps": round(len(qs) / dt, 1)}
    res["peak_rss_mb"] = round(proc.memory_info().peak_wset / 2**20)
    print("RESULT " + json.dumps(res))


def main():
    tmp = Path(tempfile.mkdtemp())
    results = {"cpu_threads_available": os.cpu_count(), "torch": None, "models": {}}
    import torch
    results["torch"] = torch.__version__
    for kind in ("txt", "img"):
        npy = {}
        for int8 in (False, True):
            tag = "int8" if int8 else "fp32"
            npy[tag] = tmp / f"{kind}_{tag}.npy"
            p = subprocess.run([sys.executable, "-X", "utf8", __file__, "--worker", kind, str(int(int8)), str(npy[tag])],
                               capture_output=True, text=True, cwd=ROOT)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if not line:
                print(p.stdout[-2000:], p.stderr[-3000:])
                raise SystemExit(f"worker {kind} {tag} failed")
            r = json.loads(line[0][7:])
            results["models"].setdefault(kind, {})[tag] = r
            print(kind, tag, json.dumps(r), flush=True)
        a, b = np.load(npy["fp32"]), np.load(npy["int8"])
        c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        results["models"][kind]["int8_cosine_vs_fp32"] = {"mean": round(float(c.mean()), 4), "min": round(float(c.min()), 4), "n": len(c)}
        print(kind, "int8 cosine", results["models"][kind]["int8_cosine_vs_fp32"], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], bool(int(sys.argv[3])), sys.argv[4])
    else:
        main()
