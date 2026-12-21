"""Time the run-time models on one machine with the shipped settings, so two machines can be compared side by side.

    python -X utf8 scripts/bench/machine_bench.py --machine laptop [--threads 2] [--qwen qwen3-0.6b ...] [--no-qwen]

Parts, each at batch 1 and --threads (2 by default, the VM budget), after warm-up calls:
  - text query encoder (Qwen3-Embedding, ONNX variant from settings) on the first 100 G2 queries;
  - SigLIP2 text encoder (ONNX variant from settings) on the same queries;
  - Laya heads (ONNX, settings `laya.agent`) on the first 100 G1 turns, state built by the router path;
  - each Qwen candidate whose GGUF is in models/qwen/, through eval/qwen_bench.py (llama-server, real note prompts).
Also records what the machine reports: CPU model, cores seen, the cgroup CPU quota and memory.

Output: data/eval/machine/<machine>.json, and a short Markdown summary printed at the end.
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
os.environ.setdefault("CARTLY_PROFILE", "full")

import numpy as np  # noqa: E402
import psutil  # noqa: E402

N = 100


def stats(ms):
    return {"median_ms": round(statistics.median(ms), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1), "n": len(ms)}


def machine_info():
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "cores_seen": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)}
    try:
        info["cpus_allowed"] = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    for line in Path("/proc/cpuinfo").read_text().splitlines() if Path("/proc/cpuinfo").exists() else []:
        if line.startswith("model name") or line.startswith("CPU part"):
            info["cpu"] = line.split(":", 1)[1].strip()
            break
    else:
        info.setdefault("cpu", platform.processor())
    q = Path("/sys/fs/cgroup/cpu.max")
    if q.exists():
        quota, period = q.read_text().split()
        info["cgroup_cpus"] = None if quota == "max" else round(int(quota) / int(period), 2)
    m = Path("/sys/fs/cgroup/memory.max")
    if m.exists():
        v = m.read_text().strip()
        info["cgroup_mem_gb"] = None if v == "max" else round(int(v) / 2**30, 1)
    return info


def g2_queries(n):
    with open(ROOT / "data" / "eval" / "g2" / "g2.jsonl", encoding="utf-8") as f:
        return [json.loads(line)["query"] for line in f][:n]


def time_encoder(enc, qs):
    for q in qs[:5]:
        enc.encode(q)
    ms = []
    for q in qs:
        t = time.perf_counter()
        enc.encode(q)
        ms.append((time.perf_counter() - t) * 1000)
    return dict(stats(ms), backend=enc.backend)


def bench_encoders(threads):
    from backend.app.retrieve.encoders import ImageTextEncoder, TextEncoder
    qs = g2_queries(N)
    out = {}
    for name, cls in (("text_encoder", TextEncoder), ("siglip2_text", ImageTextEncoder)):
        t0 = time.perf_counter()
        enc = cls(threads=threads, use_cache=False)
        enc.encode("warm up")
        load_s = round(time.perf_counter() - t0, 1)
        out[name] = dict(time_encoder(enc, qs), load_s=load_s)
        print(name, out[name], flush=True)
    return out


def bench_laya(threads):
    import laya_g1 as G
    from laya_heads_eval import Runner
    from backend.app import config
    c = config.settings()["laya"]["agent"]
    onnx = ROOT / c["onnx_dir"] / f"{c['candidate']}_{c['onnx']}.onnx"
    t0 = time.perf_counter()
    run = Runner(str(ROOT / c["model_dir"]), str(onnx) if onnx.exists() else None, threads)
    load_s = round(time.perf_counter() - t0, 1)
    rows = G.load_rows("g1")[:N]
    states = [G.prepare(r, "g1")[0] for r in rows]
    for s in states[:5]:
        run(s)
    ms = []
    for s in states:
        t = time.perf_counter()
        run(s)
        ms.append((time.perf_counter() - t) * 1000)
    out = dict(stats(ms), backend="onnx-" + c["onnx"] if onnx.exists() else "torch", load_s=load_s)
    print("laya_heads", out, flush=True)
    return out


def bench_qwen(models, prompts):
    import qwen_bench as QB
    from backend.app import config
    cfg = dict(config.settings()["qwen"])
    if os.environ.get("LLAMA_SERVER_BIN"):
        cfg["server"] = dict(cfg["server"], bin=os.environ["LLAMA_SERVER_BIN"])
    msgs = QB.note_prompts(prompts)
    res = []
    for m in models or list(cfg["candidates"]):
        r = QB.bench(m, cfg, msgs)
        print("qwen", json.dumps(r), flush=True)
        res.append(r)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--qwen", nargs="*", default=None, help="keys of qwen.candidates (default: all with a GGUF)")
    ap.add_argument("--no-qwen", action="store_true")
    ap.add_argument("--prompts", type=int, default=10)
    a = ap.parse_args()
    out = {"machine": a.machine, "threads": a.threads, "info": machine_info()}
    print("info", out["info"], flush=True)
    out["encoders"] = bench_encoders(a.threads)
    out["laya"] = bench_laya(a.threads)
    if not a.no_qwen:
        out["qwen"] = bench_qwen(a.qwen, a.prompts)
    path = ROOT / "data" / "eval" / "machine" / f"{a.machine}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print("RESULT " + json.dumps(out), flush=True)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
