"""Benchmark the Qwen candidates with the real prompt shape (docs/09 Phase 1, docs/07 "Benchmark protocol").

    python -X utf8 eval/qwen_bench.py --machine laptop [--models qwen3-0.6b qwen3.5-0.8b] [--prompts 10]
    python -X utf8 eval/qwen_bench.py --machine vm

For each candidate whose GGUF is in models/qwen/: start llama-server (scripts/qwen/serve.py's command, 2 threads,
one slot), wait for /health, warm up once, then per prompt 3 warm-up and 5 measured runs. Prompts are the first
--prompts note cases of G4, so the cached opening plus ~170 new tokens, the docs/06 shape. Output cap 60 (the note).

Recorded per model: prompt tokens/s, generation tokens/s, first token and total (median and 95th percentile),
peak resident memory of the server process. These fill the docs/07 Phase 1 table, and with eval/qwen_g4.py's
faithfulness they apply docs/06's selection rule (first token <= 2.5 s, 60-token note <= 6 s, faithful >= 97%).
Output: data/eval/qwen/bench_<machine>.json, and the table printed in Markdown.
"""

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "qwen"))

import psutil  # noqa: E402

import serve  # noqa: E402
from backend.app import config  # noqa: E402
from backend.app.generate import facts as F, prompts  # noqa: E402
from backend.app.generate.llm import LlamaClient  # noqa: E402

WARM, MEASURED = 3, 5


def q(xs, p):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return round(xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))], 1)


class PeakRSS(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.proc, self.peak, self.stop = psutil.Process(pid), 0, False

    def run(self):
        while not self.stop:
            try:
                self.peak = max(self.peak, self.proc.memory_info().rss)
            except psutil.Error:
                return
            time.sleep(0.2)


def note_prompts(n):
    cases = [json.loads(ln) for ln in open(os.path.join(ROOT, "eval", "g4", "g4.jsonl"), encoding="utf-8")]
    out = []
    for c in [c for c in cases if c["task"] == "note" and not c.get("injection")][:n]:
        f = F.build(c["products"], None, profile=c["group"], summaries=c["summaries"])
        out.append(prompts.messages("note", c["need"], f.lines, f.style))
    return out


async def one(client, msgs):
    u = None
    async for ev in client.stream(msgs, "note"):
        if "done" in ev:
            u = ev["done"]
    return u


def bench(model, cfg, msgs_list):
    cmd = serve.command(cfg, model)
    if not os.path.exists(cmd[2]):
        return {"model": model, "skipped": f"missing {cmd[2]}"}
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = LlamaClient(cfg)
    try:
        t0 = time.monotonic()
        while not client.health():
            if proc.poll() is not None or time.monotonic() - t0 > 180:
                return {"model": model, "skipped": "server did not start"}
            time.sleep(0.5)
        load_s = time.monotonic() - t0
        rss = PeakRSS(proc.pid)
        rss.start()
        serve.warmup(client)
        runs = []
        for msgs in msgs_list:
            for i in range(WARM + MEASURED):
                u = asyncio.run(one(client, msgs))
                if i >= WARM:
                    runs.append(u.to_dict())
        rss.stop = True
        get = lambda k: [r[k] for r in runs]  # noqa: E731
        return {"model": model, "file": os.path.basename(cmd[2]), "runs": len(runs), "load_s": round(load_s, 1),
                "prompt_tps": q(get("prompt_tps"), 0.5), "gen_tps": q(get("gen_tps"), 0.5),
                "prompt_tokens": q(get("prompt_tokens"), 0.5), "cached_tokens": q(get("cached_tokens"), 0.5),
                "output_tokens": q(get("output_tokens"), 0.5),
                "first_token_ms": {"p50": q(get("first_token_ms"), 0.5), "p95": q(get("first_token_ms"), 0.95)},
                "total_ms": {"p50": q(get("total_ms"), 0.5), "p95": q(get("total_ms"), 0.95)},
                "peak_rss_gb": round(rss.peak / 2**30, 2)}
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, help="laptop or vm (names the output)")
    ap.add_argument("--models", nargs="*", default=None, help="keys of qwen.candidates (default: all)")
    ap.add_argument("--prompts", type=int, default=10)
    ap.add_argument("--threads", type=int, default=None, help="override qwen.server.threads")
    a = ap.parse_args()
    cfg = config.settings()["qwen"]
    if a.threads:
        cfg["server"] = {**cfg["server"], "threads": a.threads}
    msgs_list = note_prompts(a.prompts)
    res = [bench(m, cfg, msgs_list) for m in (a.models or list(cfg["candidates"]))]
    out = os.path.join(ROOT, "data", "eval", "qwen", f"bench_{a.machine}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"machine": a.machine, "threads": cfg["server"]["threads"], "results": res,
                   "median_of": f"{len(msgs_list)} prompts x {MEASURED} runs"}, fh, indent=1)
    print("| Model | Precision | Prompt tok/s | Gen tok/s | First token | 60-token total | RAM |")
    print("|---|---|---|---|---|---|---|")
    for r in res:
        if "skipped" in r:
            print(f"| {r['model']} | | skipped: {r['skipped']} | | | | |")
            continue
        print(f"| {r['model']} | Q4_K_M | {r['prompt_tps']} | {r['gen_tps']} | {r['first_token_ms']['p50']} ms | "
              f"{r['total_ms']['p50']} ms | {r['peak_rss_gb']} GB |")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
