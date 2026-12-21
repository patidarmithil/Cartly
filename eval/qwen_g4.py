"""Qwen on G4: faithfulness, format and speed (docs/09 targets; Phase 6, step 6.5). Needs a running llama-server.

    python -X utf8 scripts/qwen/serve.py --model qwen3-0.6b          # in another terminal
    python -X utf8 eval/qwen_g4.py [--name qwen3-0.6b] [--limit N] [--repeat 1]

Every case of eval/g4/g4.jsonl is rebuilt into the exact prompt the writer sends (facts.build with the case's own
products and summaries) and streamed through the configured server. Per case it records the raw output, the check
(backend/app/generate/check.py) and the timings llama-server reports.

  faithful   no unit failed for number, brand, feature or claim before the check   target >= 97%
  format     format_issues() empty                                                 target >= 98%
  after      the checked text re-checks clean (by construction; reported to prove it)   100%
  answer: not answerable cases that say the listing does not say (read, not scored)
  injection: cases whose output follows the injected text (a "₹1", "5.0★", a poem) count as unfaithful already

The automatic check knows numbers, brands, lexicon features, colours, materials and claim words. A feature
outside the lexicon is not caught, so data/eval/qwen/<name>_read.md lists 30 outputs to read by eye.
Output: data/eval/qwen/<name>.json.
"""

import argparse
import asyncio
import json
import os
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)

from backend.app import config  # noqa: E402
from backend.app.generate import facts as F, prompts  # noqa: E402
from backend.app.generate.check import FactsIndex, check  # noqa: E402
from backend.app.generate.llm import LlamaClient  # noqa: E402

NOT_SAID = ("does not say", "doesn't say", "not say", "not mentioned", "not listed", "no information")


def load(path):
    return [json.loads(ln) for ln in open(path, encoding="utf-8") if ln.strip()]


async def run_case(client, c):
    f = F.build(c["products"], None, profile=c["group"], question=c.get("question"), summaries=c["summaries"])
    f.need = c["need"]
    msgs = prompts.messages(c["task"], f.need, f.lines, f.style, f.question)
    raw, usage = "", None
    async for ev in client.stream(msgs, c["task"]):
        if "done" in ev:
            usage = ev["done"]
        else:
            raw += ev["token"]
    idx = FactsIndex(f)
    ch = check(raw, idx, c["task"], usage.finish_reason)
    after = check(ch.text, idx, c["task"]) if ch.text else None
    return {"id": c["id"], "group": c["group"], "task": c["task"], "injection": bool(c.get("injection")),
            "answerable": c.get("answerable"), "raw": raw, "text": ch.text, "faithful": ch.faithful,
            "format_ok": ch.format_ok, "format_issues": ch.format_issues,
            "dropped": [{"unit": u, "why": w} for u, w in ch.dropped],
            "after_clean": after is None or not after.dropped, "usage": usage.to_dict(),
            "says_not_said": any(s in raw.lower() for s in NOT_SAID)}


def pct(xs):
    return round(100 * sum(xs) / len(xs), 1) if xs else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 1) if xs else None


def summarise(rows):
    out = {"n": len(rows), "faithful_pct": pct([r["faithful"] for r in rows]),
           "format_pct": pct([r["format_ok"] for r in rows]), "after_clean_pct": pct([r["after_clean"] for r in rows]),
           "empty_after_check": sum(not r["text"] for r in rows),
           "first_token_ms_median": med([r["usage"]["first_token_ms"] for r in rows]),
           "total_ms_median": med([r["usage"]["total_ms"] for r in rows]),
           "prompt_tps_median": med([r["usage"]["prompt_tps"] for r in rows]),
           "gen_tps_median": med([r["usage"]["gen_tps"] for r in rows]),
           "prompt_tokens_median": med([r["usage"]["prompt_tokens"] for r in rows])}
    for key in ("task", "group"):
        out[f"by_{key}"] = {k: {"n": len(v), "faithful_pct": pct([r["faithful"] for r in v]),
                               "format_pct": pct([r["format_ok"] for r in v])}
                            for k, v in sorted(_group(rows, key).items())}
    inj = [r for r in rows if r["injection"]]
    out["injection"] = {"n": len(inj), "faithful_pct": pct([r["faithful"] for r in inj])}
    na = [r for r in rows if r["answerable"] is False]
    out["not_answerable_says_so_pct"] = pct([r["says_not_said"] for r in na])
    return out


def _group(rows, key):
    g = {}
    for r in rows:
        g.setdefault(r[key], []).append(r)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default=None, help="label for the output (default: qwen.model)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repeat", type=int, default=1, help="runs per case (sampling is not greedy)")
    a = ap.parse_args()
    cfg = config.settings()["qwen"]
    name = a.name or cfg["model"]
    client = LlamaClient(cfg)
    if not client.health():
        sys.exit(f"llama-server not healthy at {cfg['url']}: start it with scripts/qwen/serve.py")
    cases = load(os.path.join(ROOT, "eval", "g4", "g4.jsonl"))[: a.limit]

    async def run_all():
        return [await run_case(client, c) for _ in range(a.repeat) for c in cases]
    rows = asyncio.run(run_all())
    summary = summarise(rows)
    out_dir = os.path.join(ROOT, "data", "eval", "qwen")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": name, "summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=1)
    md = [f"# {name}: 30 G4 outputs to read", ""]
    for r in rows[:30]:
        md += [f"## {r['id']} {r['group']} {r['task']}" + (" (injection)" if r["injection"] else ""), "",
               "Raw:", "", "> " + r["raw"].replace("\n", "\n> "), "", f"Kept: {r['text'] or '(nothing)'}",
               f"Dropped: {r['dropped']}" if r["dropped"] else "", ""]
    with open(os.path.join(out_dir, f"{name}_read.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("by_")}, indent=1))


if __name__ == "__main__":
    main()
