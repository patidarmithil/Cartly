"""Start llama-server with the configured Qwen and warm its prompt cache (docs/06 "Runtime"; Phase 6, step 6.1).

    python -X utf8 scripts/qwen/serve.py                 # start, wait for /health, send the warm-up, keep running
    python -X utf8 scripts/qwen/serve.py --print         # only print the command
    python -X utf8 scripts/qwen/serve.py --warmup-only   # warm a server that is already running
    python -X utf8 scripts/qwen/serve.py --model qwen3.5-0.8b

Everything comes from config/settings.yaml `qwen`: model file (models/qwen/<file>), context, threads, one slot,
memory lock, port. Thinking is switched off twice: by --reasoning off on the server and by the client on
every request, because docs/06 records that some builds ignore one of the two. Build b11516 dropped --mlock
(now --load-mode mmap+mlock) and deprecated --chat-template-kwargs for thinking in favour of --reasoning.

The process runs at below-normal priority (docs/07: search has priority over the note), with `nice` on Linux and
the BELOW_NORMAL class on Windows.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from backend.app import config  # noqa: E402
from backend.app.generate import prompts  # noqa: E402
from backend.app.generate.llm import LlamaClient, QwenUnavailable  # noqa: E402


def command(cfg: dict, model: str) -> list[str]:
    s, m = cfg["server"], cfg["candidates"][model]
    path = ROOT / cfg["model_dir"] / m["file"]
    exe = s["bin"]
    if not Path(exe).is_absolute() and (ROOT / exe).exists():
        exe = str(ROOT / exe)
    cmd = [exe, "-m", str(path), "-c", str(s["ctx"]), "-t", str(s["threads"]), "-np", str(s["parallel"]),
           "--host", "127.0.0.1", "--port", str(s["port"]), "--jinja"]
    if m.get("thinking_kwarg", True):
        cmd += ["--reasoning", "off"]
    if s.get("mlock"):
        cmd += ["--load-mode", "mmap+mlock"]
    return cmd


def warmup(client: LlamaClient) -> dict:
    """One short request: loads the weights into the page cache and puts the fixed opening in the prompt cache."""
    _, u = client.complete(prompts.warmup_messages(), "note")
    return u.to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="a key of qwen.candidates (default: qwen.model)")
    ap.add_argument("--print", action="store_true", help="print the command and stop")
    ap.add_argument("--warmup-only", action="store_true")
    ap.add_argument("--wait-s", type=float, default=120)
    a = ap.parse_args()

    cfg = config.settings()["qwen"]
    model = a.model or cfg["model"]
    cmd = command(cfg, model)
    client = LlamaClient(cfg)
    if a.print:
        print(" ".join(f"'{c}'" if " " in c or "{" in c else c for c in cmd))
        return
    if a.warmup_only:
        print(json.dumps(warmup(client)))
        return

    if not Path(cmd[2]).exists():
        sys.exit(f"model file missing: {cmd[2]} (download {cfg['candidates'][model]['repo']} into {cfg['model_dir']})")
    if not (Path(cmd[0]).exists() or shutil.which(cmd[0])):
        sys.exit(f"llama-server not found: {cmd[0]} (set qwen.server.bin)")
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
    elif shutil.which("nice"):
        cmd = ["nice", "-n", "10"] + cmd
    print("starting:", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, **kw)
    t0 = time.monotonic()
    while not client.health():
        if proc.poll() is not None:
            sys.exit(f"llama-server exited with code {proc.returncode}")
        if time.monotonic() - t0 > a.wait_s:
            proc.terminate()
            sys.exit(f"llama-server not healthy after {a.wait_s} s")
        time.sleep(0.5)
    print(f"healthy after {time.monotonic() - t0:.1f} s", flush=True)
    try:
        print("warm-up:", json.dumps(warmup(client)), flush=True)
    except QwenUnavailable as e:
        print("warm-up failed:", e, flush=True)
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()


if __name__ == "__main__":
    main()
