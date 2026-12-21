"""Start Cartly on this machine with one command (Phase 9, docs/08 "Setup", step 4).

    python -X utf8 scripts/start.py [--profile lite|full] [--no-qwen] [--no-browser]

Starts Qdrant (docker compose), llama-server with the configured Qwen at below-normal priority
(scripts/qwen/serve.py), then the API on 127.0.0.1:8000, and opens the page in the browser. Ctrl+C stops the API
and llama-server; Qdrant keeps running in Docker (`docker compose -p cartly down` stops it).
Without Qwen the app still searches; the note and the free-text answers fall back as docs/12 describes.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
API = "http://127.0.0.1:8000"


def up(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except OSError:
        return False


def wait(url: str, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if up(url):
            return True
        time.sleep(1)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=["lite", "full"], default=os.environ.get("CARTLY_PROFILE", "lite"))
    ap.add_argument("--no-qwen", action="store_true", help="do not start llama-server")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    env = {**os.environ, "CARTLY_PROFILE": a.profile, "PYTHONUTF8": "1"}
    from backend.app import config

    qdrant = config.settings()["qdrant"]["url"]
    if not up(qdrant + "/collections"):
        if shutil.which("docker") is None:
            sys.exit("Docker is not on PATH. Install and start Docker Desktop, then run this again.")
        print("starting Qdrant ...", flush=True)
        if subprocess.call(["docker", "compose", "-f", str(ROOT / "deploy" / "docker-compose.yml"), "-p", "cartly",
                            "up", "-d"], cwd=ROOT) != 0 or not wait(qdrant + "/collections", 60):
            sys.exit("Qdrant did not start. Is Docker Desktop running? Then try: python scripts/doctor.py")

    procs = []
    q = config.settings()["qwen"]
    if not a.no_qwen and q.get("enabled") and not up(q["url"] + "/health"):
        print("starting llama-server ...", flush=True)
        procs.append(subprocess.Popen([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "qwen" / "serve.py")],
                                      cwd=ROOT, env=env))

    print(f"starting the API ({a.profile} profile) ...", flush=True)
    procs.append(subprocess.Popen([sys.executable, "-X", "utf8", "-m", "uvicorn", "backend.app.api.server:app",
                                   "--host", "127.0.0.1", "--port", "8000"], cwd=ROOT, env=env))
    try:
        if not wait(API + "/", 180):
            sys.exit("The API did not answer within 3 minutes. Run: python scripts/doctor.py")
        print(f"Cartly is running at {API}  (Ctrl+C to stop)", flush=True)
        if not a.no_browser:
            webbrowser.open(API)
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("a process stopped; shutting down", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
