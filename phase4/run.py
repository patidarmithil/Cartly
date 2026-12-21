"""Phase 4 runner: one entry point for every Phase 4 task. See phase4/use.md.

    python phase4/run.py <command> [options]

The library code stays where the architecture puts it (backend/app/retrieve/, eval/); this file only
calls it with the right working directory and flags, so you never have to remember module paths.
"""

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "-f", str(ROOT / "deploy" / "docker-compose.yml"), "-p", "cartly"]
PY = [sys.executable, "-X", "utf8"]


def sh(cmd, check=True):
    print(">", " ".join(str(c) for c in cmd), flush=True)
    env = {**os.environ, "PYTHONUTF8": "1"}
    rc = subprocess.call([str(c) for c in cmd], cwd=ROOT, env=env)
    if check and rc != 0:
        sys.exit(rc)
    return rc


def qdrant_up() -> bool:
    try:
        with urllib.request.urlopen("http://localhost:6333/collections", timeout=3) as r:
            print(r.read().decode()[:400])
        return True
    except OSError:
        return False


def need_qdrant():
    if not qdrant_up():
        sys.exit("Qdrant is not reachable on localhost:6333. Start Docker Desktop, then: python phase4/run.py up")


COMMANDS = {
    "up":             "start Qdrant (Docker Desktop must be running)",
    "down":           "stop Qdrant (data is kept in the named volume)",
    "status":         "show whether Qdrant answers and which collections exist",
    "index":          "build a collection: index lite|full [--recreate]",
    "check-encoders": "verify the query encoders against the stored product vectors",
    "bench-encoders": "time the query encoders on CPU",
    "test":           "run all backend tests (rank unit tests + engine integration tests)",
    "search":         "the query tool; all arguments go to the CLI (see use.md)",
    "g2-sample":      "rebuild the G2 hold-out sample and facts batches (overwrites them)",
    "g2-merge":       "join queries_0..4.jsonl into g2.jsonl",
    "ablation":       "run G2 through ablation rows 1-5, 5p and 8 on the full collection",
    "all":            "up, index lite, index full, test, ablation",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        for k, v in COMMANDS.items():
            print(f"  {k:<15} {v}")
        sys.exit(0 if len(sys.argv) < 2 else 2)
    cmd, rest = sys.argv[1], sys.argv[2:]

    if cmd == "up":
        sh(COMPOSE + ["up", "-d"])
    elif cmd == "down":
        sh(COMPOSE + ["down"])
    elif cmd == "status":
        print("Qdrant up" if qdrant_up() else "Qdrant not reachable on localhost:6333")
    elif cmd == "index":
        need_qdrant()
        if not rest or rest[0] not in ("lite", "full"):
            sys.exit("usage: python phase4/run.py index lite|full [--recreate]")
        sh(PY + ["-m", "backend.app.retrieve.index_build", "--profile", rest[0], *rest[1:]])
    elif cmd == "check-encoders":
        sh(PY + ["eval/check_encoders.py", *rest])
    elif cmd == "bench-encoders":
        sh(PY + ["eval/bench_encoders.py", *rest])
    elif cmd == "test":
        sh(PY + ["-m", "pytest", "backend/tests", "-q", *rest])
    elif cmd == "search":
        need_qdrant()
        sh(PY + ["-m", "backend.app.retrieve.cli", *rest], check=False)
    elif cmd == "g2-sample":
        sh(PY + ["-I", "eval/g2/make_sample.py"])
    elif cmd == "g2-merge":
        sh(PY + ["-I", "eval/g2/merge.py"])
    elif cmd == "ablation":
        need_qdrant()
        sh(PY + ["eval/ablation.py", *rest])
    elif cmd == "all":
        sh(COMPOSE + ["up", "-d"])
        need_qdrant()
        for prof in ("lite", "full"):
            sh(PY + ["-m", "backend.app.retrieve.index_build", "--profile", prof, "--recreate"])
        sh(PY + ["-m", "pytest", "backend/tests", "-q"])
        sh(PY + ["eval/ablation.py"])


if __name__ == "__main__":
    main()
