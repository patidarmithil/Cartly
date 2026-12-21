"""Check a Cartly install and say what is wrong (Phase 9, docs/08 "Setup", step 5).

    python -X utf8 scripts/doctor.py [--profile lite|full] [--hash]

Checks, in order: the files from release/manifest.json (sizes; checksums with --hash), Docker and Qdrant with the
profile's collection, llama-server, the API, memory used by Cartly's processes, and a 10-query search smoke test
with timings. Paste its output into an issue when something does not work.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SMOKE = ["red saree for wedding", "running shoes for men under 3000", "phone under 15000 with best camera",
         "laptop for coding under 60000", "bluetooth earphones with long battery", "non stick kadai",
         "atomic habits book", "almonds 1kg", "kids remote control car", "gold plated earrings"]
results: list[tuple[str, bool, str]] = []


def check(name: str, good: bool, detail: str = "") -> bool:
    results.append((name, good, detail))
    print(f"[{'ok' if good else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return good


def get(url: str, timeout: float = 3.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except OSError as e:
        return None, str(e).encode()


def files(profile: str, hash_: bool) -> None:
    import yaml
    man_path = ROOT / "release" / "manifest.json"
    if not check("release manifest", man_path.exists(), str(man_path.relative_to(ROOT))):
        return
    man = json.loads(man_path.read_text(encoding="utf-8"))["files"]
    spec = yaml.safe_load((ROOT / "release" / "files.yaml").read_text(encoding="utf-8"))
    want = spec["models"]["files"] + spec["catalog"]["profiles"][profile]
    bad = []
    for rel in want:
        p, m = ROOT / rel, man.get(rel)
        if not p.exists():
            bad.append(f"{rel} missing")
        elif m and p.stat().st_size != m["bytes"]:
            bad.append(f"{rel} size {p.stat().st_size} != {m['bytes']}")
        elif m and hash_:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            if h.hexdigest() != m["sha256"]:
                bad.append(f"{rel} checksum differs")
    check(f"files for {profile} ({len(want)})", not bad, "; ".join(bad[:4]) or ("checksums match" if hash_ else ""))


def services(profile: str) -> bool:
    from backend.app import config
    s = config.settings()
    st, body = get(s["qdrant"]["url"] + "/collections/" + config.collection(profile))
    q_ok = st == 200
    n = json.loads(body).get("result", {}).get("points_count") if q_ok else None
    check("Qdrant and collection " + config.collection(profile), q_ok,
          f"{n} points" if q_ok else "not reachable: start Docker Desktop, then python scripts/start.py")
    qw = s["qwen"]
    st, _ = get(qw["url"] + "/health")
    check("llama-server (Qwen)", True,   # optional: without it the app still searches
          "running" if st == 200 else "not running: notes fall back to the template (start.py starts it)")
    st, _ = get("http://127.0.0.1:8000/")
    check("API on 127.0.0.1:8000", True, "running" if st == 200 else "not running (fine if you only run doctor)")
    return q_ok


def memory() -> None:
    try:
        import psutil
    except ImportError:
        check("memory", True, "psutil not installed, skipped")
        return
    names = {"llama-server": 0.0, "uvicorn": 0.0, "vmmem": 0.0}
    for p in psutil.process_iter(["name", "cmdline", "memory_info"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            mb = p.info["memory_info"].rss / 1e6
        except (psutil.Error, TypeError):
            continue
        if "llama-server" in (p.info["name"] or ""):
            names["llama-server"] += mb
        elif "uvicorn" in cmd and "backend.app.api.server" in cmd:
            names["uvicorn"] += mb
        elif (p.info["name"] or "").lower().startswith("vmmem"):
            names["vmmem"] += mb
    check("memory (resident)", True, ", ".join(f"{k} {v / 1000:.2f} GB" for k, v in names.items()) +
          " (vmmem is all of Docker's WSL VM, not only Qdrant)")


def smoke(profile: str) -> None:
    from backend.app.retrieve.engine import search, warmup
    from backend.app.retrieve.plan import QueryPlan
    t0 = time.perf_counter()
    warmup(profile, encoders=True)
    check("models load", True, f"{time.perf_counter() - t0:.1f} s")
    ms, empty = [], []
    for q in SMOKE:
        t = time.perf_counter()
        res = search(QueryPlan(search_text=q), profile=profile)
        ms.append((time.perf_counter() - t) * 1000)
        if not res["items"]:
            empty.append(q)
    check("search smoke test (10 queries)", not empty,
          f"median {statistics.median(ms):.0f} ms, max {max(ms):.0f} ms" + (f"; empty: {empty}" if empty else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=["lite", "full"], default=os.environ.get("CARTLY_PROFILE", "lite"))
    ap.add_argument("--hash", action="store_true", help="also check checksums (slow: reads every file)")
    a = ap.parse_args()
    os.environ["CARTLY_PROFILE"] = a.profile
    import platform
    print(f"Cartly doctor: {a.profile} profile, Python {platform.python_version()}, {platform.platform()}")
    files(a.profile, a.hash)
    if services(a.profile):
        smoke(a.profile)
    memory()
    failed = [n for n, g, _ in results if not g]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed" + (f"; failed: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
