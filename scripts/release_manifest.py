"""Hash the files listed in release/files.yaml into release/manifest.json (Phase 9).

    python -X utf8 scripts/release_manifest.py

Run on the publisher's machine before uploading, after scripts/release_build.py: model files are hashed where
they are, catalog files from the licence-filtered copies under .release/. The manifest goes up with the model repo and the Kaggle dataset
and is committed to git, so scripts/setup.py can check every download against it. Files missing locally are listed
and left out.
"""

import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FILES = ROOT / "release" / "files.yaml"
OUT = ROOT / "release" / "manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    spec = yaml.safe_load(FILES.read_text(encoding="utf-8"))
    paths = {rel: ROOT / rel for rel in spec["models"]["files"]}
    for files in spec["catalog"]["profiles"].values():
        paths.update({rel: ROOT / ".release" / rel for rel in files})
    out, missing = {}, []
    for rel, p in paths.items():
        if not p.exists():
            missing.append(rel)
            continue
        out[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size}
        print(f"{out[rel]['bytes'] / 1e6:9.1f} MB  {rel}", flush=True)
    OUT.write_text(json.dumps({"files": out}, indent=1), encoding="utf-8")
    total = sum(v["bytes"] for v in out.values())
    print(f"{len(out)} files, {total / 1e9:.2f} GB -> {OUT.relative_to(ROOT)}")
    if missing:
        print("missing:", *missing, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
