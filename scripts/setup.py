"""Download everything Cartly needs to run on this machine, check it, and load Qdrant (Phase 9, docs/08 "Setup").

    python -X utf8 scripts/setup.py --profile lite|full [--only models,catalog,upstream,qwen,llama,qdrant]

Steps, each skipped when its files are already there and match release/manifest.json:
  models    shipped weights from the Hugging Face model repo (release/files.yaml `models`)
  catalog   the catalog and vectors for the profile from the Kaggle dataset (needs a Kaggle API token)
  upstream  tokenizers and SigLIP2's image tower from their own Hugging Face repos, at pinned revisions
  qwen      the Qwen GGUF named in config/settings.yaml, at a pinned revision
  llama     the prebuilt llama-server for this platform, from the llama.cpp release page
  qdrant    starts Qdrant (docker compose) and builds the profile's collection if it is missing

Resumable: a broken run is started again with the same command. Downloads land in a `.part` file first and are
moved into place only after the checksum matches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = yaml.safe_load((ROOT / "release" / "files.yaml").read_text(encoding="utf-8"))
MANIFEST_PATH = ROOT / "release" / "manifest.json"
STEPS = ("models", "catalog", "upstream", "qwen", "llama", "qdrant")


def say(msg: str) -> None:
    print(msg, flush=True)


def manifest() -> dict:
    if not MANIFEST_PATH.exists():
        sys.exit("release/manifest.json is missing. It ships with the repository; pull again or re-clone.")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["files"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ok(rel: str, man: dict) -> bool:
    """True when the file is in place with the manifest's size and checksum."""
    p, want = ROOT / rel, man.get(rel)
    if not p.exists() or want is None:
        return p.exists() and want is None
    return p.stat().st_size == want["bytes"] and sha256(p) == want["sha256"]


def place(tmp: Path, rel: str, man: dict) -> None:
    want = man.get(rel)
    if want and sha256(tmp) != want["sha256"]:
        tmp.unlink()
        sys.exit(f"checksum mismatch for {rel}; the download was removed, run setup again")
    dest = ROOT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dest)


# ------------------------------------------------------------------------------------------------ steps

def step_models(profile: str, man: dict) -> None:
    from huggingface_hub import hf_hub_download
    repo = SPEC["models"]["repo"]
    for rel in SPEC["models"]["files"]:
        if ok(rel, man):
            continue
        say(f"  {rel}")
        got = Path(hf_hub_download(repo, rel, local_dir=ROOT / ".setup" / "models"))   # resumes on its own
        tmp = got.with_suffix(got.suffix + ".part")
        shutil.copyfile(got, tmp)
        place(tmp, rel, man)


def step_catalog(profile: str, man: dict) -> None:
    files = [r for r in SPEC["catalog"]["profiles"][profile] if not ok(r, man)]
    if not files:
        return
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
    except Exception as e:  # noqa: BLE001 - no token, or kaggle not installed
        sys.exit("The catalog comes from Kaggle, which needs an API token even for public datasets.\n"
                 "  1. Sign in at https://www.kaggle.com, open Settings, and click 'Create New Token'.\n"
                 "  2. Save the downloaded kaggle.json to %s\n"
                 "  3. Run setup again.\n(%s: %s)" % (Path.home() / ".kaggle" / "kaggle.json", type(e).__name__, e))
    ds = SPEC["catalog"]["dataset"]
    stage = ROOT / ".setup" / "catalog"
    for rel in files:
        say(f"  {rel}")
        name = rel.replace("/", "__")                     # the dataset is flat: data__catalog__catalog.parquet
        api.dataset_download_file(ds, name, path=str(stage), quiet=True)
        got = stage / name
        if not got.exists() and (stage / (name + ".zip")).exists():
            with zipfile.ZipFile(stage / (name + ".zip")) as z:
                z.extractall(stage)
            (stage / (name + ".zip")).unlink()
        tmp = got.with_suffix(got.suffix + ".part")
        os.replace(got, tmp)
        place(tmp, rel, man)


def step_upstream(profile: str, man: dict) -> None:
    from huggingface_hub import snapshot_download
    for u in SPEC["upstream"]["hf"]:
        say(f"  {u['repo']} @ {u['revision'][:8]}")
        snapshot_download(u["repo"], revision=u["revision"], allow_patterns=u["allow"])   # into the HF cache


def step_qwen(profile: str, man: dict) -> None:
    from huggingface_hub import hf_hub_download
    from backend.app import config
    q = config.settings()["qwen"]
    c = q["candidates"][q["model"]]
    dest = ROOT / q["model_dir"] / c["file"]
    want = (SPEC["upstream"]["qwen_gguf"].get("sha256") or {}).get(c["file"])
    if want is None:
        sys.exit(f"no pinned checksum for {c['file']} in release/files.yaml upstream.qwen_gguf.sha256")
    if dest.exists() and sha256(dest) == want:
        return
    say(f"  {c['repo']}/{c['file']}")
    got = Path(hf_hub_download(c["repo"], c["file"], revision=SPEC["upstream"]["qwen_gguf"]["revision"],
                               local_dir=ROOT / ".setup" / "qwen"))
    if sha256(got) != want:
        got.unlink()
        sys.exit(f"checksum mismatch for {c['file']}; the download was removed, run setup again")
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(got, dest)


def platform_key() -> str:
    s, m = platform.system(), platform.machine().lower()
    if s == "Windows" and m in ("amd64", "x86_64"):
        return "windows-x64"
    if s == "Linux" and m in ("x86_64", "amd64"):
        return "linux-x64"
    if s == "Darwin" and m in ("arm64", "aarch64"):
        return "macos-arm64"
    sys.exit(f"no prebuilt llama-server for {s} {m}; build llama.cpp from source and set qwen.server.bin")


def step_llama(profile: str, man: dict) -> None:
    from backend.app import config
    srv = config.settings()["qwen"]["server"]
    if (ROOT / srv["bin"]).exists():
        return
    ls = SPEC["upstream"]["llama_server"]
    if srv["build"] != ls["build"]:
        sys.exit(f"settings.yaml asks for llama.cpp {srv['build']}, release/files.yaml pins {ls['build']}; "
                 "add the new build's asset checksums there first")
    asset = ls["assets"][platform_key()]
    url = ls["url"].format(build=ls["build"], asset=asset["file"])
    stage = ROOT / ".setup" / "llama"
    stage.mkdir(parents=True, exist_ok=True)
    apath = stage / asset["file"]
    if not apath.exists() or sha256(apath) != asset["sha256"]:    # a cached archive is checked again too
        say(f"  {url}")
        part = stage / (asset["file"] + ".part")
        urllib.request.urlretrieve(url, part)
        if sha256(part) != asset["sha256"]:
            part.unlink()
            sys.exit(f"checksum mismatch for {asset['file']}; the download was removed, run setup again")
        os.replace(part, apath)
    dest = (ROOT / srv["bin"]).parent
    dest.mkdir(parents=True, exist_ok=True)
    if asset["file"].endswith(".zip"):
        with zipfile.ZipFile(apath) as z:
            z.extractall(dest)
    else:
        with tarfile.open(apath) as t:
            t.extractall(dest, filter="data")              # no absolute paths, no links out of dest
    # some release archives nest everything under build/bin or a top folder
    if not (ROOT / srv["bin"]).exists():
        found = next(dest.rglob(Path(srv["bin"]).name), None)
        if found is not None:
            for f in found.parent.iterdir():
                shutil.move(str(f), dest / f.name)
    if not (ROOT / srv["bin"]).exists():
        sys.exit(f"llama-server not found in {asset['file']}; set qwen.server.bin in config/settings.yaml")


def step_qdrant(profile: str, man: dict) -> None:
    from backend.app import config
    if shutil.which("docker") is None:
        sys.exit("Docker is not installed or not on PATH. Install Docker Desktop, start it, and run setup again.")
    rc = subprocess.call(["docker", "compose", "-f", str(ROOT / "deploy" / "docker-compose.yml"), "-p", "cartly",
                          "up", "-d"], cwd=ROOT)
    if rc != 0:
        sys.exit("docker compose failed. Is Docker Desktop running?")
    from qdrant_client import QdrantClient
    import time
    client = QdrantClient(url=config.settings()["qdrant"]["url"], timeout=10)
    for _ in range(30):
        try:
            client.get_collections()
            break
        except Exception:  # noqa: BLE001 - still starting
            time.sleep(2)
    if client.collection_exists(config.collection(profile)):
        say(f"  collection {config.collection(profile)} already there")
        return
    from backend.app.retrieve import index_build
    index_build.build(profile)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=["lite", "full"], default="lite")
    ap.add_argument("--only", help="comma-separated steps: " + ",".join(STEPS))
    a = ap.parse_args()
    steps = a.only.split(",") if a.only else STEPS
    bad = set(steps) - set(STEPS)
    if bad:
        sys.exit(f"unknown steps: {sorted(bad)}")
    os.environ["CARTLY_PROFILE"] = a.profile
    man = manifest()
    for s in steps:
        say(f"[{s}]")
        globals()[f"step_{s}"](a.profile, man)
    say(f"Setup done for the {a.profile} profile. Start Cartly with: python scripts/start.py --profile {a.profile}")


if __name__ == "__main__":
    main()
