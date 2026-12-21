"""Step 3.8: upload the Phase 3 artifacts to a private Hugging Face dataset repository.

Usage: python -I -X utf8 s38_push_hub.py <catalog dir> <repo id, e.g. mithilpatidar/cartly-artifacts> [--dry-run]

Needs `pip install huggingface_hub` and a Hugging Face login done by you beforehand (`hf auth login`, which stores
a write token on this machine); the script never asks for or prints a token. It creates the repository as private
if it does not exist and uploads the files listed in manifest.json plus the manifest itself, as one commit named
after the manifest's build time, so every upload is a version that can be pinned at deploy. --dry-run lists what
would be uploaded and checks the checksums without touching the Hub.
"""
import sys, os, json, hashlib

cat_dir, repo = sys.argv[1], sys.argv[2]
dry = "--dry-run" in sys.argv
manifest_path = os.path.join(cat_dir, "manifest.json")
manifest = json.load(open(manifest_path, encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


total = 0
for name, meta in manifest["files"].items():
    path = os.path.join(cat_dir, name)
    if sha(path) != meta["sha256"]:
        sys.exit(f"{name} changed since the manifest was written; run s38_catalog.py again")
    total += meta["bytes"]
    print(f"{name:28s} {meta['bytes'] / 1e6:8.1f} MB")
print(f"{len(manifest['files'])} files, {total / 1e6:.0f} MB, to {repo} (private)")
if dry:
    sys.exit(0)

from huggingface_hub import HfApi, CommitOperationAdd

api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
ops = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=os.path.join(cat_dir, name)) for name in manifest["files"]]
ops.append(CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=manifest_path))
info = api.create_commit(repo, repo_type="dataset", operations=ops,
                         commit_message=f"Phase 3 artifacts, built {manifest['built']}")
print(f"uploaded: {info.commit_url}")
