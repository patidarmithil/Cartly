"""Create (if needed) the private Space and upload the files the bench needs.

    python -X utf8 scripts/bench/space/push.py [--repo mithil77/cartly-bench]
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent

PATTERNS = [
    "backend/**/*.py", "config/**", "eval/*.py", "eval/g4/g4.jsonl", "scripts/qwen/*.py", "scripts/bench/**",
    "data/eval/g1/g1.jsonl", "data/eval/g2/g2.jsonl", "data/catalog/lexicon.json",
    "models/onnx/qwen3_emb_w8.onnx*", "models/onnx/siglip2_text_fp32.onnx*", "models/onnx/laya/heads_fp32.onnx*",
    "models/laya/heads/heads_config.json", "models/laya/heads/heads.safetensors", "models/laya/heads/tokenizer/*",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="mithil77/cartly-bench")
    a = ap.parse_args()
    api = HfApi()
    api.create_repo(a.repo, repo_type="space", space_sdk="docker", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(HERE / "Dockerfile"), path_in_repo="Dockerfile", repo_id=a.repo,
                    repo_type="space")
    api.upload_file(path_or_fileobj=str(HERE / "README.md"), path_in_repo="README.md", repo_id=a.repo,
                    repo_type="space")
    api.upload_folder(folder_path=str(ROOT), repo_id=a.repo, repo_type="space", allow_patterns=PATTERNS,
                      ignore_patterns=["**/__pycache__/**"], commit_message="Bench files")
    print(f"https://huggingface.co/spaces/{a.repo}")


if __name__ == "__main__":
    main()
