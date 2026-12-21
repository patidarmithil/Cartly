"""Settings loader. One place that knows file locations, so every module reads the same profile."""

import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


@lru_cache(maxsize=None)
def _yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def settings() -> dict:
    return _yaml("settings.yaml")


def retrieval() -> dict:
    return _yaml("retrieval.yaml")


def category_profiles() -> dict:
    return _yaml("category_profiles.yaml")


def profile_name(name: str | None = None) -> str:
    return name or os.environ.get("CARTLY_PROFILE", "lite")


def data_dir(name: str | None = None) -> Path:
    return ROOT / settings()["profiles"][profile_name(name)]["data_dir"]


def collection(name: str | None = None) -> str:
    return settings()["profiles"][profile_name(name)]["collection"]
