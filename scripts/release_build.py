"""Write the licence-filtered catalog copies that go to the public Kaggle dataset (Phase 9; docs/14).

    python -X utf8 scripts/release_build.py

For each profile, reads <data_dir>/catalog.parquet and writes the same files under .release/ at the same relative
paths, without the rows docs/14 leaves out: products whose only source is C (McAuley Amazon Reviews 2023: no
licence stated; dropped on 2026-10-28, your call) or D (Kaggle, "other" licence). Vectors and their ASIN lists are
cut to the kept rows, and the lexicon is rebuilt from the kept catalog. Then run
`python -X utf8 scripts/release_manifest.py` to hash these copies; setup.py checks downloads against that.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "understand"))
OUT = ROOT / ".release"
DROP_SOURCES = {"c", "d"}      # a product is dropped when every one of its sources is in here


def kept(sources) -> bool:
    parts = set(str(sources).split("+"))
    return not parts <= DROP_SOURCES


def build(profile: str, files: list[str]) -> dict:
    from backend.app import config
    src = config.data_dir(profile)
    rel_dir = src.relative_to(ROOT)
    dst = OUT / rel_dir
    dst.mkdir(parents=True, exist_ok=True)
    cat = pd.read_parquet(src / "catalog.parquet")
    keep = cat["sources"].map(kept)
    out = cat[keep].reset_index(drop=True)
    out.to_parquet(dst / "catalog.parquet", index=False)
    asins = set(out["asin"])
    vec = {}
    for name in ("txt", "img"):
        ids = json.load(open(src / f"vec_{name}_asins.json", encoding="utf-8"))
        m = np.load(src / f"vec_{name}.npy", mmap_mode="r")
        rows = [i for i, a in enumerate(ids) if a in asins]
        np.save(dst / f"vec_{name}.npy", np.asarray(m[rows]))
        json.dump([ids[i] for i in rows], open(dst / f"vec_{name}_asins.json", "w", encoding="utf-8"))
        vec[name] = len(rows)
    # the lexicon from the kept catalog: build_lexicon reads and writes <data_dir>, so point it here for the call
    import build_lexicon
    real = config.data_dir
    config.data_dir = lambda p=None: dst
    try:
        build_lexicon.build(profile)
    finally:
        config.data_dir = real
    missing = [f for f in files if not (ROOT / ".release" / f).exists()]
    if missing:
        sys.exit(f"release_build did not write {missing}; update release/files.yaml or this script")
    by_source = cat.loc[~keep, "sources"].astype(str).value_counts().to_dict()
    return {"profile": profile, "rows": len(out), "dropped": int((~keep).sum()), "dropped_by_source": by_source,
            "vectors": vec}


def main():
    spec = yaml.safe_load((ROOT / "release" / "files.yaml").read_text(encoding="utf-8"))
    if OUT.exists():
        shutil.rmtree(OUT)
    report = [build(p, files) for p, files in spec["catalog"]["profiles"].items()]
    (OUT / "release_build.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
