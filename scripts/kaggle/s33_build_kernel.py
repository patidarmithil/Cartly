"""Build the step 3.3 Kaggle kernel folder: the pilot script with the G5 sample pasted in, plus its metadata.

Usage: python -I -X utf8 s33_build_kernel.py <g5_sample.parquet> <out dir> <kaggle username>
Then: kaggle kernels push -p <out dir>   (uses GPU quota; run only when you mean it)
"""
import sys, os, json

import pandas as pd

src, out, user = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
g5 = pd.read_parquet(src)
sample = [{"id": int(r.g5_id), "asin": r.asin, "title": r.title, "group": r.category_l1, "sub": r.category_l2,
           "role": r.image_role, "img_url": r.image_url} for r in g5.itertuples(index=False)]
blob = json.dumps(sample, ensure_ascii=False)
assert "'''" not in blob
here = os.path.dirname(os.path.abspath(__file__))
code = open(os.path.join(here, "s33_vision_pilot_template.py"), encoding="utf-8").read().replace("__SAMPLE__", blob)
with open(os.path.join(out, "s33_vision_pilot.py"), "w", encoding="utf-8") as fh:
    fh.write(code)
meta = {"id": f"{user}/cartly-s33-vision-pilot", "title": "cartly-s33-vision-pilot", "code_file": "s33_vision_pilot.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
with open(os.path.join(out, "kernel-metadata.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print(f"wrote {out} with {len(sample)} products")
