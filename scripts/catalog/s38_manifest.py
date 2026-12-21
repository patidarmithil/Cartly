"""Step 3.8: write manifest.json, the list of Phase 3 artifacts with sizes and checksums that s38_push_hub.py uploads.

Usage: python -I -X utf8 s38_manifest.py <catalog dir>

Run it last, after s38_catalog.py, s38_lite.py and s38_sqlite.py, so every checksum matches the file on disk. Files
that do not exist yet (vectors before step 3.7) are left out and named in `absent`.
"""
import sys, os, json, hashlib, datetime

cat_dir = sys.argv[1]
FILES = ["catalog.parquet", "catalog.sqlite", "catalog_report.json", "books_reviews.parquet", "kw_text.parquet",
         "vec_txt.npy", "vec_txt_asins.json", "vec_img.npy", "vec_img_asins.json",
         "lite/catalog.parquet", "lite/catalog.sqlite", "lite/books_reviews.parquet",
         "lite/vec_txt.npy", "lite/vec_txt_asins.json", "lite/vec_img.npy", "lite/vec_img_asins.json"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


report = json.load(open(os.path.join(cat_dir, "catalog_report.json"), encoding="utf-8"))
present = [f for f in FILES if os.path.exists(os.path.join(cat_dir, f))]
manifest = {"built": datetime.datetime.now().isoformat(timespec="seconds"), "rows": report["products"],
            "missing_inputs": report["missing_inputs"],
            "models": {"vision": "Qwen/Qwen3-VL-4B-Instruct", "teacher": "Qwen/Qwen3-4B-Instruct-2507",
                       "text_embedding": "Qwen/Qwen3-Embedding-0.6B (512 dims)",
                       "image_embedding": "google/siglip2-base-patch16-224"},
            "files": {f: {"bytes": os.path.getsize(os.path.join(cat_dir, f)), "sha256": sha(os.path.join(cat_dir, f))}
                      for f in present},
            "absent": [f for f in FILES if f not in present]}
with open(os.path.join(cat_dir, "manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=1)
print(f"{len(present)} files, {sum(m['bytes'] for m in manifest['files'].values()) / 1e6:.0f} MB; "
      f"absent: {', '.join(manifest['absent']) or 'none'}")
