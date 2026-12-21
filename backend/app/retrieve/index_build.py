"""Build the Qdrant collection for one profile (docs/04-retrieval-ranking.md, step 2).

    python -X utf8 -m backend.app.retrieve.index_build --profile lite|full [--recreate]
    python -X utf8 -m backend.app.retrieve.index_build --profile lite|full --patch accessory

One point per catalog row. Named vectors `txt` and `img` (int8 in RAM, originals on disk), sparse
vector `kw` (BM25 term weights, IDF applied by Qdrant). A point carries `img` only when it has one.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models

from backend.app import config
from backend.app.retrieve import ids, payload, sparse

BATCH = 256
WORKERS = 8
INDEXING_THRESHOLD = 10000   # KB; Qdrant's default, restored after the upload

_SCHEMA = {
    "keyword": models.PayloadSchemaType.KEYWORD,
    "bool": models.PayloadSchemaType.BOOL,
    "float": models.PayloadSchemaType.FLOAT,
    "integer": models.PayloadSchemaType.INTEGER,
}


def _dense(dim: int) -> models.VectorParams:
    return models.VectorParams(
        size=dim,
        distance=models.Distance.COSINE,
        on_disk=True,
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, always_ram=True)
        ),
    )


def _load_vectors(data_dir, name: str) -> dict[str, np.ndarray]:
    vec = np.load(data_dir / f"vec_{name}.npy")
    asins = json.load(open(data_dir / f"vec_{name}_asins.json", encoding="utf-8"))
    assert len(asins) == len(vec), f"vec_{name}: {len(vec)} rows, {len(asins)} asins"
    return {a: vec[i] for i, a in enumerate(asins)}


def kw_tokens(row: dict) -> list[str]:
    """kw_text tokens; books also get the author when kw_text lacks it."""
    text = row.get("kw_text") or ""
    author = row.get("author")
    if row.get("category_l1") == "books" and author and author.lower() not in text:
        text = f"{text} {author}"
    return sparse.tokenize(text)


def _client() -> QdrantClient:
    s = config.settings()["qdrant"]
    return QdrantClient(url=s["url"], prefer_grpc=True, timeout=max(s["timeout_s"], 120))


def build(profile: str, recreate: bool = False) -> dict:
    t0 = time.perf_counter()
    name = config.collection(profile)
    data_dir = config.data_dir(profile)
    client = _client()

    if client.collection_exists(name):
        if not recreate:
            raise SystemExit(f"collection {name} exists; pass --recreate to rebuild it")
        client.delete_collection(name)

    df = pd.read_parquet(data_dir / "catalog.parquet")
    rows = df.to_dict("records")
    txt = _load_vectors(data_dir, "txt")
    img = _load_vectors(data_dir, "img")
    tokens = [kw_tokens(r) for r in rows]
    avg_len = float(np.mean([len(t) for t in tokens])) or 1.0
    t_load = time.perf_counter() - t0

    client.create_collection(
        name,
        vectors_config={"txt": _dense(512), "img": _dense(768)},
        sparse_vectors_config={"kw": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),   # no HNSW during upload
    )
    # Payload indexes before upload, so HNSW gets its filter-aware links when it builds.
    for field, kind in payload.INDEXED.items():
        client.create_payload_index(name, field, _SCHEMA[kind], wait=True)

    # Rows are grouped by which vectors they carry, because a columnar Batch needs every vector on every
    # point. Batches upload about twice as fast as PointStructs.
    def group(i: int) -> tuple:
        a = rows[i]["asin"]
        return a in txt, a in img, bool(tokens[i])

    def upload(idx: list[int]) -> int:
        has_txt, has_img, has_kw = group(idx[0])
        asins = [rows[i]["asin"] for i in idx]
        vec = {}
        if has_txt:
            vec["txt"] = np.stack([txt[a] for a in asins]).astype(np.float32).tolist()
        if has_img:
            vec["img"] = np.stack([img[a] for a in asins]).astype(np.float32).tolist()
        if has_kw:
            vec["kw"] = [models.SparseVector(indices=s, values=v)
                         for s, v in (sparse.doc_vector(tokens[i], avg_len) for i in idx)]
        pls = []
        for i in idx:
            p = payload.build_payload(rows[i])
            p["has_vec_img"] = has_img   # the vector actually stored decides, not the catalog flag
            pls.append(p)
        client.upsert(name, models.Batch(ids=[ids.point_id(a) for a in asins], vectors=vec, payloads=pls), wait=True)
        return len(idx)

    groups: dict[tuple, list[int]] = {}
    for i in range(len(rows)):
        groups.setdefault(group(i), []).append(i)
    chunks = [g[s:s + BATCH] for g in groups.values() for s in range(0, len(g), BATCH)]

    t1 = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        sent = sum(ex.map(upload, chunks))
    t_upload = time.perf_counter() - t1

    # Re-enable indexing and wait for the optimizer to finish.
    client.update_collection(name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD))
    t2 = time.perf_counter()
    time.sleep(1)
    while True:
        info = client.get_collection(name)
        if info.status == models.CollectionStatus.GREEN:
            break
        time.sleep(1)
    t_index = time.perf_counter() - t2

    counts = {
        "points": client.count(name, exact=True).count,
        "txt": client.count(name, count_filter=models.Filter(must=[models.HasVectorCondition(has_vector="txt")])).count,
        "img": client.count(name, count_filter=models.Filter(must=[models.HasVectorCondition(has_vector="img")])).count,
        "kw": client.count(name, count_filter=models.Filter(must=[models.HasVectorCondition(has_vector="kw")])).count,
    }
    out = {
        "collection": name, "rows": len(rows), "sent": sent, **counts,
        "indexed_vectors": info.indexed_vectors_count, "segments": info.segments_count,
        "avg_kw_len": round(avg_len, 2),
        "seconds": {"load": round(t_load, 1), "upload": round(t_upload, 1), "index": round(t_index, 1),
                    "total": round(time.perf_counter() - t0, 1)},
    }
    print(json.dumps(out, indent=2))
    return out


def patch(profile: str, fields: list[str]) -> dict:
    """Add payload fields derived in payload.build_payload to an existing collection, without re-uploading vectors.
    Used when a derived field is added later (the `accessory` flag, Phase 8)."""
    t0 = time.perf_counter()
    name = config.collection(profile)
    client = _client()
    df = pd.read_parquet(config.data_dir(profile) / "catalog.parquet")
    by_value: dict[tuple, list[int]] = {}
    for row in df.to_dict("records"):
        p = payload.build_payload(row)
        key = tuple((f, p.get(f)) for f in fields)
        by_value.setdefault(key, []).append(ids.point_id(row["asin"]))
    for f in fields:
        client.create_payload_index(name, f, _SCHEMA[payload.INDEXED[f]], wait=True)
    for key, pids in by_value.items():
        for s in range(0, len(pids), 2000):
            client.set_payload(name, payload=dict(key), points=pids[s:s + 2000], wait=True)
    out = {"collection": name, "fields": fields, "points": len(df), "values": {str(k): len(v) for k, v in by_value.items()},
           "seconds": round(time.perf_counter() - t0, 1)}
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=["lite", "full"], required=True)
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--patch", nargs="+", metavar="FIELD", help="only set these derived payload fields")
    a = ap.parse_args()
    if a.patch:
        patch(a.profile, a.patch)
    else:
        build(a.profile, a.recreate)


if __name__ == "__main__":
    main()
