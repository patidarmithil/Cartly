"""Hybrid search (docs/04-retrieval-ranking.md, step 3): plan filter, three lists in one request, weighted RRF.

The txt, img and kw lists run under the same filter in one query_batch_points call and return ids only.
Fusion is done here, because Qdrant's built-in RRF is unweighted. Payload and image vectors are fetched
afterwards for the fused candidates alone.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from qdrant_client import QdrantClient, grpc, models

from backend.app import config
from backend.app.retrieve import ids, payload, sparse
from backend.app.retrieve.plan import QueryPlan
from backend.app.retrieve.types import Candidate

LISTS = ("txt", "img", "kw")
WEIGHT_KEY = {"txt": "txt", "img": "img", "kw": "sparse"}   # list name -> plan.weights field


@lru_cache(maxsize=2)
def get_client(grpc_: bool = True) -> QdrantClient:
    # Measured on the full collection (data/eval/bench_search.json): gRPC searches faster (p95 ~22 vs ~36 ms),
    # but REST returns payloads faster, because the gRPC client converts payloads to Python slowly.
    # So search runs on get_client() and fetch() reads payloads through get_client(grpc_=False).
    s = config.settings()["qdrant"]
    return QdrantClient(url=s["url"], prefer_grpc=grpc_, timeout=s["timeout_s"])


@lru_cache(maxsize=1)
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(2, thread_name_prefix="qdrant-fetch")


def _img_vectors(client: QdrantClient, collection: str, point_ids: list[int]) -> dict[int, np.ndarray]:
    """Stored img vectors by id. Points without one are left out.

    Read straight from the gRPC response: protobuf floats to numpy are ~2x faster than the client's models.
    """
    if not getattr(client._client, "_prefer_grpc", False):   # a REST (or local) client: the slow, plain way
        recs = client.retrieve(collection, point_ids, with_payload=False, with_vectors=["img"])
        return {r.id: np.asarray(r.vector["img"], dtype=np.float32) for r in recs if (r.vector or {}).get("img")}
    req = grpc.GetPoints(collection_name=collection, ids=[grpc.PointId(num=i) for i in point_ids],
                         with_payload=grpc.WithPayloadSelector(enable=False),
                         with_vectors=grpc.WithVectorsSelector(include=grpc.VectorsSelector(names=["img"])))
    out = {}
    for r in client.grpc_points.Get(req, timeout=config.settings()["qdrant"]["timeout_s"]).result:
        v = r.vectors.vectors.vectors.get("img")
        if v is not None:
            out[r.id.num] = np.array(v.dense.data if v.HasField("dense") else v.data, dtype=np.float32)
    return out


def _match(field: str, values: list) -> models.FieldCondition:
    if payload.INDEXED.get(field) == "bool":
        # a bool field takes one value; "true"/"false" strings are accepted from the plan
        v = values[0]
        return models.FieldCondition(key=field, match=models.MatchValue(value=v if isinstance(v, bool) else str(v).lower() == "true"))
    if field.endswith("_key"):
        values = [str(v).lower() for v in values]
    return models.FieldCondition(key=field, match=models.MatchAny(any=list(values)))


# Accessory cue words beyond understand.rules.ACCESSORY_WORDS, which the device asks below need too.
_FITS_BEFORE = {"for", "with", "my", "compatible", "fits"}
_MORE_ACCESSORY = {"bank", "armband", "backpack", "sleeve", "cooler", "screenguard", "tempered", "selfie", "ring"}


def accessory_exclusion(text: str, cfg: dict, group: str | None = None) -> dict:
    """The device ask in the text: {"groups": its category_l1 values, "l2": category_l2 values to keep out}, or {}.
    For a device ask ("phone under 15000", "iphone 17 pro max", "tv for a bedroom").

    The device's group is kept as a soft filter too (laptop sleeves sit in bags, TV units in home and kitchen).
    The catalog's device groups are mostly accessories (6575 mobiles, 209 of them smartphones), so a device ask
    fills its fused candidates with covers and screen guards before the ranker sees a phone. This is the
    retrieval half of `device_before_accessory`; rank.py's penalty is the other. Empty when the text names no
    device, or names an accessory ("phone cover", "laptop bag", "6000mah battery phone" still counts as a device ask:
    a spec noun only cues an accessory right after the device word). build_filter also drops products whose
    `accessory` payload flag is set (payload.accessory_of), since many covers sit under "All Electronics".
    Applied with the soft filters, so it is relaxed with them when too few products survive.
    """
    from backend.app.understand.rules import ACCESSORY_WORDS, SPEC_NOUNS
    asks = cfg.get("device_asks") or {}
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
             for w in re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split()]
    cues = ACCESSORY_WORDS | _MORE_ACCESSORY
    out: dict = {}
    for ask in asks.values():
        if group is not None and group != ask.get("group"):
            continue       # the plan's group wins: "antivirus for my laptop" is digital, "soundbar for a tv" audio
        dev = set(ask["words"])
        hits = [i for i, w in enumerate(words) if w in dev]
        if not hits:
            continue
        for i, w in enumerate(words):
            if w in cues and (w not in SPEC_NOUNS or i - 1 in hits or (i + 1 < len(words) and words[i + 1] == "for")):
                return {}
        # the device is what the product fits: "soundbar for a 43 inch tv", "laptop ke liye antivirus",
        # "do any of these work with an iphone", "will my laptop fit in it"
        if all(set(words[max(0, i - 4):i]) & _FITS_BEFORE or words[i + 1:i + 3] in (["ke", "liye"], ["ki", "liye"])
               or words[i + 1:i + 2] == ["fit"] for i in hits):
            continue
        for k, src in (("groups", "group"), ("l2", "exclude_l2")):
            vals = src in ask and ([ask[src]] if isinstance(ask[src], str) else ask[src]) or []
            out[k] = list(dict.fromkeys(out.get(k, []) + vals))
    return out


def build_filter(plan: QueryPlan, use_soft: bool = True, price_slack: float = 0.0,
                 device: dict | None = None) -> models.Filter | None:
    """Hard (and soft) filters as must, exclude as must_not, budget as a price range.

    A range condition never matches a missing or null price_inr, so a stated budget drops unpriced products.
    """
    must = [_match(f, v) for f, v in plan.hard_filters.items() if v]
    if use_soft:
        must += [_match(f, v) for f, v in plan.soft_filters.items() if v]
    lo, hi = plan.price.min_inr, plan.price.max_inr
    if plan.price.filter and (lo is not None or hi is not None):
        must.append(models.FieldCondition(key="price_inr", range=models.Range(
            gte=lo, lte=hi * (1 + price_slack) if hi is not None else None)))
    must_not = [_match(f, v) for f, v in plan.exclude.items() if v]
    if use_soft and device:
        if device.get("groups") and "category_l1" not in plan.hard_filters:
            must.append(models.FieldCondition(key="category_l1", match=models.MatchAny(any=device["groups"])))
        if device.get("l2"):
            must_not.append(models.FieldCondition(key="category_l2", match=models.MatchAny(any=device["l2"])))
        must_not.append(models.FieldCondition(key="accessory", match=models.MatchValue(value=True)))
    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


def search_lists(client: QdrantClient, collection: str, *, txt_vec=None, img_vec=None, kw_text: str = "",
                 flt: models.Filter | None = None, limit: int = 100, lists=LISTS, hnsw_ef: int = 128,
                 rescore: bool = True, oversampling: float = 2.0) -> dict[str, list[tuple[int, float]]]:
    """Run the requested lists that have a query, in one request. Returns {list: [(id, score), ...]}."""
    params = models.SearchParams(hnsw_ef=hnsw_ef, quantization=models.QuantizationSearchParams(
        rescore=rescore, oversampling=oversampling))
    queries = {}
    if "txt" in lists and txt_vec is not None:
        queries["txt"] = np.asarray(txt_vec, dtype=np.float32).tolist()
    if "img" in lists and img_vec is not None:
        queries["img"] = np.asarray(img_vec, dtype=np.float32).tolist()
    if "kw" in lists and kw_text:
        sids, svals = sparse.query_vector(kw_text)
        if sids:
            queries["kw"] = models.SparseVector(indices=sids, values=svals)
    out = {name: [] for name in LISTS}
    if not queries:
        return out
    reqs = [models.QueryRequest(query=q, using=name, filter=flt, limit=limit, params=params,
                                with_payload=False, with_vector=False) for name, q in queries.items()]
    for name, res in zip(queries, client.query_batch_points(collection, reqs)):
        out[name] = [(p.id, p.score) for p in res.points]
    return out


def fuse(lists: dict[str, list], weights: dict[str, float], k: int = 60) -> list[tuple[int, float, dict]]:
    """Weighted RRF: sum of weight / (k + rank) over the lists an id appears in. Ranks are 1-based."""
    fused: dict[int, float] = {}
    ranks: dict[int, dict] = {}
    for name in LISTS:
        w = weights.get(WEIGHT_KEY[name], 0.0)
        for rank, (pid, _) in enumerate(lists.get(name) or [], 1):
            fused[pid] = fused.get(pid, 0.0) + w / (k + rank)
            ranks.setdefault(pid, dict.fromkeys(LISTS))[name] = rank
    return sorted(((pid, s, ranks[pid]) for pid, s in fused.items()), key=lambda x: -x[1])


def fetch(client: QdrantClient, collection: str, point_ids: list[int], with_img: bool = True,
          fused: list[tuple[int, float, dict]] | None = None) -> list[Candidate]:
    """Payload and stored img vector for each id, in the order given. Pass fuse() output to fill fused/ranks.

    Image vectors (through `client`) and payloads (through the REST client) are read in parallel; see get_client().
    """
    if not point_ids:
        return []
    vecs = _pool().submit(_img_vectors, client, collection, point_ids) if with_img else None
    rest = get_client(grpc_=False)
    by_id = {r.id: r for r in rest.retrieve(collection, point_ids, with_payload=True, with_vectors=False)}
    vecs = vecs.result() if vecs else {}
    meta = {pid: (s, r) for pid, s, r in fused or []}
    out = []
    for pid in point_ids:
        r = by_id.get(pid)
        if r is None:
            continue
        s, rk = meta.get(pid, (0.0, dict.fromkeys(LISTS)))
        out.append(Candidate(id=pid, asin=r.payload.get("asin"), payload=r.payload, fused=s, ranks=rk,
                             img_vec=vecs.get(pid)))
    return out


def anchor_vectors(client: QdrantClient, collection: str, asin: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Stored (txt, img) vectors of a product, for "more like this". Either is None when absent."""
    recs = client.retrieve(collection, [ids.point_id(asin)], with_payload=False, with_vectors=["txt", "img"])
    if not recs:
        return None, None
    v = recs[0].vector or {}
    as_np = lambda x: np.asarray(x, dtype=np.float32) if x is not None else None
    return as_np(v.get("txt")), as_np(v.get("img"))
