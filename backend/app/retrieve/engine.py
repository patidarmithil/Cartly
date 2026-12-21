"""The retrieval engine (docs/04-retrieval-ranking.md): plan -> encode -> search -> fuse -> fetch -> rank -> relax if needed.

    search(plan, profile="full") -> {"items": [Ranked x 12], "relax_step", "message", "known_item", "timings_ms", ...}

`profile` is the data profile (lite/full, config/settings.yaml), not the category profile; that one is plan.profile.
`stages` switches parts off for the ablation, e.g. {"lists": ("kw",), "rank": False, "variety": False, "relax": False}.
With rank off the order is the fused score.

Fetch reads payloads and img vectors either from Qdrant (search.fetch) or, when retrieval.yaml fetch.payload_cache is
true, from an in-process cache built once from the profile's catalog.parquet and vec_img.npy (see PayloadCache).
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np
from qdrant_client import models

from backend.app import config
from backend.app.retrieve import ids, payload as payload_mod
from backend.app.retrieve.plan import QueryPlan
from backend.app.retrieve.profiles import get_profile, weights_for
from backend.app.retrieve.rank import diversify, known_item, rank
from backend.app.retrieve.relax import relaxation_steps
from backend.app.retrieve.search import LISTS, WEIGHT_KEY, accessory_exclusion, build_filter, fetch, fuse, get_client, search_lists
from backend.app.retrieve.types import Candidate, Ranked

DEFAULT_STAGES = {"lists": LISTS, "rank": True, "variety": True, "relax": True, "known_item": True}
ANCHOR_BLEND = 0.6          # "similar, but changed": normalise(0.6 x anchor_img + 0.4 x text_vec)


# ---------- payload cache ----------

class PayloadCache:
    """point id -> payload (payload.build_payload, as indexed) and img vector (float16 matrix row)."""

    def __init__(self, profile: str | None = None):
        import pandas as pd
        d = config.data_dir(profile)
        import pyarrow.parquet as pq
        have = set(pq.read_schema(d / "catalog.parquet").names)
        cols = [c for c in dict.fromkeys(list(payload_mod.INDEXED) + payload_mod.CARD + ["brand", "author"]) if c in have]
        df = pd.read_parquet(d / "catalog.parquet", columns=cols)
        img_asins = json.load(open(d / "vec_img_asins.json", encoding="utf-8"))
        self.img = np.load(d / "vec_img.npy")                         # float16, kept as is
        if self.img.dtype != np.float16:
            self.img = self.img.astype(np.float16)
        img_row = {a: i for i, a in enumerate(img_asins)}
        self.payloads: dict[int, dict] = {}
        self.img_row: dict[int, int] = {}
        for row in df.to_dict("records"):
            p = payload_mod.build_payload(row)
            p["has_vec_img"] = row["asin"] in img_row               # as index_build stores it
            pid = ids.point_id(row["asin"])
            self.payloads[pid] = p
            if row["asin"] in img_row:
                self.img_row[pid] = img_row[row["asin"]]
        del df
        try:
            import pyarrow
            pyarrow.default_memory_pool().release_unused()
        except Exception:
            pass

    def get(self, pid: int) -> tuple[dict | None, np.ndarray | None]:
        p = self.payloads.get(pid)
        r = self.img_row.get(pid)
        return (dict(p) if p is not None else None), (self.img[r].astype(np.float32) if r is not None else None)


_CACHES: dict[str, PayloadCache] = {}
_CACHE_LOCK = threading.Lock()


def payload_cache(profile: str | None = None) -> PayloadCache:
    name = config.profile_name(profile)
    with _CACHE_LOCK:
        if name not in _CACHES:
            _CACHES[name] = PayloadCache(name)
        return _CACHES[name]


def _use_cache(cfg: dict) -> bool:
    return bool((cfg.get("fetch") or {}).get("payload_cache", False))


def fetch_cached(cache: PayloadCache, point_ids: list[int], with_img: bool,
                 fused: list[tuple[int, float, dict]] | None = None) -> list[Candidate]:
    meta = {pid: (s, r) for pid, s, r in fused or []}
    out = []
    for pid in point_ids:
        p, v = cache.get(pid)
        if p is None:
            continue
        s, rk = meta.get(pid, (0.0, dict.fromkeys(LISTS)))
        out.append(Candidate(id=pid, asin=p.get("asin"), payload=p, fused=s, ranks=rk, img_vec=v if with_img else None))
    return out


def _fetch(client, collection, profile, cfg, point_ids, with_img, fused):
    if _use_cache(cfg):
        return fetch_cached(payload_cache(profile), point_ids, with_img, fused)
    return fetch(client, collection, point_ids, with_img=with_img, fused=fused)


def warmup(profile: str | None = None, encoders: bool = False) -> None:
    """Load the payload cache, open the Qdrant connections and optionally load the encoders, outside any timing."""
    cfg = config.retrieval()
    if _use_cache(cfg):
        payload_cache(profile)
    client = get_client()
    client.count(config.collection(profile), exact=False)
    get_client(grpc_=False).count(config.collection(profile), exact=False)
    if encoders:
        from backend.app.retrieve.encoders import get_image_text_encoder, get_text_encoder
        get_text_encoder().encode("warm up")
        get_image_text_encoder().encode("warm up")


# ---------- helpers ----------

def _norm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _exclude_id(flt: models.Filter | None, pid: int) -> models.Filter:
    cond = models.HasIdCondition(has_id=[pid])
    if flt is None:
        return models.Filter(must_not=[cond])
    return models.Filter(must=flt.must, should=flt.should, must_not=list(flt.must_not or []) + [cond])


def _anchor(client, collection, profile, cfg, asin: str):
    """(txt_vec, img_vec, payload) of the anchor product; all None when it is not in the collection."""
    pid = ids.point_id(asin)
    recs = client.retrieve(collection, [pid], with_payload=not _use_cache(cfg), with_vectors=["txt", "img"])
    if not recs:
        return None, None, None
    v = recs[0].vector or {}
    as_np = lambda x: np.asarray(x, dtype=np.float32) if x is not None else None
    pl = payload_cache(profile).get(pid)[0] if _use_cache(cfg) else recs[0].payload
    return as_np(v.get("txt")), as_np(v.get("img")), pl


def _as_ranked(c: Candidate) -> Ranked:
    return Ranked(asin=c["asin"], score=round(c["fused"], 6), features={"relevance": c["fused"]}, reasons=[],
                  payload=c["payload"])


class _Clock:
    def __init__(self):
        self.t = {}

    def add(self, name: str, t0: float) -> float:
        now = time.perf_counter()
        self.t[name] = self.t.get(name, 0.0) + (now - t0) * 1000
        return now


# ---------- search ----------

def search(plan: QueryPlan | dict, *, profile: str | None = None, txt_vec=None, img_vec=None, prefs: dict | None = None,
           stages: dict | None = None, client=None, cfg: dict | None = None) -> dict:
    t_start = time.perf_counter()
    plan = plan if isinstance(plan, QueryPlan) else QueryPlan.model_validate(plan)
    cfg = cfg or config.retrieval()
    st = {**DEFAULT_STAGES, **(stages or {})}
    allowed = set(st["lists"])
    lc = cfg["lists"]
    shown = lc["shown"]
    client = client or get_client()
    collection = config.collection(profile)
    clock = _Clock()
    text = (plan.search_text or "").strip()
    message = None

    # anchor: stored vectors are the query ("more like this"), or are blended with the text ("similar, but changed")
    exclude_pid = None
    a_txt = a_img = None
    if plan.anchor is not None:
        t0 = time.perf_counter()
        a_txt, a_img, a_pl = _anchor(client, collection, profile, cfg, plan.anchor.asin)
        clock.add("anchor", t0)
        if a_pl is None:
            message = "That product was not found; searching by text instead" if text else "That product was not found"
            plan = plan.model_copy(update={"anchor": None})
        else:
            exclude_pid = ids.point_id(plan.anchor.asin)
            upd = {}
            if plan.profile is None and a_pl.get("category_l1"):
                upd["profile"] = a_pl["category_l1"]
            if a_img is None and not text:
                # no image vector (books, grocery, digital): text vector plus shared topics, author or brand as boosts
                boosts = dict(plan.boosts)
                for f in ("topics", "author_key", "brand_key"):
                    vals = a_pl.get(f)
                    vals = vals if isinstance(vals, list) else ([vals] if vals else [])
                    if vals and f not in boosts:
                        boosts[f] = vals
                upd["boosts"] = boosts
            if upd:
                plan = plan.model_copy(update=upd)
            use = plan.anchor.use
            if use not in ("image", "both"):
                a_img = None
            if use not in ("text", "both"):
                a_txt = None

    w = weights_for(plan, cfg["presets"])
    run = {name for name in LISTS if name in allowed and w.get(WEIGHT_KEY[name], 0) > 0}
    if "kw" in run and not text:
        run.discard("kw")

    # encode only what will run and was not supplied
    q_txt = txt_vec
    if "txt" in run and q_txt is None:
        if a_txt is not None:
            q_txt = a_txt
        elif text:
            t0 = time.perf_counter()
            from backend.app.retrieve.encoders import get_text_encoder
            q_txt = get_text_encoder().encode(text)
            clock.add("encode_txt", t0)
    q_img = img_vec
    if "img" in run and q_img is None:
        siglip = None
        if text and (a_img is not None or a_txt is None):
            t0 = time.perf_counter()
            from backend.app.retrieve.encoders import get_image_text_encoder
            siglip = get_image_text_encoder().encode(text)
            clock.add("encode_img", t0)
        if a_img is not None and siglip is not None:
            q_img = _norm(ANCHOR_BLEND * _norm(a_img) + (1 - ANCHOR_BLEND) * _norm(siglip))
        else:
            q_img = a_img if a_img is not None else siglip
    if q_txt is None:
        run.discard("txt")
    if q_img is None:
        run.discard("img")

    # search, relaxing step by step while too few survive
    steps = relaxation_steps(plan, cfg) if st["relax"] else iter([(0, plan.model_copy(deep=True), True, 0.0, None)])
    device = accessory_exclusion(text, cfg, plan.profile) if st.get("device_asks", st["rank"]) and plan.anchor is None else {}
    attempts = 0
    relax_step, p_used, lists, fused = 0, plan, {n: [] for n in LISTS}, []
    # device asks go with the ranker (the retrieval half of device_before_accessory), so ablation rows 1-7 stay as run
    for step, p, use_soft, slack, msg in steps:
        attempts += 1
        t0 = time.perf_counter()
        flt = build_filter(p, use_soft=use_soft, price_slack=slack, device=device)
        if exclude_pid is not None:
            flt = _exclude_id(flt, exclude_pid)
        lists = search_lists(client, collection, txt_vec=q_txt, img_vec=q_img, kw_text=text, flt=flt,
                             limit=lc["per_list_limit"], lists=tuple(run), hnsw_ef=lc["hnsw_ef"],
                             rescore=lc["rescore"], oversampling=lc["oversampling"])
        t0 = clock.add("search", t0)
        fused = fuse(lists, w, k=cfg["fusion"]["rrf_k"])
        clock.add("fuse", t0)
        relax_step, p_used = step, p
        if msg:
            message = msg
        if len(fused) >= cfg["relaxation"]["min_results"]:
            break

    # fetch and rank
    known = None
    if st["rank"]:
        top = [pid for pid, _, _ in fused[:lc["fused_limit"]]]
        if st["known_item"] and text and plan.anchor is None and lists.get("kw"):
            known = known_item(lists["kw"], text, cfg)
            if known is not None and known not in top:
                top.append(known)
        t0 = time.perf_counter()
        cands = _fetch(client, collection, profile, cfg, top, st["variety"], fused)
        t0 = clock.add("fetch", t0)
        ranked = rank(cands, p_used, cfg, prefs)
        known_asin = None
        if known is not None:
            known_asin = next((c["asin"] for c in cands if c["id"] == known), None)
            if known_asin:
                i = next(i for i, r in enumerate(ranked) if r["asin"] == known_asin)
                ranked.insert(0, ranked.pop(i))
        if st["variety"]:
            ranked = diversify(ranked, cfg, plan.profile, img_vecs={c["asin"]: c["img_vec"] for c in cands},
                               shown=shown)
        clock.add("rank", t0)
    else:
        # fused order; payloads only for the page asked for
        start = (plan.page - 1) * shown
        page_ids = [pid for pid, _, _ in fused[start:start + shown]]
        t0 = time.perf_counter()
        cands = _fetch(client, collection, profile, cfg, page_ids, st["variety"], fused)
        t0 = clock.add("fetch", t0)
        ranked = [_as_ranked(c) for c in cands]
        if st["variety"]:
            ranked = diversify(ranked, cfg, plan.profile, img_vecs={c["asin"]: c["img_vec"] for c in cands},
                               shown=shown)
        clock.add("rank", t0)
        known_asin = None

    if st["rank"]:
        start = (plan.page - 1) * shown
        items = ranked[start:start + shown]
    else:
        items = ranked[:shown]

    timings = {k: round(v, 2) for k, v in clock.t.items()}
    for k in ("encode_txt", "encode_img", "search", "fuse", "fetch", "rank"):
        timings.setdefault(k, 0.0)
    total = (time.perf_counter() - t_start) * 1000
    timings["total"] = round(total, 2)
    timings["search_total"] = round(total - timings["encode_txt"] - timings["encode_img"], 2)
    return {
        "items": items,
        "relax_step": relax_step,
        "message": message,
        "known_item": known_asin,
        "timings_ms": timings,
        "attempts": attempts,
        "weights": w,
        "lists_run": sorted(run),
        "order": [r["asin"] for r in ranked] if st["rank"] else None,   # full final order (ranked candidates)
        "lists": {**{n: [pid for pid, _ in lists.get(n) or []] for n in LISTS},
                  "fused": [pid for pid, _, _ in fused]},
        "plan_used": p_used,
    }
