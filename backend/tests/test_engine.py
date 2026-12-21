"""Engine integration tests against products_lite. Skipped when Qdrant is unreachable.

Query vectors are stored product vectors from data/catalog/lite/vec_txt.npy, so no model is loaded.
"""

import json

import numpy as np
import pytest

from backend.app import config
from backend.app.retrieve.plan import Anchor, Price, QueryPlan, Weights

PROFILE = "lite"


def _qdrant_ok() -> bool:
    try:
        from backend.app.retrieve.search import get_client
        get_client().get_collection(config.collection(PROFILE))
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _qdrant_ok(), reason="Qdrant or products_lite not reachable")

TXT_ONLY = Weights(img=0.0, txt=1.0, sparse=0.0)


@pytest.fixture(scope="module")
def vecs():
    d = config.data_dir(PROFILE)
    v = np.load(d / "vec_txt.npy").astype(np.float32)
    asins = json.load(open(d / "vec_txt_asins.json", encoding="utf-8"))
    return {a: v[i] for i, a in enumerate(asins)}


@pytest.fixture(scope="module")
def catalog():
    import pandas as pd
    return pd.read_parquet(config.data_dir(PROFILE) / "catalog.parquet",
                           columns=["asin", "title", "category_l1", "has_vec_img"]).set_index("asin")


def _search(plan, **kw):
    from backend.app.retrieve.engine import search
    return search(plan, profile=PROFILE, **kw)


def _shoe(catalog):
    return catalog.index[catalog.category_l1 == "footwear"][0]


def test_stage_timings_present(vecs, catalog):
    asin = _shoe(catalog)
    res = _search(QueryPlan(search_text="", weights=TXT_ONLY), txt_vec=vecs[asin])
    for k in ("encode_txt", "encode_img", "search", "fuse", "fetch", "rank", "total", "search_total"):
        assert k in res["timings_ms"], k
        assert res["timings_ms"][k] >= 0
    assert res["timings_ms"]["encode_txt"] == 0.0           # vector was passed in
    assert len(res["items"]) == 12
    assert res["relax_step"] == 0 and res["message"] is None
    assert all(isinstance(r["reasons"], list) for r in res["items"])


def test_relaxation_fires_when_filters_match_nothing(vecs, catalog):
    asin = _shoe(catalog)
    plan = QueryPlan(search_text="", weights=TXT_ONLY, profile="footwear",
                     hard_filters={"category_l1": ["footwear"]}, soft_filters={"color_family": ["no-such-colour"]})
    res = _search(plan, txt_vec=vecs[asin])
    assert res["relax_step"] >= 2
    assert res["message"] == "Showing close matches"
    assert len(res["items"]) >= config.retrieval()["relaxation"]["min_results"]
    assert all(r["payload"]["category_l1"] == "footwear" for r in res["items"])

    off = _search(plan, txt_vec=vecs[asin], stages={"relax": False})
    assert off["relax_step"] == 0 and off["items"] == []


def test_known_item_goes_first(vecs, catalog):
    asin, title = "1984827618", "Where the Crawdads Sing"
    assert catalog.loc[asin, "title"] == title
    plan = QueryPlan(search_text=title.lower(), weights=Weights(img=0.0, txt=0.3, sparse=0.7))
    res = _search(plan, txt_vec=vecs[_shoe(catalog)])        # a wrong text vector: the keyword list must carry it
    assert res["known_item"] == asin
    assert res["items"][0]["asin"] == asin


def test_anchor_excluded_from_its_own_results(catalog):
    anchor = catalog.index[(catalog.category_l1 == "womens_clothing") & catalog.has_vec_img.astype(bool)]
    anchor = anchor[0] if len(anchor) else catalog.index[catalog.category_l1 == "womens_clothing"][0]
    res = _search(QueryPlan(anchor=Anchor(asin=anchor)))
    assert res["items"], "more like this returned nothing"
    assert anchor not in res["order"]
    assert res["timings_ms"]["encode_txt"] == 0.0 and res["timings_ms"]["encode_img"] == 0.0


def test_books_returned_without_img_vectors(vecs, catalog):
    book = catalog.index[catalog.category_l1 == "books"][0]
    plan = QueryPlan(search_text="", profile="books", hard_filters={"category_l1": ["books"]})
    res = _search(plan, txt_vec=vecs[book])
    assert "img" not in res["lists_run"] and res["weights"]["img"] == 0.0
    assert len(res["items"]) == 12
    assert all(r["payload"]["category_l1"] == "books" for r in res["items"])


def test_rank_off_orders_by_fused_score(vecs, catalog):
    res = _search(QueryPlan(search_text="", weights=TXT_ONLY), txt_vec=vecs[_shoe(catalog)],
                  stages={"rank": False, "variety": False})
    scores = [r["score"] for r in res["items"]]
    assert scores == sorted(scores, reverse=True)
    assert res["order"] is None and len(res["lists"]["fused"]) >= 12


def test_budget_respected(vecs, catalog):
    plan = QueryPlan(search_text="", weights=TXT_ONLY, price=Price(max_inr=2000))
    res = _search(plan, txt_vec=vecs[_shoe(catalog)])
    assert res["items"]
    assert all(r["payload"]["price_inr"] is not None and r["payload"]["price_inr"] <= 2000 for r in res["items"])
