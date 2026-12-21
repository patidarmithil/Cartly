"""Shapes passed between search, ranking and the engine."""

from typing import TypedDict

import numpy as np


class Candidate(TypedDict):
    id: int                      # Qdrant point id (ids.point_id(asin))
    asin: str
    payload: dict                # build_payload() fields
    fused: float                 # weighted RRF score
    ranks: dict                  # {"txt": int | None, "img": int | None, "kw": int | None}, 1-based
    img_vec: np.ndarray | None   # stored image vector, for near-duplicate checks; None when absent


class Ranked(TypedDict):
    asin: str
    score: float
    features: dict               # relevance, attribute_match, quality, popularity, price_fit, preference, penalty
    reasons: list[str]           # up to three, built by code from fired features, always true
    payload: dict
