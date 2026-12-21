"""Qdrant point ids. Derived from the ASIN so no mapping file is needed and ids are stable across rebuilds."""

import hashlib


def point_id(asin: str) -> int:
    # 63-bit unsigned integer; Qdrant accepts any uint64
    return int.from_bytes(hashlib.blake2b(asin.encode(), digest_size=8).digest(), "big") >> 1
