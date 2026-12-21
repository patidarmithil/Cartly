"""Keyword (BM25) sparse vectors for the `kw` list.

Documents carry BM25 term-frequency weights; Qdrant applies inverse document frequency itself
(sparse vector modifier IDF). Queries carry weight 1.0 per distinct term. Index build and search
both import this module, so the two sides always tokenise the same way.
"""

import re
import zlib

K1 = 1.2
B = 0.75

_TOKEN = re.compile(r"[a-z0-9]+(?:[.+\-/][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens. A joined token such as "i5-12500h" or "5g/128gb" also yields its parts."""
    out = []
    for tok in _TOKEN.findall((text or "").lower()):
        out.append(tok)
        if any(c in tok for c in ".+-/"):
            out.extend(p for p in re.split(r"[.+\-/]", tok) if p)
    return out


def term_id(term: str) -> int:
    return zlib.crc32(term.encode())  # uint32; collisions at 100k docs are rare and harmless


def doc_vector(tokens: list[str], avg_len: float) -> tuple[list[int], list[float]]:
    tf: dict[int, int] = {}
    for t in tokens:
        tid = term_id(t)
        tf[tid] = tf.get(tid, 0) + 1
    norm = K1 * (1 - B + B * len(tokens) / avg_len)
    ids = sorted(tf)
    return ids, [tf[i] * (K1 + 1) / (tf[i] + norm) for i in ids]


def query_vector(text: str) -> tuple[list[int], list[float]]:
    ids = sorted({term_id(t) for t in tokenize(text)})
    return ids, [1.0] * len(ids)
