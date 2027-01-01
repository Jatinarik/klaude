"""Baseline lexical retriever (Okapi BM25), pure Python and fully deterministic.

It is a reference point, not a strong retriever: later runs compare dense or hybrid
retrieval of the system-under-test against it.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from klaude.schemas import Chunk, RetrievedChunk

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be been but by can do does for from has have how if in into is it "
    "its of on or that the their them they this to was were what when which who why will "
    "with would".split()
)


def _stem(tok: str) -> str:
    # Light plural folding only: "carriers" -> "carrier", keeps "cystic", "ss" endings.
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Retriever:
    name = "bm25"

    def __init__(
        self,
        chunks: list[Chunk],
        titles: dict[str, str] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """`titles` maps source_id -> title; title and section are indexed with each chunk
        so that a chunk about "Inheritance" still matches the condition's name."""
        self.k1, self.b = k1, b
        self.chunks = chunks
        titles = titles or {}
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        df: Counter[str] = Counter()
        for c in chunks:
            toks = tokenize(f"{titles.get(c.source_id, '')} {c.section or ''} {c.text}")
            tf = Counter(toks)
            self._tf.append(tf)
            self._len.append(len(toks))
            df.update(tf.keys())
        n = len(chunks)
        self._avg = (sum(self._len) / n) if n else 0.0
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        q = tokenize(query)
        scored: list[tuple[float, str]] = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / self._avg) if self._avg else 0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scored.append((s, self.chunks[i].chunk_id))
        scored.sort(key=lambda x: (-x[0], x[1]))  # ties broken by id: deterministic
        return [
            RetrievedChunk(chunk_id=cid, rank=r, score=round(s, 6))
            for r, (s, cid) in enumerate(scored[:k], start=1)
        ]
