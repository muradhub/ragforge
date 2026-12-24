"""Okapi BM25 sparse retrieval, implemented from scratch with an inverted index."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be been but by for from has have he her his i if in into is it its
    of on or our she so than that the their them then there these they this to was we were
    what when where which who why will with you your do does did not no can could should would
    about over under also such may might""".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    """Okapi BM25 (Robertson & Zaragoza) with the Lucene-style non-negative IDF."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.doc_len = np.zeros(0, dtype=np.float32)
        self.avgdl = 0.0
        self.n_docs = 0
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> BM25Index:
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for doc_idx, text in enumerate(texts):
            tf = Counter(tokenize(text))
            lengths.append(sum(tf.values()))
            for term, freq in tf.items():
                postings[term].append((doc_idx, freq))
        self._load_postings(postings, lengths)
        return self

    def _load_postings(
        self, postings: dict[str, list[tuple[int, int]]], lengths: list[float]
    ) -> None:
        self.doc_len = np.asarray(lengths, dtype=np.float32)
        self.n_docs = len(self.doc_len)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self._postings = {}
        self.idf = {}
        for term, pairs in postings.items():
            if pairs:
                # Keep indices and frequencies contiguous for repeated queries.
                indices, frequencies = np.asarray(pairs, dtype=np.int64).T.copy()
                self._postings[term] = indices, frequencies
                self.idf[term] = math.log(1 + (self.n_docs - len(pairs) + 0.5) / (len(pairs) + 0.5))

    def scores(self, query: str) -> np.ndarray:
        """Return a dense score vector over all indexed documents."""
        out = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs:
            return out
        avgdl = max(self.avgdl, 1e-9)
        for term in set(tokenize(query)):
            posting = self._postings.get(term)
            if posting is None:
                continue
            indices, frequencies = posting
            tf = frequencies.astype(np.float32)
            # Only compute length normalization for documents containing the term.
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[indices] / avgdl)
            out[indices] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        return top_k(s, k)

    # --- persistence -------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "k1": self.k1,
            "b": self.b,
            "postings": {
                term: list(zip(indices.tolist(), frequencies.tolist(), strict=True))
                for term, (indices, frequencies) in self._postings.items()
            },
            "doc_len": self.doc_len.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> BM25Index:
        idx = cls(state["k1"], state["b"])
        idx._load_postings(state["postings"], state["doc_len"])
        return idx


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Indices and values of the k largest *positive* scores, sorted descending."""
    if scores.size == 0 or k <= 0:
        return []
    k = min(k, scores.size)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]
