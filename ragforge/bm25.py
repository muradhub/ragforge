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
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = np.zeros(0, dtype=np.float32)
        self.avgdl = 0.0
        self.n_docs = 0
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> BM25Index:
        self.postings = defaultdict(list)
        lengths = []
        for doc_idx, text in enumerate(texts):
            tf = Counter(tokenize(text))
            lengths.append(sum(tf.values()))
            for term, freq in tf.items():
                self.postings[term].append((doc_idx, freq))
        self.n_docs = len(texts)
        self.doc_len = np.asarray(lengths, dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.idf = {
            term: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for term, p in self.postings.items()
        }
        return self

    def scores(self, query: str) -> np.ndarray:
        """Return a dense score vector over all indexed documents."""
        out = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avgdl, 1e-9))
        for term in set(tokenize(query)):
            plist = self.postings.get(term)
            if not plist:
                continue
            idx = np.fromiter((p[0] for p in plist), dtype=np.int64, count=len(plist))
            tf = np.fromiter((p[1] for p in plist), dtype=np.float32, count=len(plist))
            out[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[idx])
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        return top_k(s, k)

    # --- persistence -------------------------------------------------------
    def state_dict(self) -> dict:
        return {"k1": self.k1, "b": self.b, "postings": dict(self.postings),
                "doc_len": self.doc_len.tolist()}

    @classmethod
    def from_state_dict(cls, state: dict) -> BM25Index:
        idx = cls(state["k1"], state["b"])
        idx.postings = defaultdict(list, {t: [tuple(p) for p in ps] for t, ps in state["postings"].items()})
        idx.doc_len = np.asarray(state["doc_len"], dtype=np.float32)
        idx.n_docs = len(idx.doc_len)
        idx.avgdl = float(idx.doc_len.mean()) if idx.n_docs else 0.0
        idx.idf = {t: math.log(1 + (idx.n_docs - len(p) + 0.5) / (len(p) + 0.5))
                   for t, p in idx.postings.items()}
        return idx


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Indices and values of the k largest *positive* scores, sorted descending."""
    if scores.size == 0 or k <= 0:
        return []
    k = min(k, scores.size)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]
