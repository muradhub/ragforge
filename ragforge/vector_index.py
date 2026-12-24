"""Exact (brute-force) cosine-similarity vector index backed by NumPy.

For corpora up to a few hundred thousand chunks a single matrix-vector product is
faster than an approximate index once you count build time, and it gives exact
results, which keeps evaluation numbers honest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .bm25 import top_k


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self.vectors = np.zeros((0, dim), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected (n, {self.dim}) array, got {vectors.shape}")
        self.vectors = np.vstack([self.vectors, vectors])

    def __len__(self) -> int:
        return self.vectors.shape[0]

    def scores(self, query_vec: np.ndarray) -> np.ndarray:
        return self.vectors @ np.asarray(query_vec, dtype=np.float32).reshape(-1)

    def search(self, query_vec: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        return top_k(self.scores(query_vec), k)

    def save(self, path: str | Path) -> None:
        np.save(Path(path), self.vectors)

    @classmethod
    def load(cls, path: str | Path) -> VectorIndex:
        vecs = np.load(Path(path))
        idx = cls(vecs.shape[1])
        idx.vectors = vecs.astype(np.float32, copy=False)
        return idx
