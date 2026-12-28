"""Hybrid retriever: BM25 + dense vectors, fused with RRF, optionally reranked."""

from __future__ import annotations

from typing import Literal

from .bm25 import BM25Index
from .embeddings import Embedder
from .fusion import reciprocal_rank_fusion
from .reranker import CrossEncoderReranker
from .types import Chunk, ScoredChunk
from .vector_index import VectorIndex

Mode = Literal["bm25", "dense", "hybrid"]


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], bm25: BM25Index, vectors: VectorIndex | None,
                 embedder: Embedder | None, reranker: CrossEncoderReranker | None = None,
                 candidate_depth: int = 50, rrf_k: int = 60, weighted_fusion: bool = False):
        self.weighted_fusion = weighted_fusion
        self.chunks = chunks
        self.bm25 = bm25
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker
        self.candidate_depth = candidate_depth
        self.rrf_k = rrf_k

    def _dense(self, query: str, depth: int) -> list[tuple[int, float]]:
        if self.vectors is None or self.embedder is None:
            raise RuntimeError("dense retrieval requires an embedder and vector index")
        qv = self.embedder.encode([query], is_query=True)[0]
        return self.vectors.search(qv, depth)

    def retrieve(self, query: str, k: int = 5, mode: Mode = "hybrid", rerank: bool = False,
                 rerank_depth: int = 30) -> list[ScoredChunk]:
        depth = max(self.candidate_depth, k, rerank_depth if rerank else 0)

        if mode == "bm25":
            hits, source = self.bm25.search(query, depth), "bm25"
        elif mode == "dense":
            hits, source = self._dense(query, depth), "dense"
        elif mode == "hybrid":
            sparse = [i for i, _ in self.bm25.search(query, depth)]
            dense = [i for i, _ in self._dense(query, depth)]
            if self.weighted_fusion:
                hits = reciprocal_rank_fusion([sparse, dense], k=10, weights=[1, 2])[:depth]
            else:
                hits = reciprocal_rank_fusion([sparse, dense], k=self.rrf_k)[:depth]
            source = "hybrid"
        else:
            raise ValueError(f"unknown mode {mode!r}")

        if rerank and self.reranker is not None and hits:
            cand = hits[:rerank_depth]
            scores = self.reranker.score(query, [self.chunks[i].text for i, _ in cand])
            if self.weighted_fusion and mode == "hybrid":
                # Keep the retrieval evidence, but only return scored candidates.
                ranked = [cand[j][0] for j in (-scores).argsort(kind="stable")]
                allowed = set(ranked)
                fused = reciprocal_rank_fusion([sparse, dense, ranked], k=10, weights=[1, 2, 2])
                hits = [(i, s) for i, s in fused if i in allowed]
            else:
                hits = [(cand[j][0], float(scores[j])) for j in scores.argsort()[::-1]]
            source = "rerank"

        return [ScoredChunk(self.chunks[i], s, source) for i, s in hits[:k]]
