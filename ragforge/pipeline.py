"""End-to-end RAG pipeline: ingest -> index -> retrieve -> (rerank) -> generate."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .bm25 import BM25Index
from .chunking import chunk_documents
from .embeddings import Embedder, load_embedder
from .generation import Generator, load_generator
from .reranker import CrossEncoderReranker
from .retriever import HybridRetriever, Mode
from .types import Answer, Chunk, Document
from .vector_index import VectorIndex


@dataclass
class RAGConfig:
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    generator: str = "extractive"
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    mode: str = "hybrid"
    rerank: bool = True


class RAGPipeline:
    def __init__(self, config: RAGConfig | None = None, embedder: Embedder | None = None,
                 generator: Generator | None = None):
        self.config = config or RAGConfig()
        self.embedder = embedder or load_embedder(self.config.embedder)
        self.generator = generator
        self._reranker: CrossEncoderReranker | None = None
        self.chunks: list[Chunk] = []
        self.bm25 = BM25Index()
        self.vectors = VectorIndex(self.embedder.dim)

    # --- lazy heavy components ---------------------------------------------
    @property
    def reranker(self) -> CrossEncoderReranker | None:
        if self._reranker is None and self.config.reranker and self.config.rerank:
            self._reranker = CrossEncoderReranker(
                self.config.reranker, fp16=self.config.embedder == "bge-base"
            )
        return self._reranker

    def _get_generator(self) -> Generator:
        if self.generator is None:
            self.generator = load_generator(self.config.generator)
        return self.generator

    @property
    def retriever(self) -> HybridRetriever:
        return HybridRetriever(self.chunks, self.bm25, self.vectors, self.embedder,
                               self.reranker if self.config.rerank else None,
                               weighted_fusion=self.config.embedder == "bge-base")

    # --- indexing ------------------------------------------------------------
    def add_documents(self, docs: list[Document], show_progress: bool = False) -> int:
        new_chunks = chunk_documents(docs, self.config.chunk_size, self.config.chunk_overlap)
        if not new_chunks:
            return 0
        vecs = self.embedder.encode([c.text for c in new_chunks], show_progress=show_progress)
        self.chunks.extend(new_chunks)
        self.vectors.add(vecs)
        self.bm25.fit([c.text for c in self.chunks])  # BM25 stats are corpus-global
        return len(new_chunks)

    # --- querying ------------------------------------------------------------
    def query(self, question: str, k: int | None = None, mode: Mode | None = None,
              rerank: bool | None = None, generate: bool = True) -> Answer:
        k = k or self.config.top_k
        mode = mode or self.config.mode  # type: ignore[assignment]
        rerank = self.config.rerank if rerank is None else rerank
        timings: dict[str, float] = {}
        if generate:
            self._get_generator()  # load models before timing starts
        _ = self.reranker if rerank else None

        t0 = time.perf_counter()
        hits = self.retriever.retrieve(question, k=k, mode=mode, rerank=rerank)
        timings["retrieval"] = (time.perf_counter() - t0) * 1000

        answer, gen_name = "", ""
        if generate:
            gen = self._get_generator()
            t1 = time.perf_counter()
            answer = gen.generate(question, hits)
            timings["generation"] = (time.perf_counter() - t1) * 1000
            gen_name = gen.name
        timings["total"] = (time.perf_counter() - t0) * 1000
        return Answer(question, answer, hits, timings, gen_name)

    # --- persistence ---------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(asdict(self.config), indent=2))
        with (d / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        (d / "bm25.json").write_text(json.dumps(self.bm25.state_dict()))
        self.vectors.save(d / "vectors.npy")

    @classmethod
    def load(cls, directory: str | Path, **overrides) -> RAGPipeline:
        d = Path(directory)
        cfg = RAGConfig(**json.loads((d / "config.json").read_text()))
        for key, val in overrides.items():
            if val is not None:
                setattr(cfg, key, val)
        pipe = cls(cfg)
        with (d / "chunks.jsonl").open(encoding="utf-8") as f:
            pipe.chunks = [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
        pipe.bm25 = BM25Index.from_state_dict(json.loads((d / "bm25.json").read_text()))
        pipe.vectors = VectorIndex.load(d / "vectors.npy")
        return pipe
