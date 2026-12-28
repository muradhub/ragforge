"""End-to-end tests using the dependency-free hashing embedder (no model downloads)."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ragforge.api import create_app
from ragforge.generation import ExtractiveGenerator, build_context
from ragforge.loaders import load_path
from ragforge.pipeline import RAGConfig, RAGPipeline

DEMO = Path(__file__).resolve().parents[1] / "data" / "demo"


def test_weighted_hybrid_retains_evidence_and_respects_depth(pipe, monkeypatch):
    retriever = pipe.retriever
    retriever.weighted_fusion = True
    monkeypatch.setattr(retriever.bm25, "search", lambda q, depth: [(0, 3), (1, 2), (2, 1)])
    monkeypatch.setattr(retriever, "_dense", lambda q, depth: [(0, 1), (1, .9), (2, .8)])

    class ReverseScores:
        def score(self, query, passages):
            assert len(passages) == 2
            return np.array([0., 1.])

    retriever.reranker = ReverseScores()
    hits = retriever.retrieve("query", rerank=True, rerank_depth=2)
    assert [h.chunk for h in hits] == pipe.chunks[:2]
    dense = retriever.retrieve("query", mode="dense", rerank=True, rerank_depth=2)
    assert [h.chunk for h in dense] == pipe.chunks[:2][::-1]


@pytest.fixture(scope="module")
def pipe():
    cfg = RAGConfig(embedder="hashing-512", reranker=None, rerank=False, generator="extractive")
    p = RAGPipeline(cfg)
    p.add_documents(load_path(DEMO))
    return p


def test_demo_corpus_loads():
    docs = load_path(DEMO)
    assert len(docs) >= 5 and all(d.text and d.title for d in docs)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_retrieval_modes_find_relevant_doc(pipe, mode):
    hits = pipe.retriever.retrieve("What is reciprocal rank fusion?", k=3, mode=mode)
    assert hits and hits[0].source == mode
    assert any(h.chunk.doc_id == "hybrid-search" for h in hits)


def test_query_returns_grounded_answer(pipe):
    ans = pipe.query("How does BM25 normalise document length?")
    assert ans.answer and "[" in ans.answer
    assert ans.citations and ans.generator == "extractive"
    assert {"retrieval", "generation", "total"} <= ans.timings_ms.keys()


def test_save_load_roundtrip(pipe, tmp_path):
    pipe.save(tmp_path / "idx")
    loaded = RAGPipeline.load(tmp_path / "idx")
    q = "cross-encoder reranking"
    a = [h.chunk.chunk_id for h in pipe.retriever.retrieve(q, k=5)]
    b = [h.chunk.chunk_id for h in loaded.retriever.retrieve(q, k=5)]
    assert a == b


def test_extractive_handles_no_context():
    assert "don't know" in ExtractiveGenerator().generate("anything?", [])


def test_context_numbering(pipe):
    hits = pipe.retriever.retrieve("embeddings", k=2)
    ctx = build_context(hits)
    assert ctx.startswith("[1]") and "\n\n[2]" in ctx


def test_api(pipe):
    client = TestClient(create_app(pipeline=pipe))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/stats").json()["chunks"] == len(pipe.chunks)
    r = client.post("/query", json={"question": "What does a cross-encoder do?", "rerank": False})
    assert r.status_code == 200 and r.json()["citations"]
    assert client.post("/query", json={"question": ""}).status_code == 422
    r = client.post("/documents", json={"doc_id": "new", "text": "Zebras have stripes."})
    assert r.json()["added_chunks"] == 1
    r = client.post("/query", json={"question": "Which animal has stripes?", "mode": "bm25",
                                    "rerank": False, "generate": False})
    assert r.json()["citations"][0]["doc_id"] == "new"
    assert "RAGForge" in client.get("/").text
