import numpy as np
import pytest

from ragforge.bm25 import BM25Index, tokenize, top_k
from ragforge.chunking import chunk_documents, split_text
from ragforge.embeddings import HashingEmbedder
from ragforge.eval.metrics import evaluate_run, mrr_at_k, ndcg_at_k, recall_at_k
from ragforge.fusion import reciprocal_rank_fusion
from ragforge.types import Document
from ragforge.vector_index import VectorIndex

# ---------------------------------------------------------------- chunking


def test_split_respects_size_and_covers_text():
    text = " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(200))
    chunks = split_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 + 50 for c in chunks)
    # every sentence survives chunking
    for i in (0, 57, 199):
        assert any(f"Sentence number {i} " in c for c in chunks)


def test_split_overlap_shares_content():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(6))
    chunks = split_text(text, chunk_size=250, overlap=60)
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert set(a.split()[-5:]) & set(b.split()[:15])


def test_split_short_and_empty():
    assert split_text("hello world") == ["hello world"]
    assert split_text("   ") == []
    with pytest.raises(ValueError):
        split_text("x", chunk_size=10, overlap=10)


def test_chunk_documents_ids():
    docs = [Document("a", "alpha " * 300, "A"), Document("b", "beta", "B")]
    chunks = chunk_documents(docs, chunk_size=200, overlap=20)
    assert chunks[0].chunk_id == "a::0" and chunks[-1].chunk_id == "b::0"
    assert {c.doc_id for c in chunks} == {"a", "b"}


# ---------------------------------------------------------------- bm25

CORPUS = [
    "The cat sat on the mat.",
    "Dogs are loyal animals and love walks.",
    "Transformers use self-attention to model sequences.",
    "BM25 is a ranking function used by search engines.",
]


def test_tokenize_drops_stopwords():
    assert tokenize("The Cat and the HAT!") == ["cat", "hat"]


def test_bm25_ranks_relevant_first():
    idx = BM25Index().fit(CORPUS)
    assert idx.search("self-attention transformers", k=2)[0][0] == 2
    assert idx.search("search engine ranking bm25", k=2)[0][0] == 3
    assert idx.search("quantum chromodynamics") == []


def test_bm25_roundtrip():
    idx = BM25Index().fit(CORPUS)
    clone = BM25Index.from_state_dict(idx.state_dict())
    np.testing.assert_allclose(idx.scores("cat mat"), clone.scores("cat mat"))


def test_bm25_loads_legacy_postings_and_replaces_them_on_refit():
    state = {
        "k1": 1.5,
        "b": 0.75,
        "postings": {"alpha": [[0, 2], [2, 1]], "beta": [[1, 1]]},
        "doc_len": [2.0, 1.0, 1.0],
    }
    idx = BM25Index.from_state_dict(state)
    fresh = BM25Index().fit(["alpha alpha", "beta", "alpha"])
    np.testing.assert_array_equal(idx.scores("alpha alpha beta"), fresh.scores("alpha alpha beta"))
    assert idx.state_dict() == fresh.state_dict()
    idx.fit(["beta"])
    assert idx.search("alpha") == []
    assert idx.search("beta")[0][0] == 0


def test_top_k_sorted():
    assert top_k(np.array([0.1, 0.9, 0.0, 0.5]), 3) == [(1, 0.9), (3, 0.5), (0, pytest.approx(0.1))]


# ---------------------------------------------------------------- fusion / vectors


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 2, 9]], k=60)
    assert fused[0][0] in (2, 3)
    assert {i for i, _ in fused} == {1, 2, 3, 9}
    # item 2 is ranked 2nd by both -> beats item 1 ranked 1st by only one
    scores = dict(fused)
    assert scores[2] > scores[1]


def test_vector_index_search_and_io(tmp_path):
    emb = HashingEmbedder(256)
    vecs = emb.encode(CORPUS)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-5)
    idx = VectorIndex(256)
    idx.add(vecs)
    q = emb.encode(["dogs love walks"])[0]
    assert idx.search(q, 1)[0][0] == 1
    idx.save(tmp_path / "v.npy")
    assert len(VectorIndex.load(tmp_path / "v.npy")) == 4
    with pytest.raises(ValueError):
        idx.add(np.zeros((1, 3)))


def test_vector_index_load_converts_legacy_dtype(tmp_path):
    path = tmp_path / "v.npy"
    np.save(path, np.array([[0.0, 1.0]], dtype=np.float64))
    idx = VectorIndex.load(path)
    assert idx.vectors.dtype == np.float32
    idx.add(np.array([[1.0, 0.0]], dtype=np.float32))
    assert idx.search(np.array([1.0, 0.0], dtype=np.float32)) == [(1, 1.0)]


# ---------------------------------------------------------------- metrics


def test_metrics_known_values():
    ranked = ["d3", "d1", "d7"]
    rel = {"d1": 1, "d2": 1}
    assert recall_at_k(ranked, rel, 3) == 0.5
    assert mrr_at_k(ranked, rel, 10) == 0.5
    # DCG = 1/log2(3); IDCG = 1 + 1/log2(3)
    expected = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
    assert ndcg_at_k(ranked, rel, 3) == pytest.approx(expected)
    assert ndcg_at_k(["d1", "d2"], rel, 2) == pytest.approx(1.0)


def test_evaluate_run_averages():
    out = evaluate_run({"q1": ["a"], "q2": ["x"]}, {"q1": {"a": 1}, "q2": {"b": 1}}, ks=(1,))
    assert out["Recall@1"] == 0.5 and out["MRR@10"] == 0.5
