# RAGForge

**A from-scratch hybrid retrieval-augmented generation (RAG) engine**: BM25 + dense vector search, Reciprocal Rank Fusion, cross-encoder reranking, grounded answer generation with citations, a REST API and web UI, and a reproducible evaluation harness on the BEIR benchmark.

The core retrieval stack (BM25, vector index, fusion, chunking, IR metrics) is implemented directly in NumPy rather than wrapped from a framework, so every stage is inspectable, tested and measurable. It runs fully on a laptop CPU.

![CI](https://github.com/muradhub/ragforge/actions/workflows/ci.yml/badge.svg)

---

## Architecture

```
                 ┌────────────── ingest ──────────────┐
  .md/.txt/.pdf ─► loader ─► recursive chunker ─┬─► BM25 inverted index   (sparse)
                                                └─► MiniLM encoder ─► vector matrix (dense)

                 ┌────────────── query ───────────────┐
  question ─┬─► BM25 top-50 ──┐
            └─► dense top-50 ─┴─► Reciprocal Rank Fusion ─► cross-encoder rerank top-30
                                                               │
                                     top-k passages ◄──────────┘
                                          │
                       generator: extractive | local LLM (Qwen2.5) | Claude
                                          │
                              answer with [1][2] citations + latency breakdown
```

| Component | Implementation |
|---|---|
| Chunking | Recursive splitter (paragraph → line → sentence → word) with overlap windows |
| Sparse retrieval | Okapi BM25 over an inverted index, vectorised scoring in NumPy |
| Dense retrieval | `all-MiniLM-L6-v2` via raw `transformers` (mean pooling + L2 norm), exact cosine search |
| Fusion | Reciprocal Rank Fusion (Cormack et al., 2009): score-scale-free merging |
| Reranking | `ms-marco-MiniLM-L-6-v2` cross-encoder over the fused candidates |
| Generation | Pluggable: extractive (no model), local `Qwen2.5-0.5B-Instruct`, or Claude via the Anthropic SDK |
| Evaluation | nDCG@k, Recall@k, MRR implemented from scratch; BEIR SciFact benchmark runner |
| Serving | FastAPI (`/query`, `/documents`, `/stats`, `/health`) + single-file web UI |
| Engineering | pytest suite (no model downloads needed), ruff, GitHub Actions matrix CI, Dockerfile |

## Optional BGE retrieval

Use `--embedder bge-base` to build a new index. Existing MiniLM indexes keep their original behavior.
For interactive search, add `--no-rerank` to skip the cross-encoder.

```bash
ragforge ingest data/demo --index .ragforge/bge --embedder bge-base
ragforge ask "What is reciprocal rank fusion?" --index .ragforge/bge --no-rerank
ragforge benchmark --dataset scifact --out results/baseline
ragforge benchmark --dataset scifact --embedder bge-base --out results/optimized
```

The preset uses BAAI/bge-base-en-v1.5 with a query instruction, CLS pooling and a 512-token limit.
Both models use FP16 on CUDA. Hybrid search uses reciprocal rank fusion with k=10 and weights
of 1 for BM25 and 2 for BGE. Reranking adds the cross-encoder ranking with weight 2 over 30
benchmark candidates. Hybrid reranked scores represent fused ranks.

One run per configuration on the same Colab Tesla T4, with 300 SciFact queries and 7,660 chunks.
Times include retrieval and optional reranking, excluding model loading and generation.
[Full results](results/scifact_bge_comparison.json)

| Hybrid search | nDCG@10 | Recall@10 | MRR@10 | Recall@1 | Mean ms/query |
|---|---:|---:|---:|---:|---:|
| MiniLM | 0.6950 | 0.8379 | 0.6568 | 0.5355 | 7.42 |
| MiniLM + reranking | 0.7099 | 0.8281 | 0.6809 | 0.5748 | 161.04 |
| BGE | 0.7474 | 0.8809 | 0.7118 | 0.5883 | 12.46 |
| BGE + reranking | 0.7567 | 0.8929 | 0.7205 | 0.6043 | 110.48 |

BGE indexing took 37.9 seconds versus 20.7 for MiniLM. Vector storage doubles from 384 to
768 float32 values per chunk. CPU performance of the BGE preset is unmeasured.

## Benchmark: BEIR SciFact

[SciFact](https://github.com/beir-cellar/beir): 5,183 scientific abstracts, 300 expert-written claims with relevance labels. Zero-shot: no component was trained or tuned on this data.

| Retriever | nDCG@10 | Recall@10 | MRR@10 | Recall@1 | ms/query (CPU) | ms/query (T4 GPU) |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (from scratch) | 0.667 | 0.784 | 0.637 | 0.535 | 1 | 2 |
| Dense (MiniLM-L6) | 0.654 | 0.804 | 0.611 | 0.485 | 13 | 12 |
| Hybrid (RRF) | 0.695 | **0.838** | 0.657 | 0.535 | 14 | 9 |
| Hybrid + Cross-Encoder | **0.710** | 0.828 | **0.681** | **0.575** | 2623 | **169** |

**Takeaways**

- The from-scratch BM25 reproduces the published BEIR BM25 baseline (0.665 nDCG@10), which validates the implementation.
- Neither retriever dominates: BM25 is better at the top of the ranking, dense recall is higher. **RRF fusion beats both** (+4.2% nDCG@10, +6.9% Recall@10 over BM25) for ~1 ms of extra cost.
- **Cross-encoder reranking** adds a further +7.5% Recall@1 (0.535 → 0.575). This matters most for RAG, where only the top few passages reach the LLM. On a laptop CPU it costs ~2.6 s/query (30 candidates); **on a T4 GPU it drops to 169 ms/query (15.5× faster)**, which makes reranking practical for interactive use.
- **Indexing** (encoding 7,660 chunks with MiniLM) takes 7.6 min on the CPU and **20 s on the T4 (23× faster)**.
- The GPU gives **identical retrieval metrics** to the CPU, so the speed-ups come with no loss in quality. BM25 and exact vector search run in NumPy on the host CPU either way. The small BM25 and dense differences come from Colab's 2-core Xeon vs the laptop i7, not from the GPU.

CPU: Intel Core i7-1065G7 laptop, no GPU ([`results/scifact.json`](results/scifact.json)). GPU: NVIDIA Tesla T4 on Google Colab, torch 2.14 / CUDA 13.0 ([`results/scifact_gpu_t4.json`](results/scifact_gpu_t4.json)). Both were run with `ragforge benchmark`. To reproduce the GPU numbers, open [`notebooks/colab_gpu_benchmark.ipynb`](notebooks/colab_gpu_benchmark.ipynb) in Colab [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/muradhub/ragforge/blob/main/notebooks/colab_gpu_benchmark.ipynb).

## BM25 query latency

RAGForge converts posting lists to contiguous NumPy arrays when an index is built or loaded.
During a query, it computes document-length normalization only for chunks that contain a
query term. Existing saved indexes use the same format.

The local CPU benchmark used 50,000 deterministic synthetic chunks. Each value is the median
per-query time across five runs of 80 repetitions of that query. Timings include BM25 scoring
and top-k selection. Scores and ranked hits matched the previous implementation.

| Query | Before | After | Speedup |
|---|---:|---:|---:|
| Three infrequent terms | 0.579 ms | 0.173 ms | 3.35× |
| One common and one infrequent term | 12.581 ms | 0.487 ms | 25.81× |
| Two common terms | 24.295 ms | 1.022 ms | 23.76× |
| Missing term | 0.131 ms | 0.110 ms | 1.20× |

## Quickstart

```bash
git clone https://github.com/muradhub/ragforge.git
cd ragforge
pip install -e ".[all]"

# 1. Index documents (any folder of .md / .txt / .pdf)
ragforge ingest data/demo

# 2. Ask questions from the terminal
ragforge ask "Why does reciprocal rank fusion not need score normalisation?"
ragforge ask "How does a cross-encoder differ from a bi-encoder?" --generator local
ragforge ask "What is nDCG?" --generator claude          # needs ANTHROPIC_API_KEY

# 3. Serve the API + web UI at http://127.0.0.1:8000  (docs at /docs)
ragforge serve

# 4. Reproduce the benchmark
ragforge benchmark --dataset scifact
```

### API

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "What does BM25 parameter b control?", "k": 3, "mode": "hybrid", "rerank": true}'
```

```json
{
  "question": "What does BM25 parameter b control?",
  "answer": "BM25 normalises document length with the parameter b, usually 0.75. [1] ...",
  "generator": "extractive",
  "citations": [{"doc_id": "bm25", "score": 5.507, "source": "rerank", "text": "..."}, "..."],
  "timings_ms": {"retrieval": 418.0, "generation": 0.4, "total": 418.4}
}
```

Latency on the demo corpus (median per query, models already loaded):

| Stage | Laptop CPU | T4 GPU |
|---|---:|---:|
| Hybrid retrieval | ~10 ms | 5 ms |
| Hybrid + rerank | ~420 ms | 32 ms |
| Local Qwen2.5-0.5B generation | ~15 s | 1.2 s |

GPU numbers are from [`results/demo_latency_gpu_t4.json`](results/demo_latency_gpu_t4.json).

Example answer from the local LLM backend (`--generator local`):

> **Q:** How does a cross-encoder differ from a bi-encoder?
> **A:** A cross-encoder differs from a bi-encoder by feeding the query and a candidate passage into a transformer together as one sequence, allowing every layer to attend across both texts, thus checking whether the passage actually answers the question rather than just sharing a topic.

### Docker

```bash
docker build -t ragforge .
docker run -p 8000:8000 ragforge
```

### Python

```python
from ragforge import RAGPipeline, RAGConfig
from ragforge.loaders import load_path

pipe = RAGPipeline(RAGConfig(generator="extractive"))
pipe.add_documents(load_path("data/demo"))
answer = pipe.query("What is hybrid search?", mode="hybrid", rerank=True)
print(answer.answer)
for c in answer.citations:
    print(c.chunk.doc_id, round(c.score, 3))
pipe.save(".ragforge/index")
```

## Design decisions

- **Why hybrid?** BM25 wins on exact identifiers and rare terms, dense models win on paraphrase. They fail on different queries, so fusing them is more robust than tuning either alone.
- **Why RRF over score interpolation?** BM25 scores are unbounded and query-dependent while cosine is in [-1, 1]. RRF uses only ranks, so it needs no per-dataset calibration.
- **Why exact search instead of an ANN library?** Below ~10⁶ vectors a single matrix-vector product takes milliseconds and gives exact results, which keeps evaluation honest and removes a dependency. The `VectorIndex` interface is small enough to swap for FAISS/HNSW at scale.
- **Why two-stage reranking?** The cross-encoder is the most accurate component but O(candidates) transformer passes per query, so it only sees the fused top-30.
- **Why an extractive generator?** It makes the whole system usable with zero model downloads or API keys, gives a hallucination-free baseline, and lets CI test the full pipeline end-to-end.

### Vector index startup

RAGForge reuses the array loaded from `vectors.npy` when it is already stored as `float32`.
Arrays stored with another dtype are still converted to `float32`.

In a local benchmark loading a saved index of 100,000 vectors with 384 dimensions, median load
time over seven runs dropped from 184 ms to 106 ms. Peak traced allocation dropped from 293 MiB
to 147 MiB, and the top-k results matched the previous loader. These timings cover the vector
file alone.

## Project layout

```
ragforge/
  chunking.py      recursive overlap-aware splitter
  bm25.py          Okapi BM25 + inverted index
  embeddings.py    transformer encoder (mean pooling) + hashing fallback
  vector_index.py  exact cosine-similarity index
  fusion.py        reciprocal rank fusion
  reranker.py      cross-encoder reranker
  retriever.py     hybrid retriever orchestration
  generation.py    extractive / local LLM / Claude generators, grounded prompt
  pipeline.py      end-to-end pipeline with save/load
  api.py           FastAPI service      static/index.html  web UI
  cli.py           ingest | ask | serve | benchmark
  eval/            IR metrics + BEIR benchmark runner
tests/             unit + end-to-end tests (run offline)
data/demo/         sample corpus on retrieval topics
notebooks/         Colab GPU benchmark notebook
results/           benchmark outputs (CPU + T4 GPU)
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
```

## License

MIT
