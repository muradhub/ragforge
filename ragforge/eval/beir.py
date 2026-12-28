"""Benchmark retrieval configurations on a BEIR dataset (default: SciFact).

SciFact: 5,183 scientific abstracts, 300 test claims with expert relevance labels.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from ..pipeline import RAGConfig, RAGPipeline
from ..types import Document
from .metrics import evaluate_run


def load_beir(name: str = "scifact", split: str = "test"):
    """Fetch a BEIR dataset from the Hugging Face Hub (cached after the first call)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def parquet(repo: str, path: str) -> list[dict]:
        return pq.read_table(hf_hub_download(repo, path, repo_type="dataset")).to_pylist()

    corpus = [Document(doc_id=str(d["_id"]), text=d["text"], title=d.get("title") or "")
              for d in parquet(f"BeIR/{name}", "corpus/corpus-00000-of-00001.parquet")]
    queries = {str(q["_id"]): q["text"]
               for q in parquet(f"BeIR/{name}", "queries/queries-00000-of-00001.parquet")}

    qrels: dict[str, dict[str, int]] = {}
    qrels_path = hf_hub_download(f"BeIR/{name}-qrels", f"{split}.tsv", repo_type="dataset")
    with open(qrels_path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            qrels.setdefault(qid, {})[did] = int(score)
    queries = {q: t for q, t in queries.items() if q in qrels}
    return corpus, queries, qrels


def _dedupe_doc_ids(hits) -> list[str]:
    seen, out = set(), []
    for h in hits:
        if h.chunk.doc_id not in seen:
            seen.add(h.chunk.doc_id)
            out.append(h.chunk.doc_id)
    return out


def run_benchmark(dataset: str = "scifact", config: RAGConfig | None = None,
                  limit: int | None = None,
                  out_dir: str | Path = "results") -> dict[str, dict[str, float]]:
    corpus, queries, qrels = load_beir(dataset)
    if limit:
        queries = dict(list(queries.items())[:limit])

    config = config or RAGConfig(chunk_size=1500, chunk_overlap=150)
    pipe = RAGPipeline(config)
    # BEIR documents carry their title separately; prepend it as the original papers do.
    docs = [Document(d.doc_id, f"{d.title}\n{d.text}".strip(), d.title) for d in corpus]

    t0 = time.perf_counter()
    n_chunks = pipe.add_documents(docs, show_progress=True)
    index_s = time.perf_counter() - t0
    print(f"indexed {len(docs)} docs -> {n_chunks} chunks in {index_s:.1f}s")

    dense_label = "MiniLM" if config.embedder == RAGConfig.embedder else config.embedder
    variants = [("BM25", "bm25", False), (f"Dense ({dense_label})", "dense", False),
                ("Hybrid (RRF)", "hybrid", False)]
    if config.reranker:
        variants.append(("Hybrid + Cross-Encoder", "hybrid", True))

    retriever = pipe.retriever
    results: dict[str, dict[str, float]] = {}
    for label, mode, rerank in variants:
        run: dict[str, list[str]] = {}
        t1 = time.perf_counter()
        for qid, text in queries.items():
            hits = retriever.retrieve(text, k=30, mode=mode, rerank=rerank, rerank_depth=30)
            run[qid] = _dedupe_doc_ids(hits)
        elapsed = time.perf_counter() - t1
        metrics = evaluate_run(run, qrels)
        metrics["ms/query"] = 1000 * elapsed / max(len(queries), 1)
        results[label] = metrics
        print(f"{label:<24} " + "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"dataset": dataset, "n_docs": len(docs), "n_chunks": n_chunks, "n_queries": len(queries),
            "index_seconds": round(index_s, 1), "embedder": config.embedder, "reranker": config.reranker}
    (out / f"{dataset}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    (out / f"{dataset}.md").write_text(to_markdown(results, meta))
    return results


def to_markdown(results: dict[str, dict[str, float]], meta: dict) -> str:
    cols = ["nDCG@10", "Recall@10", "MRR@10", "Recall@1", "ms/query"]
    lines = [f"BEIR/{meta['dataset']} - {meta['n_queries']} queries, {meta['n_docs']} docs", "",
             "| Retriever | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    best = {c: max(r.get(c, 0) for r in results.values()) for c in cols if c != "ms/query"}
    for label, m in results.items():
        cells = []
        for c in cols:
            v = m.get(c, 0.0)
            s = f"{v:.0f}" if c == "ms/query" else f"{v:.3f}"
            cells.append(f"**{s}**" if c in best and abs(v - best[c]) < 1e-12 else s)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
