"""Command-line interface: ``ragforge ingest | ask | serve | benchmark``."""

from __future__ import annotations

import argparse
import json
import sys

DEFAULT_INDEX = ".ragforge/index"
EMBEDDER_HELP = "Hugging Face model ID, hashing-N, or bge-base for BGE with weighted hybrid retrieval"


def cmd_ingest(args: argparse.Namespace) -> None:
    from .loaders import load_path
    from .pipeline import RAGConfig, RAGPipeline

    cfg = RAGConfig(embedder=args.embedder, chunk_size=args.chunk_size, chunk_overlap=args.overlap)
    pipe = RAGPipeline(cfg)
    docs = [d for p in args.paths for d in load_path(p)]
    if not docs:
        sys.exit("no supported documents found (.md, .txt, .pdf)")
    n = pipe.add_documents(docs, show_progress=True)
    pipe.save(args.index)
    print(f"indexed {len(docs)} documents -> {n} chunks -> {args.index}")


def cmd_ask(args: argparse.Namespace) -> None:
    from .pipeline import RAGPipeline

    pipe = RAGPipeline.load(args.index, generator=args.generator)
    ans = pipe.query(args.question, k=args.k, mode=args.mode, rerank=not args.no_rerank)
    if args.json:
        print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False))
        return
    print(f"\n{ans.answer}\n")
    for i, c in enumerate(ans.citations, 1):
        print(f"  [{i}] {c.chunk.title or c.chunk.doc_id}  ({c.source} {c.score:.3f})")
    print(f"\n  {ans.generator} | " + " | ".join(f"{k} {v:.0f}ms" for k, v in ans.timings_ms.items()))


def cmd_serve(args: argparse.Namespace) -> None:
    import os

    import uvicorn

    os.environ["RAGFORGE_INDEX"] = args.index
    if args.generator:
        os.environ["RAGFORGE_GENERATOR"] = args.generator
    uvicorn.run("ragforge.api:app", host=args.host, port=args.port)


def cmd_benchmark(args: argparse.Namespace) -> None:
    from .eval.beir import run_benchmark
    from .pipeline import RAGConfig

    cfg = RAGConfig(embedder=args.embedder, chunk_size=1500, chunk_overlap=150,
                    reranker=None if args.no_rerank else "cross-encoder/ms-marco-MiniLM-L-6-v2")
    run_benchmark(args.dataset, config=cfg, limit=args.limit, out_dir=args.out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ragforge", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("ingest", help="index files or folders")
    s.add_argument("paths", nargs="+")
    s.add_argument("--index", default=DEFAULT_INDEX)
    s.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2", help=EMBEDDER_HELP)
    s.add_argument("--chunk-size", type=int, default=800)
    s.add_argument("--overlap", type=int, default=120)
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("ask", help="ask a question against an index")
    s.add_argument("question")
    s.add_argument("--index", default=DEFAULT_INDEX)
    s.add_argument("--generator", default=None, help="extractive | local[:model] | claude[:model]")
    s.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--no-rerank", action="store_true")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("serve", help="run the HTTP API + web UI")
    s.add_argument("--index", default=DEFAULT_INDEX)
    s.add_argument("--generator", default=None)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("benchmark", help="evaluate retrievers on a BEIR dataset")
    s.add_argument("--dataset", default="scifact")
    s.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2", help=EMBEDDER_HELP)
    s.add_argument("--limit", type=int, default=None, help="only the first N queries")
    s.add_argument("--no-rerank", action="store_true")
    s.add_argument("--out", default="results")
    s.set_defaults(func=cmd_benchmark)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
