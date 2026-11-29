"""FastAPI service exposing the RAG pipeline plus a minimal web UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .pipeline import RAGPipeline
from .types import Document

STATIC = Path(__file__).parent / "static"


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=20)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    rerank: bool = True
    generate: bool = True


class IngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=1)
    title: str = ""


def create_app(pipeline: RAGPipeline | None = None, index_dir: str | None = None) -> FastAPI:
    app = FastAPI(title="RAGForge", version="0.1.0",
                  description="Hybrid retrieval-augmented generation API")
    state: dict[str, RAGPipeline] = {}

    def get_pipeline() -> RAGPipeline:
        if "pipe" not in state:
            if pipeline is not None:
                state["pipe"] = pipeline
            else:
                path = index_dir or os.environ.get("RAGFORGE_INDEX", ".ragforge/index")
                if not Path(path, "config.json").exists():
                    raise HTTPException(503, f"no index at {path}; run `ragforge ingest` first")
                state["pipe"] = RAGPipeline.load(path, generator=os.environ.get("RAGFORGE_GENERATOR"))
        return state["pipe"]

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/stats")
    def stats() -> dict:
        p = get_pipeline()
        return {"chunks": len(p.chunks), "documents": len({c.doc_id for c in p.chunks}),
                "embedder": p.embedder.name, "config": p.config.__dict__}

    @app.post("/query")
    def query(req: QueryRequest) -> dict:
        p = get_pipeline()
        if not p.chunks:
            raise HTTPException(400, "index is empty")
        return p.query(req.question, k=req.k, mode=req.mode, rerank=req.rerank,
                       generate=req.generate).to_dict()

    @app.post("/documents")
    def ingest(req: IngestRequest) -> dict:
        p = get_pipeline()
        n = p.add_documents([Document(req.doc_id, req.text, req.title or req.doc_id)])
        return {"added_chunks": n, "total_chunks": len(p.chunks)}

    return app


app = create_app()
