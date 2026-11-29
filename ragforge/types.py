"""Core data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    """A source document before chunking."""

    doc_id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A retrievable unit of text, linked back to its source document."""

    chunk_id: str
    doc_id: str
    text: str
    title: str = ""
    position: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Chunk:
        return cls(**d)


@dataclass
class ScoredChunk:
    """A chunk together with its retrieval score and provenance."""

    chunk: Chunk
    score: float
    source: str = ""  # which retriever produced the score: bm25 | dense | hybrid | rerank

    def to_dict(self) -> dict[str, Any]:
        return {"score": round(float(self.score), 5), "source": self.source, **self.chunk.to_dict()}


@dataclass
class Answer:
    """Final pipeline output: generated answer, cited evidence and timings."""

    question: str
    answer: str
    citations: list[ScoredChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)
    generator: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "generator": self.generator,
            "citations": [c.to_dict() for c in self.citations],
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
        }
