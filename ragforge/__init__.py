"""RAGForge - a from-scratch hybrid retrieval-augmented generation engine."""

from .pipeline import RAGConfig, RAGPipeline
from .types import Answer, Chunk, Document, ScoredChunk

__version__ = "0.1.0"
__all__ = ["RAGConfig", "RAGPipeline", "Answer", "Chunk", "Document", "ScoredChunk"]
