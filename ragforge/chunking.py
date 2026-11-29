"""Recursive, overlap-aware text chunking.

The splitter tries the most semantically meaningful separator first (paragraphs),
falling back to lines, sentences and finally words, so chunks respect natural
boundaries whenever possible. Neighbouring chunks share an overlap window so that
facts spanning a boundary remain retrievable.
"""

from __future__ import annotations

from .types import Chunk, Document

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ")


def _split_recursive(text: str, chunk_size: int, separators: tuple[str, ...]) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    if not separators:
        # hard split as last resort
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, chunk_size, rest)

    pieces: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if len(piece) > chunk_size:
            pieces.extend(_split_recursive(piece, chunk_size, rest))
        elif piece:
            pieces.append(piece)
    return pieces


def split_text(text: str, chunk_size: int = 800, overlap: int = 120,
               separators: tuple[str, ...] = DEFAULT_SEPARATORS) -> list[str]:
    """Split ``text`` into chunks of at most ~``chunk_size`` chars with ``overlap``."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    text = text.strip()
    if not text:
        return []

    pieces = _split_recursive(text, chunk_size, separators)

    # Greedily merge small pieces up to chunk_size, carrying an overlap tail forward.
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) > chunk_size:
            chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # start the overlap on a word boundary
            if tail and " " in tail:
                tail = tail[tail.index(" ") + 1 :]
            current = tail
        current += piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


def chunk_documents(docs: list[Document], chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for i, text in enumerate(split_text(doc.text, chunk_size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::{i}",
                    doc_id=doc.doc_id,
                    text=text,
                    title=doc.title,
                    position=i,
                    metadata=dict(doc.metadata),
                )
            )
    return chunks
