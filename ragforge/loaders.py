"""Load documents from disk (.md, .txt, .pdf)."""

from __future__ import annotations

from pathlib import Path

from .types import Document

SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}


def _title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line.lstrip("#").strip()[:120]
    return fallback


def load_file(path: Path) -> Document:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        text = "\n\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    return Document(doc_id=path.stem, text=text, title=_title_from_text(text, path.stem),
                    metadata={"source": str(path)})


def load_path(path: str | Path) -> list[Document]:
    p = Path(path)
    if p.is_file():
        return [load_file(p)]
    files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED)
    return [load_file(f) for f in files]
