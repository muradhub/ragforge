"""Dense text encoders.

``TransformerEmbedder`` runs a sentence-transformers checkpoint directly through
Hugging Face ``transformers`` (mean pooling + L2 normalisation), so there is no
dependency on the sentence-transformers package. ``HashingEmbedder`` is a
dependency-free fallback used for tests and offline smoke runs.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from .bm25 import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], batch_size: int = 32, is_query: bool = False) -> np.ndarray: ...


class TransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str | None = None, max_length: int = 256, *, bge: bool = False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.bge = bge
        if bge and torch.device(self.device).type == "cuda":
            self.model.half()
        self.max_length = max_length
        self.dim = int(self.model.config.hidden_size)

    def encode(self, texts: list[str], batch_size: int = 32, is_query: bool = False,
               show_progress: bool = False) -> np.ndarray:
        torch = self.torch
        if self.bge and is_query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        out = []
        # sort by length to minimise padding, then restore order
        order = np.argsort([-len(t) for t in texts])
        batches = range(0, len(texts), batch_size)
        if show_progress:
            from tqdm import tqdm
            batches = tqdm(batches, desc="embedding", unit="batch")
        with torch.inference_mode():
            for start in batches:
                batch = [texts[i] for i in order[start : start + batch_size]]
                enc = self.tokenizer(batch, padding=True, truncation=True,
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state
                if self.bge:
                    pooled = hidden[:, 0].float()
                else:
                    mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                out.append(pooled.cpu().numpy())
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = np.concatenate(out).astype(np.float32)
        restored = np.empty_like(emb)
        restored[order] = emb
        return restored


class HashingEmbedder:
    """Feature-hashed bag of words + bigrams. Fast, deterministic, no downloads."""

    def __init__(self, dim: int = 512):
        self.name = f"hashing-{dim}"
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def encode(self, texts: list[str], batch_size: int = 32, is_query: bool = False,
               show_progress: bool = False) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text)
            for tok in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]:
                col, sign = self._bucket(tok)
                mat[row, col] += sign
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-9)


def load_embedder(name: str) -> Embedder:
    if name == "bge-base":
        return TransformerEmbedder("BAAI/bge-base-en-v1.5", max_length=512, bge=True)
    if name.startswith("hashing"):
        dim = int(name.split("-")[1]) if "-" in name else 512
        return HashingEmbedder(dim)
    return TransformerEmbedder(name)
