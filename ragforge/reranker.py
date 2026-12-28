"""Cross-encoder reranking: jointly encodes (query, passage) pairs for precise scoring."""

from __future__ import annotations

import numpy as np


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
                 device: str | None = None, max_length: int = 384, *, fp16: bool = False):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        if fp16 and torch.device(self.device).type == "cuda":
            self.model.half()
        self.max_length = max_length

    def score(self, query: str, passages: list[str], batch_size: int = 32) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for start in range(0, len(passages), batch_size):
                batch = passages[start : start + batch_size]
                enc = self.tokenizer([query] * len(batch), batch, padding=True, truncation="only_second",
                                     max_length=self.max_length, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits
                out.append(logits[:, 0].float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
