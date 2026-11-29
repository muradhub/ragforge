"""Answer generation backends.

* ``extractive`` - no model: picks the evidence sentences most similar to the
  question. Always available, instant, never hallucinates.
* ``local``      - a small instruction-tuned LLM (default Qwen2.5-0.5B-Instruct)
  running on this machine through Hugging Face transformers.
* ``claude``     - Claude via the official Anthropic SDK (needs ANTHROPIC_API_KEY).

All generative backends receive the same grounded prompt that numbers each
passage, so answers can cite sources as [1], [2], ...
"""

from __future__ import annotations

import re
from typing import Protocol

from .bm25 import tokenize
from .types import ScoredChunk

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. Answer ONLY from the numbered "
    "context passages. Cite the passages you use inline like [1] or [2][3]. If the "
    "context does not contain the answer, say you don't know. Be concise."
)


def build_context(passages: list[ScoredChunk], max_chars: int = 6000) -> str:
    parts, used = [], 0
    for i, p in enumerate(passages, start=1):
        header = f"[{i}] {p.chunk.title or p.chunk.doc_id}"
        block = f"{header}\n{p.chunk.text}"
        if used + len(block) > max_chars and parts:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def build_user_prompt(question: str, passages: list[ScoredChunk]) -> str:
    return f"Context:\n{build_context(passages)}\n\nQuestion: {question}\nAnswer:"


class Generator(Protocol):
    name: str

    def generate(self, question: str, passages: list[ScoredChunk]) -> str: ...


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def generate(self, question: str, passages: list[ScoredChunk]) -> str:
        q = set(tokenize(question))
        if not q or not passages:
            return "I don't know - no relevant context was found."
        candidates = []
        for rank, p in enumerate(passages, start=1):
            for sent in re.split(r"(?<=[.!?])\s+", p.chunk.text):
                toks = set(tokenize(sent))
                if not toks:
                    continue
                overlap = len(q & toks) / len(q)
                # prefer higher-ranked passages slightly
                candidates.append((overlap + 0.05 / rank, rank, sent.strip()))
        candidates.sort(key=lambda c: -c[0])
        best = [c for c in candidates[: self.max_sentences] if c[0] > 0.1]
        if not best:
            return "I don't know - the retrieved context does not answer this."
        return " ".join(f"{s} [{r}]" for _, r, s in best)


class LocalLLMGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens: int = 256):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = f"local:{model_name}"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, passages: list[ScoredChunk]) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, passages)},
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class ClaudeGenerator:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low"):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()  # resolves ANTHROPIC_API_KEY / ant auth profile
        self.model = model
        self.effort = effort
        self.name = f"claude:{model}"

    def generate(self, question: str, passages: list[ScoredChunk]) -> str:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            output_config={"effort": self.effort},
            # On a safety decline, the API transparently retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": build_user_prompt(question, passages)}],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "".join(b.text for b in response.content if b.type == "text").strip()


def load_generator(name: str) -> Generator:
    if name == "extractive":
        return ExtractiveGenerator()
    if name == "local" or name.startswith("local:"):
        return LocalLLMGenerator(*([name.split(":", 1)[1]] if ":" in name else []))
    if name == "claude" or name.startswith("claude:"):
        return ClaudeGenerator(*([name.split(":", 1)[1]] if ":" in name else []))
    raise ValueError(f"unknown generator {name!r} (use extractive | local[:model] | claude[:model])")
