"""CV summarisation.

The original app split the CV into 3 character chunks and summarised them in 3 threads that
appended to a shared global list (race between requests, random order, no truncation).
Here the CV is split into chunks that fit the model, summarised in one ordered batch, and
nothing is shared between requests except the read-only model.
"""

from __future__ import annotations

import threading
from typing import Protocol


class Summarizer(Protocol):
    def __call__(self, text: str) -> str: ...


class PassthroughSummarizer:
    """No model: the matcher sees the raw CV text."""

    def __call__(self, text: str) -> str:
        return text


class BartSummarizer:
    """facebook/bart-large-cnn via transformers, loaded lazily and thread-safely."""

    def __init__(self, model_name: str = "facebook/bart-large-cnn", chunk_tokens: int = 900):
        self.model_name = model_name
        self.chunk_tokens = chunk_tokens  # BART's limit is 1024; leave room for special tokens
        self._pipe = None
        self._lock = threading.Lock()  # one inference at a time; the model is not cheap to share

    def load(self):
        if self._pipe is None:
            from transformers import pipeline  # heavy import, keep it lazy

            import torch

            device = 0 if torch.cuda.is_available() else -1
            self._pipe = pipeline("summarization", model=self.model_name, device=device)
        return self._pipe

    def chunks(self, text: str) -> list[str]:
        tok = self.load().tokenizer
        ids = tok(text, add_special_tokens=False)["input_ids"]
        step = self.chunk_tokens
        return [tok.decode(ids[i : i + step]) for i in range(0, len(ids), step)]

    def __call__(self, text: str) -> str:
        text = " ".join(text.split())
        if not text:
            return ""
        with self._lock:
            pipe = self.load()
            parts = self.chunks(text)
            results = pipe(parts, max_length=150, min_length=30, do_sample=False, truncation=True)
        return " ".join(r["summary_text"].replace("\xa0", " ").strip() for r in results)


def make_summarizer(kind: str, model_name: str) -> Summarizer:
    if kind == "none":
        return PassthroughSummarizer()
    if kind == "bart":
        return BartSummarizer(model_name)
    raise ValueError(f"Unknown summarizer {kind!r} (use 'bart' or 'none')")
