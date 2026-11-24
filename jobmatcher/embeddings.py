"""Sentence embeddings (semantic similarity) with a small model.

Default: sentence-transformers/all-MiniLM-L6-v2 (~90 MB, fast on CPU). It understands that
"ML engineer" and "machine learning developer" are related, which TF-IDF alone cannot.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("jobmatcher.embeddings")


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", chunk_words: int = 180):
        self.model_name = model_name
        self.chunk_words = chunk_words  # the model reads ~256 tokens; ~180 words fits
        self._model = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode_jobs(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """One L2-normalised vector per job (long postings are truncated by the model)."""
        return self.load().encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

    def encode_document(self, text: str) -> np.ndarray:
        """A long document (a CV): embed ~180-word chunks and average them, so nothing is cut off."""
        words = text.split()
        if not words:
            return np.zeros(self.load().get_sentence_embedding_dimension(), dtype=np.float32)
        chunks = [" ".join(words[i : i + self.chunk_words]) for i in range(0, len(words), self.chunk_words)]
        vecs = self.load().encode(chunks, normalize_embeddings=True, show_progress_bar=False)
        v = vecs.mean(axis=0)
        return (v / (np.linalg.norm(v) or 1.0)).astype(np.float32)


def cached_job_vectors(embedder: Embedder, texts: list[str], cache_dir: Path | None) -> np.ndarray:
    """Encoding ~4k jobs takes a minute on CPU, so cache by (model, dataset content)."""
    if cache_dir is None:
        return embedder.encode_jobs(texts)
    h = hashlib.sha256(embedder.model_name.encode())
    for t in texts:
        h.update(t.encode())
        h.update(b"\0")
    path = Path(cache_dir) / f"job_vectors_{h.hexdigest()[:16]}.npy"
    if path.exists():
        vecs = np.load(path)
        if vecs.shape[0] == len(texts):
            return vecs
    log.info("Encoding %d jobs with %s (cached afterwards)...", len(texts), embedder.model_name)
    vecs = embedder.encode_jobs(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs
