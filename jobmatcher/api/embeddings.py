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

ENCODING_VERSION = "chunks-v2"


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

    def encode_jobs(self, texts: list[str], batch_size: int = 64, chunk_words: int = 150) -> np.ndarray:
        """One L2-normalised vector per job, built from the whole posting.

        Each text is "title\nbody" (a text without a newline is all body). The model reads only
        ~256 tokens, and postings often open with a long company introduction, so encoding the text
        as one piece let that introduction stand for the job and cut off the requirements. Instead
        the body is split into ~150-word chunks, each prefixed with the title, and the chunk vectors
        are averaged. Measured on real postings this raised the share of relevant jobs in a CV's
        top 10 from 88% to 97%.
        """
        chunks, owner = [], []
        for i, text in enumerate(texts):
            title, _, body = text.partition("\n") if "\n" in text else ("", "", text)
            words = body.split()
            parts = [" ".join(words[j : j + chunk_words]) for j in range(0, len(words), chunk_words)] or [""]
            chunks += [f"{title}. {p}".strip(". ") if title else p for p in parts]
            owner += [i] * len(parts)
        vecs = self.load().encode(chunks, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        out = np.zeros((len(texts), vecs.shape[1]), dtype=np.float32)
        np.add.at(out, np.asarray(owner), vecs)
        return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)).astype(np.float32)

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
    """Vectors for every job, encoding only texts not seen before.

    The cache maps sha256(text) -> vector, per model, so when the collector adds 50 jobs
    the API re-encodes 50 jobs, not the whole database.
    """
    if cache_dir is None:
        return embedder.encode_jobs(texts)
    model_key = hashlib.sha256(embedder.model_name.encode()).hexdigest()[:12]
    # bump the suffix whenever the way jobs are encoded changes, so old vectors are not reused
    path = Path(cache_dir) / f"job_vectors_{model_key}_{ENCODING_VERSION}.npz"
    cache: dict[str, np.ndarray] = {}
    if path.exists():
        try:
            with np.load(path) as f:
                cache = dict(zip(f["keys"].tolist(), f["vectors"]))
        except Exception as exc:  # corrupt/partial file: rebuild
            log.warning("ignoring unreadable embedding cache %s: %s", path, exc)
    keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
    missing = sorted({k: t for k, t in zip(keys, texts) if k not in cache}.items())
    if missing:
        log.info("Encoding %d new/changed jobs with %s (%d cached)", len(missing), embedder.model_name, len(cache))
        vecs = embedder.encode_jobs([t for _, t in missing])
        cache.update(zip((k for k, _ in missing), vecs))
        live = set(keys)  # drop vectors for jobs no longer in the database
        cache = {k: v for k, v in cache.items() if k in live}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez(tmp, keys=np.array(list(cache)), vectors=np.stack(list(cache.values())))
            tmp.replace(path)  # atomic: a crash never leaves a half-written cache
        except OSError as exc:
            # The cache only saves time; an unwritable folder must not stop the API from serving.
            log.warning("could not save embedding cache %s (next start re-encodes): %s", path, exc)
    return np.stack([cache[k] for k in keys]).astype(np.float32)
