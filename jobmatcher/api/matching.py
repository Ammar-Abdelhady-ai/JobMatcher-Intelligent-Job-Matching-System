"""Job ranking: TF-IDF keyword similarity, optionally blended with semantic embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from jobmatcher import JOB_COLUMNS

TEXT_COLUMNS = ["job_title", "job_description", "job_requirements", "city_name"]


def job_text(df: pd.DataFrame) -> pd.Series:
    """One searchable string per job. Fields are space-separated; missing values are empty.

    (The original glued fields with no separator, so 'Scientist' + 'Job' became 'ScientistJob',
    and a single missing field turned the whole row into the string 'nan'.)
    """
    parts = [df[c].fillna("").astype(str) for c in TEXT_COLUMNS]
    return pd.concat(parts, axis=1).agg(" ".join, axis=1).str.split().str.join(" ")


class JobMatcher:
    def __init__(self, jobs: pd.DataFrame, embedder=None, semantic_weight: float = 0.6,
                 cache_dir: Path | None = None):
        if jobs.empty:
            raise ValueError("Job dataset is empty")
        if not 0.0 <= semantic_weight <= 1.0:
            raise ValueError("semantic_weight must be in [0, 1]")
        jobs = jobs.copy()
        for col in JOB_COLUMNS:
            if col not in jobs:
                jobs[col] = ""
        self.jobs = jobs.reset_index(drop=True)
        texts = job_text(self.jobs)
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=1)
        self.tfidf_vectors = self.vectorizer.fit_transform(texts)

        self.embedder = embedder
        self.semantic_weight = semantic_weight if embedder is not None else 0.0
        self.job_embeddings = None
        if embedder is not None:
            from jobmatcher.api.embeddings import cached_job_vectors

            self.job_embeddings = cached_job_vectors(embedder, texts.tolist(), cache_dir)

    @classmethod
    def from_csv(cls, path: str | Path, **kwargs) -> "JobMatcher":
        return cls(pd.read_csv(path), **kwargs)

    def __len__(self) -> int:
        return len(self.jobs)

    def scores(self, text: str) -> np.ndarray:
        kw = cosine_similarity(self.vectorizer.transform([text]), self.tfidf_vectors).ravel()
        if self.job_embeddings is None:
            return kw
        sem = self.job_embeddings @ self.embedder.encode_document(text)
        sem = np.clip(sem, 0.0, 1.0)
        w = self.semantic_weight
        return w * sem + (1 - w) * kw

    def rank(self, text: str, top_n: int) -> list[dict]:
        """The top_n jobs most similar to text, best first, each with a 'score' in [0, 1]."""
        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        scores = self.scores(text)
        top_n = min(top_n, len(scores))
        order = np.argsort(-scores, kind="stable")[:top_n]  # stable: ties keep dataset order
        out = self.jobs.iloc[order][JOB_COLUMNS].fillna("").astype(str)
        records = out.to_dict(orient="records")
        for rec, idx in zip(records, order):
            rec["score"] = round(float(scores[idx]), 4)
        return records
