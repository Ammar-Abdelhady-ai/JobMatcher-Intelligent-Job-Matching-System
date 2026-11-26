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


def semantic_text(df: pd.DataFrame) -> pd.Series:
    """"title\nrequirements description" per job, for Embedder.encode_jobs.

    Requirements come first because they carry the skills; the title is repeated on every chunk.
    """
    col = lambda c: df[c].fillna("").astype(str).str.split().str.join(" ")
    return col("job_title") + "\n" + (col("job_requirements") + " " + col("job_description")).str.strip()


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
        norm = lambda col: self.jobs[col].fillna("").astype(str).str.lower().str.split().str.join(" ")
        # jobs without a company are never merged (we can't tell two "Data Analyst" posts apart)
        company = norm("company_name")
        self._dedupe_keys = [(t, c) if c else (t, i) for i, (t, c) in enumerate(zip(norm("job_title"), company))]
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=1)
        self.tfidf_vectors = self.vectorizer.fit_transform(texts)

        self.embedder = embedder
        self.semantic_weight = semantic_weight if embedder is not None else 0.0
        self.job_embeddings = None
        if embedder is not None:
            from jobmatcher.api.embeddings import cached_job_vectors

            self.job_embeddings = cached_job_vectors(embedder, semantic_text(self.jobs).tolist(), cache_dir)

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
        """The top_n jobs most similar to text, best first, each with a 'score' in [0, 1].

        The same posting often appears on several sites (or twice on one); only the best-scoring
        copy of each (title, company) pair is returned, so the user sees top_n different jobs.
        """
        if top_n < 1:
            raise ValueError("top_n must be >= 1")
        scores = self.scores(text)
        order = np.argsort(-scores, kind="stable")  # stable: ties keep dataset order
        picked, seen = [], set()
        for idx in order:
            key = self._dedupe_keys[idx]
            if key in seen:
                continue
            seen.add(key)
            picked.append(idx)
            if len(picked) == top_n:
                break
        out = self.jobs.iloc[picked][JOB_COLUMNS].fillna("").astype(str)
        records = out.to_dict(orient="records")
        for rec, idx in zip(records, picked):
            rec["score"] = round(float(scores[idx]), 4)
        return records
