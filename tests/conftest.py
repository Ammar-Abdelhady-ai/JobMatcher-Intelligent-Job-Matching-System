import os
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
ROOT = Path(__file__).resolve().parent.parent


def pytest_configure(config):
    config.addinivalue_line("markers", "live: hits real job websites (run with -m live)")
    config.addinivalue_line("markers", "model: downloads/runs a real ML model (run with -m model)")


def fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def make_pdf(*pages: str) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(40, 40, 560, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def jobs_df():
    return pd.DataFrame(
        [
            {"label": "data science", "job_title": "Machine Learning Engineer", "company_name": "A",
             "job_description": "Build machine learning models in Python with PyTorch and scikit-learn.",
             "job_requirements": "Python; deep learning; NLP; transformers", "city_name": "Cairo",
             "job_type": "Full-time", "job_link": "https://x/1", "source": "linkedin"},
            {"label": "web development", "job_title": "Frontend Developer", "company_name": "B",
             "job_description": "Develop responsive web apps using React and TypeScript.",
             "job_requirements": "React; CSS; HTML; JavaScript", "city_name": "Giza",
             "job_type": "Full-time", "job_link": "https://x/2", "source": "wuzzuf"},
            {"label": "mobile app", "job_title": "Flutter Developer", "company_name": "C",
             "job_description": "Ship cross-platform mobile apps with Flutter and Dart.",
             "job_requirements": "Flutter; Dart; Firebase", "city_name": "Alexandria",
             "job_type": "Full-time", "job_link": "https://x/3", "source": "bayt"},
            {"label": "data science", "job_title": "Data Analyst", "company_name": "D",
             "job_description": None,  # missing fields must not break matching
             "job_requirements": "SQL; Excel; Power BI", "city_name": None,
             "job_type": "", "job_link": "https://x/4", "source": "indeed"},
        ]
    )


class FakeEmbedder:
    """Deterministic bag-of-keywords 'embedding' so semantic code paths run without torch."""

    model_name = "fake"
    VOCAB = ["python", "learning", "react", "web", "flutter", "mobile", "sql", "data"]

    def _vec(self, text):
        t = text.lower()
        v = np.array([t.count(w) for w in self.VOCAB], dtype=np.float32) + 1e-3
        return v / np.linalg.norm(v)

    def encode_jobs(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_document(self, text):
        return self._vec(text)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def real_jobs_csv():
    p = ROOT / "data" / "all.csv"
    if not p.exists():
        pytest.skip("data/all.csv not built")
    return p
