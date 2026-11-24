"""Tests against the real world. Not run by default.

  pytest -m model   real MiniLM model on the real 2023 dataset (downloads ~90 MB once)
  pytest -m live    scrape a few real jobs from each site
"""

import pytest

from jobmatcher.collector.scrapers import SCRAPERS, make_scraper
from jobmatcher.collector.scrapers.base import BlockedError


@pytest.fixture(scope="module")
def embedder():
    pytest.importorskip("sentence_transformers")
    from jobmatcher.api.embeddings import Embedder

    e = Embedder()
    e.load()
    return e


@pytest.mark.model
def test_embedder_understands_meaning(embedder):
    import numpy as np

    cv = embedder.encode_document("I build neural networks and train deep learning models in PyTorch")
    near = embedder.encode_jobs(["Machine Learning Engineer"])[0]
    far = embedder.encode_jobs(["Accountant, financial statements and tax"])[0]
    assert float(np.dot(cv, near)) > float(np.dot(cv, far)) + 0.1
    long_cv = embedder.encode_document("python " * 5000)  # far beyond the model's input limit
    assert abs(np.linalg.norm(long_cv) - 1) < 1e-4


@pytest.mark.model
def test_semantic_matching_on_real_dataset(embedder, legacy_jobs_df, tmp_path):
    from jobmatcher.api.matching import JobMatcher

    m = JobMatcher(legacy_jobs_df, embedder=embedder, cache_dir=tmp_path)
    # judged by job title, because the 2023 'label' is just the search term used and is noisy
    # (e.g. a "Flutter Developer" found by the "web development" search)
    cases = {
        "Statistics graduate, built predictive models, regression, pandas, Jupyter, A/B tests":
            ("data", "machine learning", "analyst", "scientist", "statistic", "bi ", "business intelligence"),
        "Built responsive websites with React, Node.js and REST APIs; HTML CSS JavaScript":
            ("web", "front", "back", "full", "react", "node", "javascript", "software"),
        "Published Android and iOS apps written in Kotlin, Swift and Flutter":
            ("mobile", "android", "ios", "flutter", "kotlin", "swift", "react native"),
    }
    for cv, words in cases.items():
        top = m.rank(cv, 10)
        hits = sum(any(w in r["job_title"].lower() for w in words) for r in top)
        assert hits >= 8, (cv, [r["job_title"] for r in top])
    # second build hits the embedding cache
    import time

    t = time.perf_counter()
    JobMatcher(legacy_jobs_df, embedder=embedder, cache_dir=tmp_path)
    assert time.perf_counter() - t < 10


@pytest.mark.model
def test_api_end_to_end_with_real_model(embedder, legacy_jobs_df, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from jobmatcher.core import config, db
    from jobmatcher.api.app import create_app
    from jobmatcher.api.summarizer import PassthroughSummarizer
    from tests.helpers import make_pdf

    engine = db.get_engine(f"sqlite:///{tmp_path / 'e2e.db'}")
    db.init_db(engine)
    db.upsert_jobs(engine, legacy_jobs_df.to_dict(orient="records"))
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    import jobmatcher.api.app as api_mod

    monkeypatch.setattr(api_mod, "make_embedder", lambda: embedder)
    app = create_app(summarizer=PassthroughSummarizer(), engine=engine, register_db_metrics=False,
                     reload_interval=0)
    cv = make_pdf("Ahmed Ali - Flutter Developer\nSkills: Flutter, Dart, Firebase, Android, iOS\n"
                  "Experience: 3 years building cross-platform mobile apps")
    with TestClient(app) as c:
        assert c.get("/").json()["semantic"] is True
        r = c.post("/prediction", params={"number_of_jobs": 5}, files={"cv": ("cv.pdf", cv, "application/pdf")})
        assert r.status_code == 200
        top = r.json()["prediction"]
        titles = [j["job_title"].lower() for j in top]
        assert sum(any(w in t for w in ("flutter", "mobile", "android", "ios")) for t in titles) >= 4, titles
        assert 0 < top[-1]["score"] <= top[0]["score"] <= 1


@pytest.mark.live
@pytest.mark.parametrize("site", sorted(SCRAPERS))
def test_live_scrape(site):
    """LinkedIn must work. Cloudflare-protected sites must either work or report BlockedError cleanly."""
    try:
        scraper = make_scraper(site, headless=True, delay=1.5)
    except Exception as exc:
        pytest.skip(f"browser unavailable: {exc}")
    try:
        jobs = scraper.scrape("data science", max_jobs=3)
    except BlockedError as exc:
        if site == "linkedin":
            raise
        pytest.xfail(f"{site} blocks automated access: {exc}")
    finally:
        scraper.fetcher.close()
    assert jobs, f"{site}: no jobs parsed - selectors may be out of date"
    for j in jobs:
        assert j.job_link.startswith("https://") and j.job_title, j
        assert j.job_description, f"{site}: empty description for {j.job_link}"
        assert j.source == site and j.label == "data science"
