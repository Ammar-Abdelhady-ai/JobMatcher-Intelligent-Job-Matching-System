import threading

import pytest
from fastapi.testclient import TestClient

from jobmatcher.api.app import create_app
from jobmatcher.api.matching import JobMatcher
from jobmatcher.api.summarizer import PassthroughSummarizer
from tests.helpers import make_pdf

ML_CV = "Machine learning engineer. Python, PyTorch, deep learning, NLP, transformers."


@pytest.fixture
def client(jobs_df):
    app = create_app(matcher=JobMatcher(jobs_df), summarizer=PassthroughSummarizer())
    with TestClient(app) as c:
        yield c


def post(client, data=None, name="cv.pdf", n=2):
    data = make_pdf(ML_CV) if data is None else data
    return client.post("/prediction", params={"number_of_jobs": n},
                       files={"cv": (name, data, "application/pdf")})


def test_root_and_health(client):
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/").json()
    assert info["jobs"] == 4 and info["semantic"] is False


def test_prediction_happy_path(client):
    r = post(client)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["prediction"]) == 2
    assert body["prediction"][0]["job_link"] == "https://x/1"
    assert "Python" in body["summary"]


def test_uppercase_extension_accepted(client):
    assert post(client, name="CV.PDF").status_code == 200


@pytest.mark.parametrize("name", ["cv.docx", "cv.p", "cv.df", "cv", "pdf"])
def test_non_pdf_names_rejected(client, name):
    # the old check `ext not in ("pdf")` was a substring test that let "p" and "df" through
    assert post(client, name=name).status_code == 415


def test_garbage_bytes_with_pdf_name_is_400(client):
    assert post(client, data=b"not a pdf").status_code == 400


def test_pdf_without_text_is_422(client):
    assert post(client, data=make_pdf("")).status_code == 422


@pytest.mark.parametrize("n", [0, -1, 5])
def test_number_of_jobs_bounds(client, n):
    assert post(client, n=n).status_code == 422


def test_number_of_jobs_max_is_inclusive(client):
    assert len(post(client, n=4).json()["prediction"]) == 4


def test_missing_file_is_422(client):
    assert client.post("/prediction", params={"number_of_jobs": 1}).status_code == 422


def test_upload_size_limit(client, monkeypatch):
    from jobmatcher.core import config
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 100)
    assert post(client).status_code == 413


def test_concurrent_requests_do_not_mix_results(jobs_df):
    """The 2023 app shared one global summary list between requests."""
    app = create_app(matcher=JobMatcher(jobs_df), summarizer=PassthroughSummarizer())
    cvs = {
        "https://x/1": "Python PyTorch deep learning NLP",
        "https://x/2": "React TypeScript CSS HTML JavaScript",
        "https://x/3": "Flutter Dart Firebase mobile",
    }
    errors = []
    with TestClient(app) as c:

        def worker(expected, text):
            for _ in range(5):
                r = post(c, data=make_pdf(text), n=1)
                got = r.json()["prediction"][0]["job_link"]
                if got != expected or text.split()[0] not in r.json()["summary"]:
                    errors.append((expected, got))

        threads = [threading.Thread(target=worker, args=kv) for kv in cvs.items()]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert errors == []


# ---------------- database-backed app, metrics, reload ----------------

@pytest.fixture
def db_client(engine, jobs_df):
    from jobmatcher.core import db
    db.upsert_jobs(engine, jobs_df.iloc[:3].to_dict(orient="records"))
    app = create_app(summarizer=PassthroughSummarizer(), engine=engine, register_db_metrics=False)
    with TestClient(app) as c:
        yield c


def test_index_is_built_from_database(db_client):
    assert db_client.get("/").json()["jobs"] == 3
    assert db_client.get("/ready").json() == {"status": "ready", "jobs": 3}


def test_reload_picks_up_new_jobs(db_client, engine, jobs_df):
    from jobmatcher.core import db
    db.upsert_jobs(engine, jobs_df.iloc[3:].to_dict(orient="records"))
    assert db_client.post("/reload").json() == {"jobs": 4}
    assert db_client.get("/").json()["jobs"] == 4


def test_reload_without_database_is_409(client):
    assert client.post("/reload").status_code == 409


def test_empty_database_fails_startup_with_clear_message(engine):
    app = create_app(summarizer=PassthroughSummarizer(), engine=engine, register_db_metrics=False)
    with pytest.raises(RuntimeError, match="jobs table is empty"):
        with TestClient(app):
            pass


def test_metrics_exposed(client):
    post(client)
    post(client, name="x.docx")
    text = client.get("/metrics").text
    assert 'jobmatcher_predictions_total{outcome="ok"}' in text
    assert 'jobmatcher_predictions_total{outcome="rejected_415"}' in text
    assert 'jobmatcher_http_requests_total{method="POST",route="/prediction",status="200"}' in text
    assert 'jobmatcher_stage_duration_seconds_count{stage="jobs.rank"}' in text
    assert "jobmatcher_jobs_loaded 4.0" in text


def test_database_collector(engine, jobs_df):
    from jobmatcher.core import db
    from jobmatcher.api.app import DatabaseCollector

    db.upsert_jobs(engine, jobs_df.to_dict(orient="records"))
    db.record_run(engine, "linkedin", "q", "ok", 7, db.now())
    fams = {f.name: f for f in DatabaseCollector(engine).collect()}
    jobs = {tuple(s.labels.values()): s.value for s in fams["jobmatcher_db_jobs"].samples}
    assert jobs[("linkedin", "data science")] == 1
    assert fams["jobmatcher_last_scrape_jobs"].samples[0].value == 7


def test_api_matches_only_fresh_jobs(engine, jobs_df, monkeypatch):
    from jobmatcher.core import config, db
    monkeypatch.setattr(config, "JOB_MAX_AGE_DAYS", 14)
    db.upsert_jobs(engine, jobs_df.iloc[:1].to_dict(orient="records"), seen=False)  # old CSV job
    db.upsert_jobs(engine, jobs_df.iloc[1:].to_dict(orient="records"))              # seen live
    app = create_app(summarizer=PassthroughSummarizer(), engine=engine, register_db_metrics=False)
    with TestClient(app) as c:
        assert c.get("/").json()["jobs"] == 3


def test_api_falls_back_to_all_jobs_when_none_are_fresh(engine, jobs_df, monkeypatch):
    from jobmatcher.core import config, db
    monkeypatch.setattr(config, "JOB_MAX_AGE_DAYS", 14)
    db.upsert_jobs(engine, jobs_df.to_dict(orient="records"), seen=False)
    app = create_app(summarizer=PassthroughSummarizer(), engine=engine, register_db_metrics=False)
    with TestClient(app) as c:  # serves instead of crash-looping
        assert c.get("/").json()["jobs"] == 4
