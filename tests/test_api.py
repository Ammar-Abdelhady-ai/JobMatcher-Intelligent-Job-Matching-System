import threading

import pytest
from fastapi.testclient import TestClient

from jobmatcher.api import create_app
from jobmatcher.matching import JobMatcher
from jobmatcher.summarizer import PassthroughSummarizer
from tests.conftest import make_pdf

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
    from jobmatcher import config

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
