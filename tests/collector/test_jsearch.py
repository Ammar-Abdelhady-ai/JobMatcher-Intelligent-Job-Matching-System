"""JSearch (licensed Google for Jobs API): offline tests with a fake HTTP session."""

import pytest

from jobmatcher.collector.scrapers import default_sites
from jobmatcher.collector.scrapers.base import BlockedError
from jobmatcher.collector.scrapers.jsearch import JSearchScraper, best_link, to_job


def item(i, publisher="Indeed", link=None, **kw):
    return dict({
        "job_id": f"id{i}", "job_title": f"Backend Developer {i}", "employer_name": "Acme",
        "job_publisher": publisher,
        "job_apply_link": link or f"https://eg.indeed.com/viewjob?jk={i:016x}&from=serp",
        "job_description": "Build APIs.", "job_city": "Cairo", "job_employment_type": "FULLTIME",
        "job_highlights": {"Qualifications": ["PHP", "Laravel"], "Responsibilities": ["Ship features"]},
    }, **kw)


class Resp:
    def __init__(self, status, data):
        self.status_code, self._data, self.text = status, data, str(data)

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, pages, status=200):
        self.pages, self.status, self.calls = pages, status, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params), dict(headers)))
        key = params.get("cursor") or params.get("page")
        return Resp(self.status, self.pages.get(key, {"data": []}))

    def close(self):
        pass


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("JSEARCH_API_KEY", "k123")
    monkeypatch.setenv("JSEARCH_PAGES_PER_CALL", "1")


def test_job_fields_and_direct_link():
    job = to_job(item(1), "backend")
    assert job.job_link == "https://eg.indeed.com/viewjob?jk=0000000000000001"  # canonical, direct
    assert (job.source, job.company_name, job.city_name, job.job_type) == ("indeed", "Acme", "Cairo", "Fulltime")
    assert job.job_requirements == "PHP ; Laravel ; Ship features"
    assert job.label == "backend"


def test_known_site_link_is_preferred_and_other_publishers_keep_their_name():
    it = item(2, publisher="Glassdoor", link="https://www.glassdoor.com/job/123",
              apply_options=[{"publisher": "Bayt", "apply_link": "https://www.bayt.com/en/egypt/jobs/dev-70091919/?x=1"}])
    assert best_link(it) == "https://www.bayt.com/en/egypt/jobs/dev-70091919/?x=1"
    assert to_job(it, "x").source == "bayt"
    assert to_job(item(3, publisher="Glassdoor", link="https://www.glassdoor.com/job/9"), "x").source == "glassdoor"


def test_paged_layout_reads_until_a_short_page(key):
    full = {"data": [item(i) for i in range(10)]}
    session = FakeSession({1: full, 2: {"data": [item(i) for i in range(10, 13)]}})
    s = JSearchScraper(None, delay=0, session=session)
    saved = []
    jobs = s.scrape("all jobs", "Egypt", max_jobs=0, on_batch=saved.extend)
    assert len(jobs) == 13 and len(saved) == 13
    url, params, headers = session.calls[0]
    assert url == "https://jsearch.p.rapidapi.com/search"
    assert params["query"] == "jobs in Egypt" and params["country"] == "eg" and params["page"] == 1
    assert headers == {"X-RapidAPI-Key": "k123", "X-RapidAPI-Host": "jsearch.p.rapidapi.com"}
    assert {j.label for j in jobs} == {"all jobs"}


def test_cursor_layout_and_bearer_auth(key, monkeypatch):
    monkeypatch.setenv("JSEARCH_AUTH", "bearer")
    session = FakeSession({1: {"data": {"jobs": [item(1)], "cursor": "c2"}},
                           "c2": {"data": {"jobs": [item(2)], "cursor": None}}})
    jobs = JSearchScraper(None, delay=0, session=session).scrape("backend", "Egypt", max_jobs=0)
    assert len(jobs) == 2 and session.calls[1][1]["cursor"] == "c2"
    assert session.calls[0][1]["query"] == "backend jobs in Egypt"
    assert session.calls[0][2] == {"Authorization": "Bearer k123"}


def test_without_key_it_errors_clearly(monkeypatch):
    monkeypatch.delenv("JSEARCH_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="JSEARCH_API_KEY"):
        JSearchScraper(None, session=FakeSession({})).scrape("x")


def test_rejected_key_counts_as_blocked(key):
    with pytest.raises(BlockedError):
        JSearchScraper(None, delay=0, session=FakeSession({}, status=403)).scrape("x", max_jobs=0)


def test_jsearch_is_a_default_site_only_with_a_key(monkeypatch):
    monkeypatch.delenv("JSEARCH_API_KEY", raising=False)
    assert "jsearch" not in default_sites()
    monkeypatch.setenv("JSEARCH_API_KEY", "k")
    assert default_sites()[-1] == "jsearch"


def test_paid_site_runs_at_most_every_n_hours(engine, monkeypatch):
    from jobmatcher.collector.service import Collector, Settings
    from jobmatcher.core import db

    monkeypatch.setenv("COLLECTOR_EVERY_HOURS_JSEARCH", "24")
    c = Collector(engine, Settings(sites=["linkedin", "jsearch"], queries=["x"]))
    assert c._sites_this_cycle() == ["linkedin", "jsearch"]  # never ran
    db.record_run(engine, "jsearch", "x", "ok", 5, db.now())
    assert c._sites_this_cycle() == ["linkedin"]  # ran just now: wait a day
