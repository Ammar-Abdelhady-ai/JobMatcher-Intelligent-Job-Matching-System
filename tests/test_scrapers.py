"""Offline scraper tests: parsers run against real pages saved in tests/fixtures/."""

import pytest

from jobmatcher.scrapers import SCRAPERS
from jobmatcher.scrapers.base import BlockedError, Job, Scraper
from jobmatcher.scrapers.linkedin import LinkedInScraper
from tests.conftest import fixture


class FakeFetcher:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def get(self, url):
        self.calls.append(url)
        page = self.pages(url) if callable(self.pages) else self.pages[url]
        if isinstance(page, Exception):
            raise page
        return page

    def close(self):
        pass


# ---------------- LinkedIn ----------------

def test_linkedin_search_url_encodes_multiword_queries():
    s = LinkedInScraper(FakeFetcher({}))
    url = s.search_url("data science engineer", 2, "Egypt")
    assert "keywords=data%20science%20engineer" in url and "start=20" in url


def test_linkedin_parse_search_fixture():
    jobs = LinkedInScraper(FakeFetcher({})).parse_search(fixture("linkedin_search.html"))
    assert len(jobs) == 10
    for j in jobs:
        assert j.job_link.startswith("https://") and "linkedin.com/jobs/view/" in j.job_link
        assert "?" not in j.job_link  # tracking params stripped -> stable dedupe key
        assert j.job_title and j.company_name and j.city_name
        assert j.extra["id"].isdigit()
    assert jobs[0].job_title == "Senior Data Scientist"
    assert jobs[0].company_name == "Klivvr"


def test_linkedin_parse_job_fixture():
    s = LinkedInScraper(FakeFetcher({}))
    stub = Job(job_link="https://eg.linkedin.com/jobs/view/x-4484014744")
    job = s.parse_job(fixture("linkedin_job.html"), stub)
    assert job.job_title == "Senior Data Scientist"
    assert job.company_name == "Klivvr"
    assert job.city_name == "Cairo, Cairo, Egypt"
    assert job.job_type == "Full-time"
    assert "Senior Data Scientist" in job.job_description
    assert len(job.job_requirements) > 100 and " ; " in job.job_requirements
    assert "seniority level" in job.extra


def test_linkedin_parse_job_without_description_raises():
    with pytest.raises(ValueError):
        LinkedInScraper(FakeFetcher({})).parse_job("<html></html>", Job(job_link="x"))


# ---------------- generic scrape loop ----------------

class ToyScraper(Scraper):
    source = "toy"

    def search_url(self, query, page, location):
        return f"search/{page}"

    def parse_search(self, html):
        return [Job(job_link=link) for link in html.split(",") if link]

    def parse_job(self, html, job):
        if html == "BAD":
            raise ValueError("broken posting")
        job.job_title = html
        return job


def toy(pages):
    return ToyScraper(FakeFetcher(pages), delay=0)


def test_loop_paginates_until_empty_page_and_dedupes():
    pages = {"search/0": "a,b", "search/1": "b,c", "search/2": "", "a": "A", "b": "B", "c": "C"}
    jobs = toy(pages).scrape("Data Science", max_jobs=50)
    assert [j.job_title for j in jobs] == ["A", "B", "C"]
    assert all(j.label == "data science" and j.source == "toy" for j in jobs)


def test_loop_respects_max_jobs():
    s = toy(lambda url: "a,b,c,d" if url.startswith("search") else url.upper())
    assert len(s.scrape("x", max_jobs=2)) == 2
    assert s.fetcher.calls.count("search/0") == 1


def test_loop_stops_when_page_repeats():
    # sites often return the last page again for out-of-range page numbers
    s = toy(lambda url: "a,b" if url.startswith("search") else "T")
    assert len(s.scrape("x", max_jobs=10)) == 2


def test_loop_skips_broken_postings():
    pages = {"search/0": "a,b", "search/1": "", "a": "BAD", "b": "B"}
    assert [j.job_title for j in toy(pages).scrape("x")] == ["B"]


def test_loop_skips_posting_fetch_errors():
    pages = {"search/0": "a,b", "search/1": "", "a": RuntimeError("HTTP 500"), "b": "B"}
    assert [j.job_title for j in toy(pages).scrape("x")] == ["B"]


def test_loop_propagates_blocking():
    pages = {"search/0": "a", "a": BlockedError("captcha")}
    with pytest.raises(BlockedError):
        toy(pages).scrape("x")


def test_job_to_row_matches_schema():
    from jobmatcher import JOB_COLUMNS

    assert set(Job(job_link="x").to_row()) == set(JOB_COLUMNS)


def test_registry_has_all_four_sites():
    assert set(SCRAPERS) == {"linkedin", "wuzzuf", "bayt", "indeed"}
