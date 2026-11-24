"""Offline scraper tests: parsers run against real pages saved in tests/fixtures/."""

import pytest

from jobmatcher.collector.scrapers import SCRAPERS
from jobmatcher.collector.scrapers.base import BlockedError, Job, Scraper
from jobmatcher.collector.scrapers.linkedin import LinkedInScraper
from tests.helpers import fixture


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


# ---------------- JSON-LD (schema.org JobPosting) sites: Wuzzuf, Bayt, Indeed ----------------
# Small hand-written pages in the shape these sites serve. The live sites sit behind Cloudflare,
# so the live tests (-m live) are what prove the selectors against today's real pages.

import json

from jobmatcher.collector.scrapers.base import apply_job_posting, find_job_posting, is_blocked, is_challenge
from jobmatcher.collector.scrapers.bayt import BaytScraper
from jobmatcher.collector.scrapers.indeed import IndeedScraper
from jobmatcher.collector.scrapers.wuzzuf import WuzzufScraper

POSTING = {
    "@context": "https://schema.org/",
    "@type": "JobPosting",
    "title": "Data Scientist",
    "description": "<p>Build <b>ML</b> models.</p><ul><li>Python</li><li>SQL</li></ul>",
    "hiringOrganization": {"@type": "Organization", "name": "Acme"},
    "jobLocation": [{"@type": "Place", "address": {"addressLocality": "Cairo", "addressCountry": "EG"}}],
    "employmentType": ["FULL_TIME"],
    "qualifications": "<ul><li>3+ years</li></ul>",
    "skills": "Python, Pandas",
}


def page_with(data):
    return f'<html><head><script type="application/ld+json">{json.dumps(data)}</script></head><body></body></html>'


def test_find_job_posting_direct_list_and_graph():
    assert find_job_posting(page_with(POSTING))["title"] == "Data Scientist"
    assert find_job_posting(page_with([{"@type": "BreadcrumbList"}, POSTING]))["title"] == "Data Scientist"
    assert find_job_posting(page_with({"@graph": [{"@type": "Organization"}, POSTING]}))["title"] == "Data Scientist"
    assert find_job_posting(page_with({"@type": "Organization"})) is None
    assert find_job_posting('<script type="application/ld+json">{broken</script>') is None


def test_apply_job_posting():
    job = apply_job_posting(POSTING, Job(job_link="x"))
    assert job.job_title == "Data Scientist"
    assert job.company_name == "Acme"
    assert job.city_name == "Cairo"
    assert job.job_type == "Full Time"
    assert job.job_description == "Build ML models. Python SQL"
    assert job.job_requirements == "3+ years ; Python, Pandas"


def test_apply_job_posting_tolerates_sparse_data():
    job = apply_job_posting({"title": "X", "hiringOrganization": "Acme Inc"}, Job(job_link="x", city_name="Giza"))
    assert (job.job_title, job.company_name, job.city_name) == ("X", "Acme Inc", "Giza")


def test_challenge_and_block_detection():
    assert is_challenge("<html><style>x</style><title>Just a moment...</title>")
    assert is_challenge("Security Check - Indeed.com")
    assert not is_challenge("Data Science Jobs in Egypt")
    assert is_blocked("<head><style>" + "x" * 5000 + "</style><title>Blocked - Indeed.com</title>")  # real Indeed page
    assert is_blocked("Access Denied")
    assert not is_blocked("<title>Blockchain Developer Jobs</title>")  # whole words only


@pytest.mark.parametrize("cls", [WuzzufScraper, BaytScraper, IndeedScraper])
def test_challenge_page_raises_blocked(cls):
    with pytest.raises(BlockedError):
        cls(FakeFetcher({})).parse_search("<html><title>Just a moment...</title></html>")
    with pytest.raises(BlockedError):
        cls(FakeFetcher({})).parse_search("<html><title>Blocked - Indeed.com</title></html>")


@pytest.mark.parametrize("cls", [WuzzufScraper, BaytScraper, IndeedScraper])
def test_job_pages_parse_from_json_ld(cls):
    job = cls(FakeFetcher({})).parse_job(page_with(POSTING), Job(job_link="x"))
    assert job.job_title == "Data Scientist" and job.company_name == "Acme"


@pytest.mark.parametrize("cls", [WuzzufScraper, BaytScraper])
def test_job_page_without_json_ld_raises(cls):
    with pytest.raises(ValueError):
        cls(FakeFetcher({})).parse_job("<html></html>", Job(job_link="x"))


def test_indeed_falls_back_to_description_block():
    html = '<h1>ML Engineer</h1><div id="jobDescriptionText">Work on NLP</div>'
    job = IndeedScraper(FakeFetcher({})).parse_job(html, Job(job_link="x"))
    assert (job.job_title, job.job_description) == ("ML Engineer", "Work on NLP")


def test_wuzzuf_search_parsing_and_url():
    s = WuzzufScraper(FakeFetcher({}))
    assert s.search_url("data science", 2, "Egypt") == "https://wuzzuf.net/search/jobs/?q=data%20science&start=2"
    html = """<h2><a href="/jobs/p/abc-data-scientist-cairo-egypt?o=1&l=sp">Data Scientist</a></h2>
              <a href="https://wuzzuf.net/jobs/p/abc-data-scientist-cairo-egypt">dup</a>
              <h2><a href="/jobs/p/def-ml-engineer">ML Engineer</a></h2>
              <a href="/jobs/careers/Acme-Egypt">company page</a>"""
    jobs = s.parse_search(html)
    assert [j.job_link for j in jobs] == ["https://wuzzuf.net/jobs/p/abc-data-scientist-cairo-egypt",
                                          "https://wuzzuf.net/jobs/p/def-ml-engineer"]
    assert jobs[0].job_title == "Data Scientist"


def test_bayt_search_parsing_and_url():
    s = BaytScraper(FakeFetcher({}))
    # 3-word queries used to produce "hhttps://..." in the old notebook
    assert s.search_url("mobile app developer", 0, "Egypt") == \
        "https://www.bayt.com/en/egypt/jobs/mobile-app-developer-jobs/?page=1"
    html = """<a href="/en/egypt/jobs/senior-data-scientist-5123456/">Senior Data Scientist</a>
              <a href="/en/egypt/jobs/senior-data-scientist-5123456/?ref=x">dup</a>
              <a href="/en/egypt/jobs/data-science-jobs/?page=2">next page</a>
              <a href="/en/company/acme-123/">company</a>"""
    jobs = s.parse_search(html)
    assert [j.job_link for j in jobs] == ["https://www.bayt.com/en/egypt/jobs/senior-data-scientist-5123456/"]


def test_indeed_search_parsing_and_url():
    s = IndeedScraper(FakeFetcher({}))
    # 4-word queries used to crash with NameError `searsh` in the old notebook
    assert s.search_url("senior data science engineer", 1, "Egypt") == \
        "https://eg.indeed.com/jobs?q=senior%20data%20science%20engineer&start=10"
    html = """<a data-jk="0123456789abcdef"><span title="Data Scientist">Data Scientist</span></a>
              <a href="/rc/clk?jk=fedcba9876543210&from=serp">Analyst</a>
              <a href="/viewjob?jk=0123456789abcdef">dup</a>"""
    links = [j.job_link for j in s.parse_search(html)]
    assert links == ["https://eg.indeed.com/viewjob?jk=0123456789abcdef",
                     "https://eg.indeed.com/viewjob?jk=fedcba9876543210"]
