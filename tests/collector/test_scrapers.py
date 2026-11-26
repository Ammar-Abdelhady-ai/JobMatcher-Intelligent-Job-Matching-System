"""Offline scraper tests: parsers run against real pages saved in tests/fixtures/."""

import pytest

from jobmatcher.collector.scrapers import SCRAPERS
from jobmatcher.collector.scrapers.base import BlockedError, Job, Scraper, relevance_pattern, relevant_share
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


def test_linkedin_bullet_only_posting_keeps_full_text_as_description():
    html = """<h1 class="top-card-layout__title">Risk Analyst</h1>
      <div class="show-more-less-html__markup"><strong>Key Duties &amp; Responsibilities</strong>
      <ul><li>Build credit risk dashboards</li><li>Monitor portfolio KPIs</li></ul>
      <strong>Requirements</strong><ul><li>SQL and Power BI</li></ul></div>"""
    job = LinkedInScraper(FakeFetcher({})).parse_job(html, Job(job_link="x"))
    assert job.job_description == ("Key Duties & Responsibilities Build credit risk dashboards "
                                   "Monitor portfolio KPIs Requirements SQL and Power BI")
    assert job.job_requirements == "Build credit risk dashboards ; Monitor portfolio KPIs ; SQL and Power BI"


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
    assert set(SCRAPERS) == {"linkedin", "wuzzuf", "bayt", "indeed", "jsearch"}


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


# ---------------- stopping when search results become off-topic ----------------

@pytest.mark.parametrize("query, title, relevant", [
    ("mobile app", "Senior Android Engineer", True),
    ("mobile app", "Flutter Developer", True),
    ("mobile app", "Mobile Apps Lead", True),
    ("mobile app", "Field Sales Representative", False),
    ("data science", "BI Engineer", True),
    ("data science", "Artificial Intelligence Instructor", True),
    ("data science", "Senior Data Scientist", True),
    ("data science", "Warehouse Senior Admin", False),
    ("data science", "Email Campaign Manager", False),  # "ai" inside "Email" is not a match
    ("web development", "Front-End Developer", True),
    ("web development", "Outbound Sales Representative", False),
    ("blockchain", "Blockchain Engineer", True),  # unknown query: its own words
    ("backend", "Senior Back-End Engineer (Node.js)", True),
    ("backend", "Accountant", False),
    ("software testing", "Senior QA Automation Engineer", True),
    ("software testing", "Sales Executive", False),
    ("ui ux design", "Senior Product Designer", True),
    ("data analysis", "Power BI Developer", True),
    ("frontend", "Angular Developer", True),
])
def test_relevance_pattern(query, title, relevant):
    assert bool(relevance_pattern(query).search(title)) is relevant


def test_relevant_share():
    stubs = [Job(job_link=str(i), job_title=t) for i, t in
             enumerate(["Android Developer", "iOS Engineer", "Sales Rep", "Accountant"])]
    assert relevant_share("mobile app", stubs) == 0.5
    assert relevant_share("mobile app", [Job(job_link="x")]) is None  # no titles -> no judgement


class TitledToy(ToyScraper):
    def parse_search(self, html):
        return [Job(job_link=l.split(":")[0], job_title=l.split(":")[1]) for l in html.split(",") if l]


def test_pagination_stops_at_off_topic_page():
    pages = {
        "search/0": "a:Android Dev,b:Accountant",                       # page 1 always taken
        "search/1": "c:Flutter Dev,d:iOS Dev,e:Sales",                  # 67% relevant -> continue
        "search/2": "f:Sales,g:Cashier,h:Driver,i:Android Dev",         # 25% -> stop before taking it
        "search/3": "j:Kotlin Dev",
    }
    pages.update({k: k.upper() for k in "abcdefghij"})
    s = TitledToy(FakeFetcher(pages), delay=0)
    jobs = s.scrape("mobile app", max_jobs=100)
    assert [j.job_link for j in jobs] == ["a", "b", "c", "d", "e"]
    assert "search/3" not in s.fetcher.calls


# ---------------- requirements inside the JobPosting description (Wuzzuf) ----------------

from jobmatcher.collector.scrapers.base import split_requirements


def test_wuzzuf_requirements_are_split_from_description():
    jp = {"@type": "JobPosting", "title": "Backend Developer",
          "description": "<section><h1>Job Description</h1><ul><li><p>Build REST APIs.</p></li></ul>"
                         "<h1>Job Requirements</h1><ul><li><p>3+ years of PHP and Laravel.</p></li>"
                         "<li><p>MySQL and Redis.</p></li></ul></section>"}
    html = f'<script type="application/ld+json">{__import__("json").dumps(jp)}</script>'
    job = WuzzufScraper(FakeFetcher({})).parse_job(html, Job(job_link="x"))
    assert job.job_description == "Job Description Build REST APIs."
    assert job.job_requirements == "3+ years of PHP and Laravel. MySQL and Redis."


@pytest.mark.parametrize("html, desc, req", [
    ("<p>Only a description.</p>", "Only a description.", ""),
    ("<p>About us</p><strong>Qualifications</strong><p>BSc in CS</p>", "About us", "BSc in CS"),
    ("<p>Text</p><h2>Requirements:</h2>", "Text Requirements:", ""),  # empty section: keep all as description
    ("<p>We have requirements for growth</p>", "We have requirements for growth", ""),  # not a heading
])
def test_split_requirements(html, desc, req):
    assert split_requirements(html) == (desc, req)


# ---------------- all jobs, no limit, saving as it goes ----------------

from jobmatcher.collector.scrapers.base import ALL_JOBS
from jobmatcher.collector.scrapers.bayt import BaytScraper


def test_all_jobs_is_an_empty_search_with_no_limit_and_no_topic_cut():
    pages = {"search/0": "a:Android Dev", "search/1": "b:Sales,c:Cashier,d:Driver", "search/2": "e:Accountant",
             "search/3": ""}
    pages.update({k: k.upper() for k in "abcde"})

    class EmptyQueryToy(TitledToy):
        def search_url(self, query, page, location):
            assert query == ""  # "all jobs" is sent to the site as an empty search
            return f"search/{page}"

    jobs = EmptyQueryToy(FakeFetcher(pages), delay=0).scrape(ALL_JOBS, max_jobs=0)
    assert [j.job_link for j in jobs] == ["a", "b", "c", "d", "e"]  # off-topic pages kept, every page read
    assert {j.label for j in jobs} == {"all jobs"}


def test_topic_search_without_relevance_cut_reads_every_page():
    pages = {"search/0": "a:Android Dev", "search/1": "b:Sales,c:Cashier", "search/2": ""}
    pages.update({k: k.upper() for k in "abc"})
    s = TitledToy(FakeFetcher(pages), delay=0)
    s.min_page_relevance = 0
    assert len(s.scrape("mobile app", max_jobs=0)) == 3


def test_jobs_are_handed_over_in_batches_and_kept_when_blocked_midway():
    pages = {"search/0": "a,b,c,d,e", "search/1": "f", "a": "A", "b": "B", "c": "C", "d": "D", "e": "E",
             "f": BlockedError("captcha")}
    batches = []
    s = toy(lambda url: (_ for _ in ()).throw(pages[url]) if isinstance(pages[url], Exception) else pages[url])
    with pytest.raises(BlockedError):
        s.scrape("x", max_jobs=0, on_batch=lambda b: batches.append([j.job_link for j in b]), batch_size=2)
    assert batches == [["a", "b"], ["c", "d"], ["e"]]  # the last partial batch is saved too


def test_bayt_all_jobs_url():
    s = BaytScraper(FakeFetcher({}))
    assert s.search_url("", 0, "Egypt") == "https://www.bayt.com/en/egypt/jobs/?page=1"
    assert s.search_url("data science", 1, "Egypt") == "https://www.bayt.com/en/egypt/jobs/data-science-jobs/?page=2"


def test_linkedin_stops_at_its_last_result_page_instead_of_erroring():
    calls = []

    def page(url):
        calls.append(url)
        if "start=1000" in url:
            raise RuntimeError("HTTP 400")  # what LinkedIn really answers
        start = int(url.rsplit("start=", 1)[1])
        return "".join(f'<div class="base-search-card" data-entity-urn="urn:li:jobPosting:{start + i}">'
                       f'<a class="base-card__full-link" href="https://eg.linkedin.com/jobs/view/j-{start + i}"></a>'
                       f'<h3 class="base-search-card__title">Data Analyst</h3></div>' for i in range(10))

    s = LinkedInScraper(FakeFetcher(page), delay=0)
    stubs = list(s.iter_stubs("data analysis", "Egypt", 0))
    assert len(stubs) == 1000 and not any("start=1000" in u for u in calls)


def test_search_can_resume_at_a_page():
    pages = {"search/2": "c", "search/3": "", "c": "C"}
    s = toy(pages)
    assert [j.job_link for j in s.scrape("x", max_jobs=0, start_page=2)] == ["c"]
    assert "search/0" not in s.fetcher.calls and s.last_page == 3


def test_search_stops_after_pages_that_are_all_already_collected():
    pages = {f"search/{i}": f"n{i}a,n{i}b" for i in range(10)}
    pages.update({f"n{i}{x}": "X" for i in range(10) for x in "ab"})
    known = {f"n{i}{x}" for i in range(1, 10) for x in "ab"}  # only page 0 has new jobs
    s = toy(pages)
    jobs = s.scrape("x", max_jobs=0, skip=known.__contains__)
    assert [j.job_link for j in jobs] == ["n0a", "n0b"]
    assert s.skipped == 6 and "search/4" not in s.fetcher.calls  # pages 1-3 known -> stop


def test_known_page_streak_resets_on_a_page_with_new_jobs():
    pages = {"search/0": "a", "search/1": "b", "search/2": "c", "search/3": "d", "search/4": "e", "search/5": ""}
    pages.update({k: k.upper() for k in "abcde"})
    known = {"a", "c", "d", "e"}  # a known, b new (streak reset), then c, d known -> stop
    s = toy(pages)
    s.stop_after_known_pages = 2
    assert [j.job_link for j in s.scrape("x", max_jobs=0, skip=known.__contains__)] == ["b"]
    assert "search/4" not in s.fetcher.calls


def test_persistent_http_429_is_treated_as_a_block(monkeypatch):
    from jobmatcher.collector.scrapers.base import HttpFetcher
    monkeypatch.setattr("time.sleep", lambda s: None)

    class R:
        status_code, text = 429, ""

    f = HttpFetcher(retries=2)
    monkeypatch.setattr(f.session, "get", lambda url, timeout: R())
    with pytest.raises(BlockedError, match="429"):
        f.get("https://x")


def test_clean_decodes_double_escaped_entities():
    from jobmatcher.collector.scrapers.base import clean
    assert clean("Control &amp; Reporting  Coordinator") == "Control & Reporting Coordinator"
    assert clean("R&amp;D &#8211; Lead") == "R&D – Lead"
