"""Shared scraper plumbing: the Job record, page fetchers, and the scrape loop."""

from __future__ import annotations

import html as html_lib
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterator, Protocol

from bs4 import BeautifulSoup

log = logging.getLogger("jobmatcher.scrapers")

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36"
)


@dataclass
class Job:
    job_link: str
    job_title: str = ""
    company_name: str = ""
    job_description: str = ""
    job_requirements: str = ""
    city_name: str = ""
    job_type: str = ""
    label: str = ""
    source: str = ""
    extra: dict = field(default_factory=dict, repr=False)

    def to_row(self) -> dict:
        row = asdict(self)
        row.pop("extra")
        return row


def clean(text: str | None) -> str:
    """Decode HTML entities (some sites escape their JSON twice: "R&amp;D") and collapse whitespace."""
    return re.sub(r"\s+", " ", html_lib.unescape(text or "")).strip()


def soup_of(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def text_of(node) -> str:
    return clean(node.get_text(" ", strip=True)) if node is not None else ""


def html_to_text(fragment: str | None) -> str:
    return text_of(BeautifulSoup(fragment, "lxml")) if fragment else ""


# A heading that starts the requirements part of a description ("Job Requirements", "Qualifications", ...)
REQUIREMENTS_HEADING = re.compile(
    r"<(h[1-6]|strong|b)[^>]*>\s*(?:job\s+|key\s+|minimum\s+)?(?:requirements|qualifications|skills\s+required)\b[^<]{0,40}</\1>",
    re.I)


def split_requirements(description_html: str) -> tuple[str, str]:
    """('Job Description ... Job Requirements ...' html) -> (description text, requirements text).

    Wuzzuf and many JobPosting feeds put both parts in one description field, each under its own
    heading. Without a requirements heading the whole text is the description.
    """
    m = REQUIREMENTS_HEADING.search(description_html or "")
    if not m or not html_to_text(description_html[m.end():]):
        return html_to_text(description_html), ""
    return html_to_text(description_html[: m.start()]), html_to_text(description_html[m.end():])


def find_job_posting(html: str) -> dict | None:
    """The schema.org JobPosting JSON-LD that job sites embed for search engines (Google Jobs)."""
    import json

    for tag in soup_of(html).find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or tag.get_text() or "")
        except ValueError:
            continue
        stack = [data]
        while stack:
            item = stack.pop()
            if isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, dict):
                types = item.get("@type")
                types = types if isinstance(types, list) else [types]
                if "JobPosting" in types:
                    return item
                stack.extend(v for k, v in item.items() if k == "@graph")
    return None


def _first(x):
    return x[0] if isinstance(x, list) and x else x


def apply_job_posting(jp: dict, job: Job) -> Job:
    """Fill a Job from a schema.org JobPosting dict."""
    job.job_title = clean(jp.get("title")) or job.job_title
    org = _first(jp.get("hiringOrganization")) or {}
    job.company_name = clean(org.get("name") if isinstance(org, dict) else str(org)) or job.company_name
    loc = _first(jp.get("jobLocation")) or {}
    addr = loc.get("address", {}) if isinstance(loc, dict) else {}
    if isinstance(addr, dict):
        job.city_name = clean(addr.get("addressLocality") or addr.get("addressRegion")) or job.city_name
    et = jp.get("employmentType")
    if et:
        job.job_type = clean(", ".join(et) if isinstance(et, list) else str(et)).replace("_", " ").title()
    description, requirements = split_requirements(jp.get("description") or "")
    job.job_description = description or job.job_description
    reqs = [jp.get(k) for k in ("qualifications", "skills", "experienceRequirements", "educationRequirements")]
    reqs = [html_to_text(r) if isinstance(r, str) else clean(str(r)) for r in reqs if r]
    reqs = [r for r in [requirements] + reqs if r]
    if reqs:
        job.job_requirements = " ; ".join(reqs)
    return job


class StopRequested(Exception):
    """The service is shutting down: stop after the current job, keeping what was collected."""


class BlockedError(RuntimeError):
    """The site served a bot challenge / captcha instead of content."""


class Fetcher(Protocol):
    def get(self, url: str) -> str: ...
    def close(self) -> None: ...


class HttpFetcher:
    """requests-based fetcher with retries; enough for sites without bot protection."""

    def __init__(self, timeout: float = 25, retries: int = 3):
        import requests

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})
        self.timeout = timeout
        self.retries = retries

    def get(self, url: str) -> str:
        last = None
        for attempt in range(self.retries):
            r = self.session.get(url, timeout=self.timeout)
            if r.status_code == 200:
                return r.text
            last = r.status_code
            if r.status_code in (403, 401):
                raise BlockedError(f"{url} -> HTTP {r.status_code}")
            time.sleep(2 * (attempt + 1))  # 429 / 5xx: back off and retry
        if last == 429:
            # still "too many requests" after backing off: the site wants us to slow down, so the
            # collector treats it like a block (rest, then resume at this page), not as an error
            raise BlockedError(f"{url} -> HTTP 429 rate limit after {self.retries} attempts")
        raise RuntimeError(f"{url} -> HTTP {last} after {self.retries} attempts")

    def close(self) -> None:
        self.session.close()


CHALLENGE_TITLES = ("just a moment", "security check", "attention required", "verify you are human")
BLOCKED_TITLES = ("blocked", "access denied", "request unsuccessful")


def page_title(title_or_html: str) -> str:
    """The <title> of an HTML page, or the string itself if it is already a title."""
    t = title_or_html or ""
    m = re.search(r"<title[^>]*>(.*?)</title>", t, re.I | re.S)
    return clean(m.group(1)).lower() if m else clean(t[:300]).lower()


def is_challenge(title_or_html: str) -> bool:
    """Bot check (may clear by itself or with a person's help)."""
    t = page_title(title_or_html)
    return any(c in t for c in CHALLENGE_TITLES)


def is_blocked(title_or_html: str) -> bool:
    """Bot check or hard block: either way there is no content to parse."""
    t = page_title(title_or_html)
    return is_challenge(t) or any(re.search(rf"\b{b}\b", t) for b in BLOCKED_TITLES)


class BrowserFetcher:
    """A normal (non-stealth) Chrome via Selenium for pages that need JavaScript to render.

    It does not try to hide automation or get around bot protection. If the site shows a bot
    challenge, a person at the window (headless=False) may complete it within `challenge_timeout`;
    otherwise BlockedError is raised and that site is skipped.
    """

    def __init__(self, headless: bool = True, challenge_timeout: float = 60, settle: float = 1.5):
        from selenium import webdriver

        opts = webdriver.ChromeOptions()
        if headless:
            opts.add_argument("--headless=new")
        opts.add_argument("--window-size=1366,900")
        opts.add_experimental_option("prefs", {"profile.managed_default_content_settings.images": 2})
        # a private, throwaway profile per browser: parallel sites never share one, and it is
        # removed in close()
        import tempfile

        self.profile_dir = tempfile.mkdtemp(prefix="jobmatcher-chrome-")
        opts.add_argument(f"--user-data-dir={self.profile_dir}")
        service = None
        chrome_bin = os.environ.get("CHROME_BIN")
        if chrome_bin:  # inside Docker: Debian's chromium + chromedriver, no sandbox / small /dev/shm
            from selenium.webdriver.chrome.service import Service

            opts.binary_location = chrome_bin
            opts.add_argument("--no-sandbox")
            opts.add_argument("--disable-dev-shm-usage")
            service = Service(os.environ.get("CHROMEDRIVER", "/usr/bin/chromedriver"))
        # without CHROME_BIN, Selenium Manager finds Chrome and a matching driver by itself
        try:
            self.driver = webdriver.Chrome(options=opts, service=service)
        except Exception:
            self._remove_profile()
            raise
        self.driver.set_page_load_timeout(60)
        self.challenge_timeout = challenge_timeout
        self.settle = settle

    def get(self, url: str) -> str:
        from selenium.common.exceptions import TimeoutException

        try:
            self.driver.get(url)
        except TimeoutException:  # one slow page (renderer timeout): try it once more
            log.warning("page load timed out, retrying once: %s", url)
            time.sleep(5)
            self.driver.get(url)
        deadline = time.time() + self.challenge_timeout
        while is_challenge(self.driver.title):
            if time.time() > deadline:
                raise BlockedError(f"{url} -> bot check {self.driver.title!r} (site blocks automated access)")
            time.sleep(1)
        if is_blocked(self.driver.title):
            raise BlockedError(f"{url} -> {self.driver.title!r} (site blocks automated access)")
        time.sleep(self.settle)  # let client-side rendering finish
        return self.driver.page_source

    def _remove_profile(self) -> None:
        import shutil

        shutil.rmtree(self.profile_dir, ignore_errors=True)

    def close(self) -> None:
        try:
            self.driver.quit()
        finally:
            self._remove_profile()


# The query that lists every job on a site (an empty search) instead of one topic.
ALL_JOBS = "all jobs"


def is_all_jobs(query: str) -> bool:
    return clean(query).lower() in (ALL_JOBS, "all", "*", "")


# Related words per common search, so "mobile app" also counts "Android Developer" as relevant.
# Searches not listed here use just their own words.
RELATED_TERMS = {
    "data science": ["data", "machine learning", "ml", "ai", "analytics", "analyst", "scientist",
                     "statistic", "bi", "nlp", "computer vision", "deep learning", "mlops",
                     "artificial intelligence"],
    "web development": ["web", "frontend", "front-end", "front end", "backend", "back-end", "back end",
                        "full stack", "fullstack", "full-stack", "react", "angular", "vue", "node", "php",
                        "laravel", "django", ".net", "javascript", "typescript", "software", "developer"],
    "mobile app": ["mobile", "android", "ios", "flutter", "kotlin", "swift", "react native", "app"],
    "devops": ["devops", "sre", "site reliability", "cloud", "kubernetes", "infrastructure", "platform"],
    "data analysis": ["data", "analyst", "analytics", "bi", "business intelligence", "power bi", "tableau",
                      "reporting", "sql", "insights"],
    "backend": ["backend", "back-end", "back end", "server", "api", "node", "php", "laravel", "django",
                ".net", "java", "spring", "python", "golang", "software", "full stack", "fullstack", "full-stack"],
    "frontend": ["frontend", "front-end", "front end", "react", "angular", "vue", "javascript", "typescript",
                 "web", "ui", "next.js", "full stack", "fullstack", "full-stack"],
    "software engineer": ["software", "developer", "engineer", "programmer", "backend", "back-end", "frontend",
                          "front-end", "full stack", "fullstack", "full-stack"],
    "software testing": ["qa", "quality assurance", "quality control", "test", "automation", "sdet"],
    "ui ux design": ["ui", "ux", "designer", "design", "user experience", "user interface", "product designer"],
}


def relevance_pattern(query: str) -> re.Pattern:
    q = clean(query).lower()
    words = [w for w in re.split(r"\W+", q) if len(w) >= 2]
    terms = sorted(set(words + RELATED_TERMS.get(q, [])), key=len, reverse=True)
    # whole-word match, but allow plural/suffix forms ("scientist" ~ "scientists", "app" ~ "apps")
    return re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(t) for t in terms) + r")", re.I)


def relevant_share(query: str, stubs: list["Job"]) -> float | None:
    """Fraction of search results whose title matches the query; None if titles are unknown."""
    titles = [s.job_title for s in stubs if s.job_title]
    if not titles:
        return None
    pat = relevance_pattern(query)
    return sum(bool(pat.search(t)) for t in titles) / len(titles)


class Scraper(ABC):
    source: str = ""
    needs_browser: bool = False
    page_size: int = 10
    # the deepest result a site will show for one search (None = no known limit)
    max_results: int | None = None
    # set by the service: on_page(page) saves the position, should_stop() asks to finish early
    on_page: Callable[[int], None] | None = None
    should_stop: Callable[[], bool] | None = None
    # stop a search after this many pages in a row where every job is already stored and fresh
    # (results are newest first, so the rest was covered recently); 0 = read every page
    stop_after_known_pages: int = 3
    # stop paginating at the first page (after page 1) where fewer titles than this match the query
    min_page_relevance: float = 0.30

    def __init__(self, fetcher: Fetcher, delay: float = 1.0):
        self.fetcher = fetcher
        self.delay = delay

    # --- site specific, pure functions of HTML (unit-tested with fixtures) ---
    @abstractmethod
    def search_url(self, query: str, page: int, location: str) -> str: ...

    @abstractmethod
    def parse_search(self, html: str) -> list[Job]:
        """Job stubs (at least job_link) from one search-results page."""

    @abstractmethod
    def parse_job(self, html: str, job: Job) -> Job:
        """Fill in description/requirements/etc. from the job's own page."""

    def job_url(self, job: Job) -> str:
        return job.job_link

    def fetch(self, url: str, kind: str) -> str:
        from opentelemetry import trace

        with trace.get_tracer("jobmatcher").start_as_current_span(
                f"fetch.{kind}", attributes={"site": self.source, "url": url}):
            return self.fetcher.get(url)

    def _check_stop(self) -> None:
        if self.should_stop is not None and self.should_stop():
            raise StopRequested()

    # --- generic loop ---
    def iter_stubs(self, query: str, location: str, max_jobs: int, start_page: int = 0,
                   known: Callable[[str], bool] | None = None) -> Iterator[Job]:
        """Job stubs page by page until the results end. max_jobs <= 0 means no limit.

        The "all jobs" query is an empty search: every job the site lists, never cut as off-topic.
        """
        seen: set[str] = set()
        page = start_page  # > 0: resume a search that was stopped (e.g. by a bot check) last time
        everything = is_all_jobs(query)
        terms = "" if everything else query
        limit = max_jobs if max_jobs > 0 else float("inf")
        known_pages = 0
        while len(seen) < limit:
            if self.max_results is not None and page * self.page_size >= self.max_results:
                log.info("[%s] %r: reached the site's last result page (%d results)", self.source, query, self.max_results)
                break
            url = self.search_url(terms, page, location)
            self._check_stop()
            self.last_page = page  # where a resumed search should continue if this one is stopped
            if self.on_page is not None and page > start_page:
                self.on_page(page)  # saved as it goes, so a shutdown or power cut resumes here
            log.info("[%s] search page %d: %s", self.source, page, url)
            stubs = self.parse_search(self.fetch(url, "search"))
            new = [s for s in stubs if s.job_link and s.job_link not in seen]
            if not new:
                break
            share = None if everything or self.min_page_relevance <= 0 else relevant_share(query, stubs)
            if page > 0 and share is not None and share < self.min_page_relevance:
                # sites pad deep result pages with loosely related jobs; stop the search there
                log.info("[%s] %r page %d: only %.0f%% of titles match the search; stopping here",
                         self.source, query, page, share * 100)
                break
            if known is not None and self.stop_after_known_pages > 0:
                known_pages = known_pages + 1 if all(known(s.job_link) for s in new) else 0
                if known_pages >= self.stop_after_known_pages:
                    log.info("[%s] %r page %d: %d pages in a row already collected; stopping here",
                             self.source, query, page, known_pages)
                    for s in new:  # still count this page's jobs as skipped
                        seen.add(s.job_link)
                        yield s
                    break
            for s in new:
                seen.add(s.job_link)
                yield s
                if len(seen) >= limit:
                    return
            page += 1
            time.sleep(self.delay)

    def scrape(self, query: str, location: str = "Egypt", max_jobs: int = 50,
               skip: Callable[[str], bool] | None = None,
               on_batch: Callable[[list["Job"]], None] | None = None, batch_size: int = 25,
               start_page: int = 0) -> list[Job]:
        """Scrape up to max_jobs postings from the search results (max_jobs <= 0: all of them).

        skip(link) -> True means "already fresh in the database": the detail page is not fetched.
        self.skipped counts those, so callers can report them.
        on_batch(jobs) is called every batch_size jobs and once at the end, so a long search
        (thousands of jobs) saves as it goes instead of only when it finishes.
        """
        jobs = []
        pending: list[Job] = []
        self.skipped = 0
        try:
            self._scrape_into(query, location, max_jobs, skip, jobs, pending, on_batch, batch_size, start_page)
        finally:
            if on_batch is not None and pending:
                on_batch(pending)  # keep what was collected, even if the site blocks us midway
        return jobs

    def _scrape_into(self, query, location, max_jobs, skip, jobs, pending, on_batch, batch_size, start_page=0):
        for stub in self.iter_stubs(query, location, max_jobs, start_page, known=skip):
            self._check_stop()
            if skip is not None and skip(stub.job_link):
                self.skipped += 1
                continue
            try:
                time.sleep(self.delay)
                job = self.parse_job(self.fetch(self.job_url(stub), "job"), stub)
            except BlockedError:
                raise
            except Exception as exc:  # one bad posting must not kill the run
                log.warning("[%s] skipped %s: %s", self.source, stub.job_link, exc)
                continue
            job.label = ALL_JOBS if is_all_jobs(query) else query.lower()
            job.source = self.source
            jobs.append(job)
            log.info("[%s] %d/%s %s", self.source, len(jobs), max_jobs if max_jobs > 0 else "all", job.job_title)
            if on_batch is not None:
                pending.append(job)
                if len(pending) >= batch_size:
                    on_batch(pending[:])
                    pending.clear()
