"""Shared scraper plumbing: the Job record, page fetchers, and the scrape loop."""

from __future__ import annotations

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
    """Collapse whitespace; None -> ''."""
    return re.sub(r"\s+", " ", text or "").strip()


def soup_of(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def text_of(node) -> str:
    return clean(node.get_text(" ", strip=True)) if node is not None else ""


def html_to_text(fragment: str | None) -> str:
    return text_of(BeautifulSoup(fragment, "lxml")) if fragment else ""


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
    job.job_description = html_to_text(jp.get("description")) or job.job_description
    reqs = [jp.get(k) for k in ("qualifications", "skills", "experienceRequirements", "educationRequirements")]
    reqs = [html_to_text(r) if isinstance(r, str) else clean(str(r)) for r in reqs if r]
    if reqs:
        job.job_requirements = " ; ".join(r for r in reqs if r)
    return job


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
    challenge, a person at the visible window may complete it within `challenge_timeout`;
    otherwise BlockedError is raised and that site is skipped.
    """

    def __init__(self, headless: bool = False, challenge_timeout: float = 60, settle: float = 1.5):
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


class Scraper(ABC):
    source: str = ""
    needs_browser: bool = False
    page_size: int = 10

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

    # --- generic loop ---
    def iter_stubs(self, query: str, location: str, max_jobs: int) -> Iterator[Job]:
        seen: set[str] = set()
        page = 0
        while len(seen) < max_jobs:
            url = self.search_url(query, page, location)
            log.info("[%s] search page %d: %s", self.source, page, url)
            stubs = self.parse_search(self.fetch(url, "search"))
            new = [s for s in stubs if s.job_link and s.job_link not in seen]
            if not new:
                break
            for s in new:
                seen.add(s.job_link)
                yield s
                if len(seen) >= max_jobs:
                    return
            page += 1
            time.sleep(self.delay)

    def scrape(self, query: str, location: str = "Egypt", max_jobs: int = 50,
               skip: Callable[[str], bool] | None = None) -> list[Job]:
        """Scrape up to max_jobs postings from the search results.

        skip(link) -> True means "already fresh in the database": the detail page is not fetched.
        self.skipped counts those, so callers can report them.
        """
        jobs = []
        self.skipped = 0
        for stub in self.iter_stubs(query, location, max_jobs):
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
            job.label = query.lower()
            job.source = self.source
            jobs.append(job)
            log.info("[%s] %d/%d %s", self.source, len(jobs), max_jobs, job.job_title)
        return jobs
