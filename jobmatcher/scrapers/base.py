"""Shared scraper plumbing: the Job record, page fetchers, and the scrape loop."""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Iterator, Protocol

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


class BrowserFetcher:
    """Real Chrome via Selenium, for Cloudflare-protected sites. Waits out the JS challenge."""

    def __init__(self, headless: bool = False, challenge_timeout: float = 30, settle: float = 1.5):
        from selenium import webdriver

        opts = webdriver.ChromeOptions()
        if headless:
            opts.add_argument("--headless=new")
        opts.add_argument("--window-size=1366,900")
        opts.add_argument("--disable-blink-features=AutomationControlled")
        opts.add_experimental_option("excludeSwitches", ["enable-automation"])
        opts.add_experimental_option("prefs", {"profile.managed_default_content_settings.images": 2})
        self.driver = webdriver.Chrome(options=opts)  # Selenium Manager finds/downloads the driver
        self.driver.execute_cdp_cmd(
            "Page.addScriptToEvaluateOnNewDocument",
            {"source": "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})"},
        )
        self.challenge_timeout = challenge_timeout
        self.settle = settle

    def get(self, url: str) -> str:
        self.driver.get(url)
        deadline = time.time() + self.challenge_timeout
        while any(t in self.driver.title.lower() for t in CHALLENGE_TITLES):
            if time.time() > deadline:
                raise BlockedError(f"{url} -> stuck on bot challenge {self.driver.title!r}")
            time.sleep(1)
        time.sleep(self.settle)  # let client-side rendering finish
        return self.driver.page_source

    def close(self) -> None:
        self.driver.quit()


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

    # --- generic loop ---
    def iter_stubs(self, query: str, location: str, max_jobs: int) -> Iterator[Job]:
        seen: set[str] = set()
        page = 0
        while len(seen) < max_jobs:
            url = self.search_url(query, page, location)
            log.info("[%s] search page %d: %s", self.source, page, url)
            stubs = self.parse_search(self.fetcher.get(url))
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

    def scrape(self, query: str, location: str = "Egypt", max_jobs: int = 50) -> list[Job]:
        jobs = []
        for stub in self.iter_stubs(query, location, max_jobs):
            try:
                time.sleep(self.delay)
                job = self.parse_job(self.fetcher.get(self.job_url(stub)), stub)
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
