"""JSearch: a licensed job-search API over Google for Jobs (Indeed, Bayt, LinkedIn, Glassdoor, ...).

Indeed and Bayt block automated browsing with bot checks, and this project does not get around
those. JSearch is the legitimate route to their postings: it is a paid API that already aggregates
them, so one API call returns full jobs (no detail pages to fetch). Each job is stored under the
site that published it (job_publisher), with a direct link to the posting on that site.

Settings (environment):
  JSEARCH_API_KEY      required; without it this source reports an error and the others carry on
  JSEARCH_BASE_URL     default https://jsearch.p.rapidapi.com (RapidAPI)
  JSEARCH_SEARCH_PATH  default /search
  JSEARCH_AUTH         rapidapi (X-RapidAPI-Key + X-RapidAPI-Host, default) | bearer | x-api-key
  JSEARCH_COUNTRY      default eg
  JSEARCH_DATE_POSTED  all | today | 3days | week | month (default month: only current postings)
  JSEARCH_PAGES_PER_CALL  1-20, default 10 (10 jobs per page; each page is one paid request)
  JSEARCH_MAX_PAGES    stop a search after this many pages, default 100 (0 = no limit)

Both response layouts are understood: {"data": [jobs...]} paged with page=N, and
{"data": {"jobs": [...], "cursor": "..."}} paged with cursor=...
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable, Iterator
from urllib.parse import urlsplit

from jobmatcher.core.links import canonical_link

from .base import ALL_JOBS, BlockedError, Job, Scraper, clean, is_all_jobs

log = logging.getLogger("jobmatcher.scrapers")

# job_publisher / link host -> our source names, so JSearch jobs line up with the scraped ones
KNOWN_SITES = {"indeed": "indeed", "bayt": "bayt", "linkedin": "linkedin", "wuzzuf": "wuzzuf"}


def source_name(publisher: str, link: str) -> str:
    host = urlsplit(link).netloc.lower()
    for key, name in KNOWN_SITES.items():
        if key in host or key in (publisher or "").lower():
            return name
    return clean(publisher).lower()[:32] or "jsearch"


def best_link(job: dict) -> str:
    """The posting on a site we know (Indeed/Bayt/LinkedIn/Wuzzuf) if offered, else the main link."""
    options = [o for o in job.get("apply_options") or [] if isinstance(o, dict) and o.get("apply_link")]
    for o in options:
        if source_name(o.get("publisher", ""), o["apply_link"]) in KNOWN_SITES.values():
            return o["apply_link"]
    return job.get("job_apply_link") or (options[0]["apply_link"] if options else "") or job.get("job_google_link", "")


def to_job(item: dict, label: str) -> Job | None:
    link = canonical_link(best_link(item))
    title = clean(item.get("job_title"))
    if not link or not title:
        return None
    highlights = item.get("job_highlights") or {}
    reqs = [clean(x) for key in ("Qualifications", "Responsibilities") for x in highlights.get(key) or []]
    et = item.get("job_employment_type") or ", ".join(item.get("job_employment_types") or [])
    return Job(
        job_link=link,
        job_title=title,
        company_name=clean(item.get("employer_name")),
        job_description=clean(item.get("job_description")),
        job_requirements=" ; ".join(r for r in reqs if r),
        city_name=clean(item.get("job_city") or item.get("job_location") or item.get("job_country")),
        job_type=clean(str(et)).replace("_", " ").title(),
        label=label,
        source=source_name(item.get("job_publisher", ""), link),
    )


class JSearchScraper(Scraper):
    source = "jsearch"
    page_size = 10

    def __init__(self, fetcher=None, delay: float = 1.0, session=None):
        super().__init__(fetcher, delay=delay)
        self.api_key = os.environ.get("JSEARCH_API_KEY", "")
        self.base_url = os.environ.get("JSEARCH_BASE_URL", "https://jsearch.p.rapidapi.com").rstrip("/")
        self.search_path = os.environ.get("JSEARCH_SEARCH_PATH", "/search")
        self.auth = os.environ.get("JSEARCH_AUTH", "rapidapi").lower()
        self.country = os.environ.get("JSEARCH_COUNTRY", "eg")
        self.date_posted = os.environ.get("JSEARCH_DATE_POSTED", "month")
        self.pages_per_call = max(1, min(20, int(os.environ.get("JSEARCH_PAGES_PER_CALL", "10"))))
        self.max_pages = int(os.environ.get("JSEARCH_MAX_PAGES", "100"))
        if session is None:
            import requests

            session = requests.Session()
        self.session = session
        self.fetcher = _SessionFetcher(session)  # the service closes sources through .fetcher

    # the Scraper interface for HTML sites; this source gets whole jobs from search() instead
    def search_url(self, query: str, page: int, location: str) -> str:
        return self.base_url + self.search_path

    def parse_search(self, html: str) -> list[Job]:
        raise NotImplementedError("JSearch returns JSON jobs; see search()")

    def parse_job(self, html: str, job: Job) -> Job:
        return job

    def headers(self) -> dict:
        if self.auth == "bearer":
            return {"Authorization": f"Bearer {self.api_key}"}
        if self.auth == "x-api-key":
            return {"x-api-key": self.api_key}
        return {"X-RapidAPI-Key": self.api_key, "X-RapidAPI-Host": urlsplit(self.base_url).netloc}

    def call(self, params: dict) -> dict:
        r = self.session.get(self.search_url("", 0, ""), params=params, headers=self.headers(), timeout=60)
        if r.status_code in (401, 403):
            raise BlockedError(f"jsearch refused the API key (HTTP {r.status_code}): {r.text[:200]}")
        if r.status_code == 429:
            raise BlockedError("jsearch quota or rate limit reached (HTTP 429)")
        r.raise_for_status()
        return r.json()

    def search(self, query: str, location: str) -> Iterator[list[dict]]:
        """Batches of raw job dicts until the results end."""
        text = f"jobs in {location}" if is_all_jobs(query) else f"{query} jobs in {location}"
        params = {"query": text, "country": self.country, "date_posted": self.date_posted,
                  "num_pages": self.pages_per_call}
        page, cursor, pages_read = 1, None, 0
        while not self.max_pages or pages_read < self.max_pages:
            p = dict(params, **({"cursor": cursor} if cursor else {"page": page}))
            data = self.call(p).get("data")
            if isinstance(data, dict):  # search-v2 layout
                jobs, cursor = data.get("jobs") or [], data.get("cursor")
            else:
                jobs, cursor = data or [], None
            log.info("[jsearch] %r pages %d-%d: %d jobs", query, pages_read + 1, pages_read + self.pages_per_call, len(jobs))
            if not jobs:
                return
            yield jobs
            pages_read += self.pages_per_call
            if isinstance(data, dict) and not cursor:
                return  # v2 says there is nothing more
            if not isinstance(data, dict) and len(jobs) < self.pages_per_call * self.page_size:
                return  # a short answer is the last one
            page += self.pages_per_call
            time.sleep(self.delay)

    def scrape(self, query: str, location: str = "Egypt", max_jobs: int = 50,
               skip: Callable[[str], bool] | None = None,
               on_batch: Callable[[list[Job]], None] | None = None, batch_size: int = 25) -> list[Job]:
        if not self.api_key:
            raise RuntimeError("JSEARCH_API_KEY is not set; add it to .env to collect Indeed/Bayt jobs via JSearch")
        label = ALL_JOBS if is_all_jobs(query) else query.lower()
        jobs: list[Job] = []
        seen: set[str] = set()
        self.skipped = 0
        limit = max_jobs if max_jobs > 0 else float("inf")
        for batch in self.search(query, location):
            new = []
            for item in batch:
                job = to_job(item, label)
                if job is None or job.job_link in seen:
                    continue
                seen.add(job.job_link)
                # a fresh job is still saved: the API already paid for the full posting, and saving
                # it marks it as seen live today
                new.append(job)
                if len(jobs) + len(new) >= limit:
                    break
            jobs += new
            if on_batch is not None and new:
                on_batch(new)
            if len(jobs) >= limit:
                break
        return jobs



class _SessionFetcher:
    def __init__(self, session):
        self.session = session

    def get(self, url: str) -> str:
        return self.session.get(url, timeout=60).text

    def close(self) -> None:
        self.session.close()
