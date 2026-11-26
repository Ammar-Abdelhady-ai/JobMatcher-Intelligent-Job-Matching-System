"""Bayt (bayt.com). Protected by Cloudflare, so it needs a real browser window."""

from __future__ import annotations

import re
from urllib.parse import urljoin

from .base import BlockedError, Job, Scraper, apply_job_posting, find_job_posting, is_blocked, soup_of, text_of

BASE = "https://www.bayt.com"
# job pages look like /en/egypt/jobs/senior-data-scientist-5123456/
JOB_HREF = re.compile(r"^(?:https://www\.bayt\.com)?/en/[a-z-]+/jobs/[a-z0-9-]+-\d{5,}/?")


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


class BaytScraper(Scraper):
    source = "bayt"
    needs_browser = True
    page_size = 20

    def search_url(self, query: str, page: int, location: str) -> str:
        # The old notebook built this per word-count and had a "hhttps" typo for 3-word queries.
        topic = f"{slug(query)}-jobs/" if query else ""  # empty query: every job in the country
        return f"{BASE}/en/{slug(location)}/jobs/{topic}?page={page + 1}"

    def parse_search(self, html: str) -> list[Job]:
        if is_blocked(html):
            raise BlockedError("bayt served a bot check")
        jobs, seen = [], set()
        for a in soup_of(html).find_all("a", href=JOB_HREF):
            link = urljoin(BASE, JOB_HREF.match(a["href"]).group(0))
            if not link.endswith("/"):
                link += "/"
            if link in seen:
                continue
            seen.add(link)
            jobs.append(Job(job_link=link, job_title=text_of(a)))
        return jobs

    def parse_job(self, html: str, job: Job) -> Job:
        jp = find_job_posting(html)
        if jp is None:
            raise ValueError("no JobPosting data on page")
        return apply_job_posting(jp, job)
