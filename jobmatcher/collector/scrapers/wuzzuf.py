"""Wuzzuf (wuzzuf.net). Protected by Cloudflare, so it needs a real browser window."""

from __future__ import annotations

import re
from urllib.parse import quote, urljoin

from .base import BlockedError, Job, Scraper, apply_job_posting, find_job_posting, is_blocked, soup_of, text_of

BASE = "https://wuzzuf.net"
JOB_HREF = re.compile(r"^(?:https://wuzzuf\.net)?/jobs/p/[^?#]+")


class WuzzufScraper(Scraper):
    source = "wuzzuf"
    needs_browser = True
    page_size = 15

    def search_url(self, query: str, page: int, location: str) -> str:
        # Wuzzuf is Egypt-only; `start` is the 0-based page number
        return f"{BASE}/search/jobs/?q={quote(query)}&start={page}"

    def parse_search(self, html: str) -> list[Job]:
        if is_blocked(html):
            raise BlockedError("wuzzuf served a bot check")
        jobs, seen = [], set()
        for a in soup_of(html).find_all("a", href=JOB_HREF):
            link = urljoin(BASE, JOB_HREF.match(a["href"]).group(0))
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
