"""Indeed Egypt (eg.indeed.com). Has the strongest bot protection of the four sites; it often
shows a check that needs a person, in which case this scraper reports the site as blocked."""

from __future__ import annotations

import re
from urllib.parse import quote

from .base import (BlockedError, Job, Scraper, apply_job_posting, find_job_posting, is_blocked,
                   soup_of, text_of)

BASE = "https://eg.indeed.com"
JK = re.compile(r"[?&]jk=([0-9a-f]{16})")


class IndeedScraper(Scraper):
    source = "indeed"
    needs_browser = True
    page_size = 10

    def search_url(self, query: str, page: int, location: str) -> str:
        # The old notebook used an undefined name `searsh` for 4-word queries.
        return f"{BASE}/jobs?q={quote(query)}&start={page * self.page_size}"

    def parse_search(self, html: str) -> list[Job]:
        if is_blocked(html):
            raise BlockedError("indeed served a bot check")
        soup = soup_of(html)
        jobs, seen = [], set()
        for node in soup.select("[data-jk]"):
            jk = node["data-jk"]
            if jk in seen:
                continue
            seen.add(jk)
            jobs.append(Job(job_link=f"{BASE}/viewjob?jk={jk}", job_title=text_of(node.select_one("span[title]") or node)))
        for a in soup.find_all("a", href=JK):
            jk = JK.search(a["href"]).group(1)
            if jk not in seen:
                seen.add(jk)
                jobs.append(Job(job_link=f"{BASE}/viewjob?jk={jk}", job_title=text_of(a)))
        return jobs

    def parse_job(self, html: str, job: Job) -> Job:
        jp = find_job_posting(html)
        if jp is not None:
            return apply_job_posting(jp, job)
        # fallback: the visible description block
        soup = soup_of(html)
        desc = soup.select_one("#jobDescriptionText")
        if desc is None:
            raise ValueError("no job description on page")
        job.job_title = text_of(soup.select_one("h1")) or job.job_title
        job.job_description = text_of(desc)
        return job
