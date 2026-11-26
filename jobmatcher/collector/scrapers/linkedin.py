"""LinkedIn via its public guest endpoints (no login, no browser needed)."""

from __future__ import annotations

import re
from urllib.parse import quote, urlsplit, urlunsplit

from .base import Job, Scraper, clean, soup_of, text_of

SEARCH = "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search?keywords={q}&location={loc}&start={start}"
POSTING = "https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{id}"
MIN_PROSE_CHARS = 200  # below this, the "prose" is only section headings


def _strip_query(url: str) -> str:
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.netloc, p.path, "", ""))


class LinkedInScraper(Scraper):
    source = "linkedin"
    page_size = 10
    max_results = 1000  # the guest search answers HTTP 400 from start=1000 on
    # results come in relevance order (sortBy is ignored), so new postings can sit on any page;
    # the posted-in-the-last-24-hours filter is how a routine re-check finds every new job
    supports_recent = True
    recent_only = False

    def search_url(self, query: str, page: int, location: str) -> str:
        url = SEARCH.format(q=quote(query), loc=quote(location), start=page * self.page_size)
        return url + "&f_TPR=r86400" if self.recent_only else url

    def parse_search(self, html: str) -> list[Job]:
        jobs = []
        for card in soup_of(html).select("div.base-search-card"):
            urn = card.get("data-entity-urn", "")
            m = re.search(r"(\d+)$", urn)
            link = card.select_one("a.base-card__full-link")
            if not (m and link):
                continue
            job = Job(
                job_link=_strip_query(link["href"]),
                job_title=text_of(card.select_one(".base-search-card__title")),
                company_name=text_of(card.select_one(".base-search-card__subtitle")),
                city_name=text_of(card.select_one(".job-search-card__location")),
            )
            job.extra["id"] = m.group(1)
            jobs.append(job)
        return jobs

    def job_url(self, job: Job) -> str:
        return POSTING.format(id=job.extra["id"])

    def parse_job(self, html: str, job: Job) -> Job:
        s = soup_of(html)
        job.job_title = text_of(s.select_one(".top-card-layout__title, .topcard__title")) or job.job_title
        job.company_name = text_of(s.select_one(".topcard__org-name-link")) or job.company_name
        loc = s.select_one("span.topcard__flavor.topcard__flavor--bullet")
        if loc and not job.city_name:
            job.city_name = text_of(loc)

        body = s.select_one(".show-more-less-html__markup")
        if body is None:
            raise ValueError("no description block")
        # Bullet lists are usually responsibilities/requirements; keep prose as description.
        full_text = text_of(body)
        bullets = [text_of(li) for li in body.find_all("li")]
        for ul in body.find_all(["ul", "ol"]):
            ul.decompose()
        prose = text_of(body)
        # Postings written only as bullet lists leave just the headings as prose
        # ("Key Duties & Responsibilities Requirements"): then the full text is the description.
        job.job_description = prose if len(prose) >= MIN_PROSE_CHARS else full_text
        job.job_requirements = clean(" ; ".join(b for b in bullets if b))

        for item in s.select(".description__job-criteria-item"):
            key = text_of(item.select_one(".description__job-criteria-subheader")).lower()
            val = text_of(item.select_one(".description__job-criteria-text"))
            if key == "employment type":
                job.job_type = val
            elif key:
                job.extra[key] = val
        return job
