"""Site scrapers. Each turns HTML into Job records in the shared schema."""

from .base import BlockedError, BrowserFetcher, HttpFetcher, Job, Scraper
from .bayt import BaytScraper
from .indeed import IndeedScraper
from .jsearch import JSearchScraper
from .linkedin import LinkedInScraper
from .wuzzuf import WuzzufScraper

SCRAPERS: dict[str, type[Scraper]] = {
    "linkedin": LinkedInScraper,
    "wuzzuf": WuzzufScraper,
    "bayt": BaytScraper,
    "indeed": IndeedScraper,
    "jsearch": JSearchScraper,  # licensed API for Indeed/Bayt jobs; on only with JSEARCH_API_KEY
}

# collected by default; jsearch joins when its API key is configured
SCRAPED_SITES = ["linkedin", "wuzzuf", "bayt", "indeed"]


def default_sites() -> list[str]:
    import os

    return SCRAPED_SITES + (["jsearch"] if os.environ.get("JSEARCH_API_KEY") else [])


def make_scraper(site: str, headless: bool = True, delay: float = 1.0) -> Scraper:
    cls = SCRAPERS[site]
    if cls is JSearchScraper:
        return cls(None, delay=delay)
    fetcher = BrowserFetcher(headless=headless) if cls.needs_browser else HttpFetcher()
    return cls(fetcher, delay=delay)


__all__ = ["SCRAPERS", "default_sites", "make_scraper", "Job", "Scraper", "BlockedError", "HttpFetcher", "BrowserFetcher"]
