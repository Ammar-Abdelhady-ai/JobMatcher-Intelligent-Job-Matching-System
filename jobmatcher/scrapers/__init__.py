"""Site scrapers. Each turns HTML into Job records in the shared schema."""

from .base import BlockedError, BrowserFetcher, HttpFetcher, Job, Scraper
from .bayt import BaytScraper
from .indeed import IndeedScraper
from .linkedin import LinkedInScraper
from .wuzzuf import WuzzufScraper

SCRAPERS: dict[str, type[Scraper]] = {
    "linkedin": LinkedInScraper,
    "wuzzuf": WuzzufScraper,
    "bayt": BaytScraper,
    "indeed": IndeedScraper,
}


def make_scraper(site: str, headless: bool = False, delay: float = 1.0) -> Scraper:
    cls = SCRAPERS[site]
    fetcher = BrowserFetcher(headless=headless) if cls.needs_browser else HttpFetcher()
    return cls(fetcher, delay=delay)


__all__ = ["SCRAPERS", "make_scraper", "Job", "Scraper", "BlockedError", "HttpFetcher", "BrowserFetcher"]
