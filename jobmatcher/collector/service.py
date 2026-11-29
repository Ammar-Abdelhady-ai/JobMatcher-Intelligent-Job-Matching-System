"""Data-collection service: keeps the jobs database up to date, forever.

Each cycle:
  1. every site runs at the same time (one thread + one browser/HTTP session per site);
     queries within a site run one after another to stay polite to that site;
  2. new job links are fetched and inserted;
  3. links already in the database are skipped until they are older than REFRESH_HOURS, then
     re-fetched; the row is updated only if its content actually changed;
  4. each (site, query) run is recorded in the scrape_runs table.
Then it sleeps INTERVAL seconds and starts again. A site that blocks us is backed off
(skipped for 1, 2, 4 ... up to 8 cycles) instead of being hammered.

Run:  python -m jobmatcher collect            (settings from COLLECTOR_* env vars or flags)
Metrics: http://localhost:9100/metrics
"""

from __future__ import annotations

import contextvars
import logging
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta

from prometheus_client import Counter, Gauge, Histogram, start_http_server

from jobmatcher.core import db, telemetry
from jobmatcher.collector.scrapers import SCRAPERS, default_sites, make_scraper
from jobmatcher.collector.scrapers.base import BlockedError, StopRequested

log = logging.getLogger("jobmatcher.collector")

CYCLES = Counter("jobmatcher_collector_cycles_total", "Completed collection cycles")
CYCLE_SECONDS = Histogram("jobmatcher_collector_cycle_duration_seconds", "Duration of a full cycle",
                          buckets=(10, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200))
RUNS = Counter("jobmatcher_collector_runs_total", "Site/query runs by status", ["site", "status"])
JOBS = Counter("jobmatcher_collector_jobs_total", "Jobs processed", ["site", "result"])
LAST_SUCCESS = Gauge("jobmatcher_collector_last_success_timestamp_seconds", "Last successful run", ["site"])
BACKOFF = Gauge("jobmatcher_collector_site_backoff_cycles", "Cycles a blocked site is being skipped", ["site"])
DB_JOBS = Gauge("jobmatcher_collector_db_jobs", "Jobs in the database after the last cycle")


def _env_list(name: str, default: str, sep: str) -> list[str]:
    return [x.strip() for x in os.environ.get(name, default).split(sep) if x.strip()]


@dataclass
class Settings:
    # empty/unset = the default sites (the four job sites, plus jsearch when JSEARCH_API_KEY is set)
    sites: list[str] = field(default_factory=lambda: _env_list("COLLECTOR_SITES", "", ",") or default_sites())
    queries: list[str] = field(default_factory=lambda: _env_list(
        "COLLECTOR_QUERIES", "data science;data analysis;web development;backend;frontend;mobile app;devops;software engineer;software testing;ui ux design;all jobs", ";"))
    location: str = field(default_factory=lambda: os.environ.get("COLLECTOR_LOCATION", "Egypt"))
    max_jobs: int = field(default_factory=lambda: int(os.environ.get("COLLECTOR_MAX_JOBS", "0")))
    interval: float = field(default_factory=lambda: float(os.environ.get("COLLECTOR_INTERVAL_SECONDS", "1800")))
    refresh_hours: float = field(default_factory=lambda: float(os.environ.get("COLLECTOR_REFRESH_HOURS", "24")))
    # a job seen in search results counts as live without downloading it again; its full posting is
    # re-downloaded (to catch edits) only when the last download is older than this
    detail_refresh_days: float = field(default_factory=lambda: float(os.environ.get("COLLECTOR_DETAIL_REFRESH_DAYS", "7")))
    delay: float = field(default_factory=lambda: float(os.environ.get("COLLECTOR_DELAY", "1.0")))
    # stop a topic search at the first page with fewer matching titles than this share (0 = never)
    min_relevance: float = field(default_factory=lambda: float(os.environ.get("COLLECTOR_MIN_RELEVANCE", "0")))
    headless: bool = field(default_factory=lambda: os.environ.get("COLLECTOR_HEADLESS", "true").lower() == "true")
    max_backoff: int = 8

    # Per-site overrides: COLLECTOR_QUERIES_<SITE> and COLLECTOR_DELAY_<SITE>, e.g.
    # COLLECTOR_QUERIES_WUZZUF="all jobs" (its full listing already holds every topic) and
    # COLLECTOR_DELAY_WUZZUF=4 (a slower pace, so a long run does not trip the site's bot check).
    def queries_for(self, site: str) -> list[str]:
        return _env_list(f"COLLECTOR_QUERIES_{site.upper()}", "", ";") or self.queries

    def delay_for(self, site: str) -> float:
        return float(os.environ.get(f"COLLECTOR_DELAY_{site.upper()}", self.delay))

    def every_hours_for(self, site: str) -> float:
        """COLLECTOR_EVERY_HOURS_<SITE>: run that site at most this often (0 = every cycle).

        For paid sources (jsearch): every cycle would mean paying for the same jobs 48 times a day.
        """
        return float(os.environ.get(f"COLLECTOR_EVERY_HOURS_{site.upper()}", "0"))

    def validate(self) -> "Settings":
        unknown = set(self.sites) - set(SCRAPERS)
        if unknown:
            raise ValueError(f"unknown sites {sorted(unknown)}; choose from {sorted(SCRAPERS)}")
        if not self.queries:
            raise ValueError("no queries configured")
        return self


@dataclass
class RunResult:
    site: str
    query: str
    status: str  # ok | empty | blocked | error
    found: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    skipped: int = 0
    error: str | None = None


COMPLETE = -1  # search_progress value: the search has been read to the end at least once
KNOWN_PAGES_STOP = 3  # pages in a row already collected before a completed search stops early


def pass_mode(resume, site: str, query: str, progress: int, supports_recent: bool, refresh_hours: float) -> str:
    """How to read a search this round.

    full        first pass, or (sites with a posted-date filter) the daily full re-check
    recent      only postings from the last 24 hours, all of them (LinkedIn between full passes)
    known-stop  from page 1, stopping after pages that are all collected (sites without the filter)
    """
    if progress != COMPLETE:
        return "full"
    if not supports_recent:
        return "known-stop"
    last_full = resume.updated((site, query)) if hasattr(resume, "updated") else None
    if last_full is None or db.now() - last_full >= timedelta(hours=refresh_hours or 24):
        return "full"
    return "recent"


def run_site(engine, site: str, s: Settings, scraper_factory=make_scraper,
             resume: dict | None = None, stop: threading.Event | None = None) -> list[RunResult]:
    """All queries for one site, sequentially, with one browser/HTTP session.

    resume maps (site, query) -> the search page where a blocked search stopped; the next run
    continues from there instead of re-reading every page before it, so a long listing that a bot
    check interrupts every hour still gets read to the end over several runs. COMPLETE (-1) marks
    a search read to the end at least once: only those stop early at pages already collected,
    because the first pass of a search must reach its older, deeper jobs.
    """
    resume = {} if resume is None else resume
    results: list[RunResult] = []
    with telemetry.tracer.start_as_current_span("collector.site", attributes={"site": site}) as span:
        try:
            scraper = scraper_factory(site, headless=s.headless, delay=s.delay_for(site))
            scraper.min_page_relevance = s.min_relevance
        except Exception as exc:  # e.g. no Chrome available
            for q in s.queries_for(site):
                results.append(RunResult(site, q, "error", error=f"cannot start: {exc}"))
                db.record_run(engine, site, q, "error", 0, db.now(), f"cannot start: {exc}")
            span.set_attribute("status", "error")
            return results
        try:
            queries = s.queries_for(site)
            # start with a search that a bot check stopped last time, then the rest in order, so the
            # time the site allows goes to unread pages, not to re-checking finished searches
            stopped = [i for i, q in enumerate(queries) if resume.get((site, q), 0) > 0]
            if stopped:
                queries = queries[stopped[0]:] + queries[: stopped[0]]
            for query in queries:
                started = db.now()
                fresh = (db.links_checked_since(engine, started - timedelta(hours=s.refresh_hours), source=site)
                         if s.refresh_hours > 0 else set())
                # seen recently enough in full: no download, only "still live" (cuts requests ~7x)
                recent = (db.links_fetched_since(engine, started - timedelta(days=s.detail_refresh_days), source=site)
                          - fresh if s.detail_refresh_days > 0 and s.refresh_hours > 0 else set())
                seen_live: set[str] = set()

                def skip(link, fresh=fresh, recent=recent, seen_live=seen_live):
                    if link in fresh:
                        return True
                    if link in recent:
                        seen_live.add(link)
                        return True
                    return False

                r = RunResult(site, query, "ok")
                res = db.UpsertResult()

                def save(batch, res=res, seen_live=seen_live):  # called every few jobs, so long searches save as they go
                    res += db.upsert_jobs(engine, [j.to_row() for j in batch])
                    if seen_live:
                        db.touch_links(engine, seen_live)
                        seen_live.clear()

                progress = resume.get((site, query), 0)
                start_page = max(progress, 0)
                mode = pass_mode(resume, site, query, progress, getattr(scraper, "supports_recent", False),
                                 s.refresh_hours)
                if hasattr(scraper, "stop_after_known_pages"):
                    scraper.stop_after_known_pages = KNOWN_PAGES_STOP if mode == "known-stop" else 0
                if hasattr(scraper, "recent_only"):
                    scraper.recent_only = mode == "recent"
                if mode == "full":  # long first/full passes save their page as they go
                    scraper.on_page = lambda page, key=(site, query): resume.__setitem__(key, page)
                else:
                    scraper.on_page = None
                scraper.should_stop = stop.is_set if stop is not None else None
                if mode == "recent":
                    log.info("[%s] %r: reading the last 24 hours of postings", site, query)
                if start_page:
                    log.info("[%s] %r: resuming at search page %d", site, query, start_page)
                try:
                    try:
                        kwargs = {"start_page": start_page} if start_page else {}
                        jobs = scraper.scrape(query, location=s.location, max_jobs=s.max_jobs,
                                              skip=skip, on_batch=save, **kwargs)
                    finally:
                        if seen_live:
                            db.touch_links(engine, seen_live)
                            seen_live.clear()
                        r.inserted, r.updated, r.unchanged = res.inserted, res.updated, res.unchanged
                        r.skipped = getattr(scraper, "skipped", 0)
                    if mode != "recent":  # a full pass read to the end (a recent-only pass is not one)
                        resume[(site, query)] = COMPLETE
                    r.found = len(jobs)
                    if not jobs and not r.skipped:
                        r.status = "empty"
                except StopRequested:
                    r.status = "stopped"
                    if getattr(scraper, "last_page", 0) > start_page:
                        resume[(site, query)] = scraper.last_page
                except BlockedError as exc:
                    r.status, r.error = "blocked", str(exc)
                    resume[(site, query)] = getattr(scraper, "last_page", start_page)
                except Exception as exc:
                    log.exception("[%s] %r failed", site, query)
                    r.status, r.error = "error", f"{type(exc).__name__}: {exc}"
                    if getattr(scraper, "last_page", 0) > start_page:  # keep the progress for next time
                        resume[(site, query)] = scraper.last_page
                db.record_run(engine, site, query, r.status, r.found, started, r.error)
                results.append(r)
                log.info("[%s] %-20r %-7s new=%d updated=%d unchanged=%d skipped(fresh)=%d%s",
                         site, query, r.status, r.inserted, r.updated, r.unchanged, r.skipped,
                         f" error={r.error}" if r.error else "")
                if r.status == "blocked":
                    break  # the whole site is blocking us; stop for this cycle
                if r.status == "stopped" or (stop is not None and stop.is_set()):
                    log.info("[%s] stopping: progress saved, the next start continues from here", site)
                    break
        finally:
            try:
                scraper.fetcher.close()
            except Exception:
                pass
        span.set_attribute("status", ",".join(sorted({r.status for r in results})))
    return results


class Collector:
    def __init__(self, engine, settings: Settings, scraper_factory=make_scraper):
        self.engine = engine
        self.s = settings.validate()
        self.scraper_factory = scraper_factory
        self.stop_event = threading.Event()
        # kept in the database: a site resting after a block keeps resting after a restart
        self.backoff = db.SiteCounter(engine, "backoff")   # site -> rounds still to skip
        self.resume = db.SearchProgress(engine)   # (site, query) -> page where a blocked search stopped
        self.strikes = db.SiteCounter(engine, "strikes")   # site -> consecutive blocked rounds

    def _site_due(self, site: str) -> bool:
        """Whether the site runs this round (not backing off after a block, not run too recently)."""
        every = self.s.every_hours_for(site)
        last = db.last_round_finished(self.engine, site) if every > 0 else None
        due = False
        if self.backoff.get(site, 0) > 0:
            self.backoff[site] -= 1
            log.info("[%s] blocked recently; skipping this round (%d more)", site, self.backoff[site])
        elif last is not None and db.now() - last < timedelta(hours=every):
            log.info("[%s] last round finished at %s; runs every %gh, skipping this round", site, last, every)
        else:
            due = True
        BACKOFF.labels(site).set(self.backoff.get(site, 0))
        return due

    def _sites_this_cycle(self) -> list[str]:
        return [site for site in self.s.sites if self._site_due(site)]

    def _round_finished(self, site: str, results: list[RunResult]) -> None:
        """Remember the round for the site's schedule, unless a shutdown cut it off."""
        if self.stop_event.is_set() or any(r.status == "stopped" for r in results):
            return
        db.record_round_finished(self.engine, site)

    def _record(self, site: str, results: list[RunResult]) -> None:
        self._update_backoff(site, results)
        for r in results:
            RUNS.labels(r.site, r.status).inc()
            for name in ("inserted", "updated", "unchanged", "skipped"):
                JOBS.labels(r.site, name).inc(getattr(r, name))
            if r.status == "ok":
                LAST_SUCCESS.labels(r.site).set(time.time())

    def _update_backoff(self, site: str, results: list[RunResult]) -> None:
        if any(r.status == "blocked" for r in results):
            progressed = any(r.inserted or r.updated or r.skipped for r in results)  # moved through the listing
            # a site that let us collect for a while before its bot check (Wuzzuf: ~1 hour) rests one
            # round and goes on; only a site that blocks straight away is backed off ever longer
            self.strikes[site] = 1 if progressed else self.strikes.get(site, 0) + 1
            self.backoff[site] = min(2 ** (self.strikes[site] - 1), self.s.max_backoff)
        else:
            self.strikes[site] = 0
            self.backoff[site] = 0
        BACKOFF.labels(site).set(self.backoff[site])

    def run_cycle(self) -> list[RunResult]:
        start = time.perf_counter()
        sites = self._sites_this_cycle()
        results: list[RunResult] = []
        with telemetry.tracer.start_as_current_span("collector.cycle", attributes={"sites": ",".join(sites)}):
            if sites:
                with ThreadPoolExecutor(max_workers=len(sites), thread_name_prefix="site") as pool:
                    # copy the trace context into each thread so site spans nest under the cycle span
                    futures = {site: pool.submit(contextvars.copy_context().run, run_site,
                                                 self.engine, site, self.s, self.scraper_factory, self.resume,
                                                 self.stop_event)
                               for site in sites}
                    for site, fut in futures.items():
                        site_results = fut.result()
                        self._record(site, site_results)
                        self._round_finished(site, site_results)
                        results += site_results
        DB_JOBS.set(db.count_jobs(self.engine))
        CYCLES.inc()
        CYCLE_SECONDS.observe(time.perf_counter() - start)
        total = {k: sum(getattr(r, k) for r in results) for k in ("inserted", "updated", "unchanged", "skipped")}
        log.info("cycle done in %.0fs: %s; database has %d jobs",
                 time.perf_counter() - start, total, db.count_jobs(self.engine))
        return results

    def run_forever(self, max_cycles: int | None = None) -> None:
        n = 0
        while not self.stop_event.is_set():
            try:
                self.run_cycle()
            except Exception:  # a broken cycle (e.g. DB restart) must not kill the service
                log.exception("cycle failed; retrying after the interval")
            n += 1
            if max_cycles is not None and n >= max_cycles:
                break
            log.info("next cycle in %.0fs", self.s.interval)
            self.stop_event.wait(self.s.interval)

    def run_sites_independently(self) -> None:
        """The always-on mode: every site in its own loop, on its own clock.

        In run_cycle the sites run in parallel but the next cycle waits for the slowest one, so a
        site with a long run (Wuzzuf's full listing takes many hours at a gentle pace) kept every
        other site idle, and blocked sites were not retried meanwhile. Here each site runs, waits
        the interval, and runs again, whatever the other sites are doing.
        """
        threads = [threading.Thread(target=self._site_loop, args=(site,), name=f"site-{site}", daemon=True)
                   for site in self.s.sites]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def _site_loop(self, site: str, max_rounds: int | None = None) -> None:
        n = 0
        while not self.stop_event.is_set():
            try:
                if self._site_due(site):
                    start = time.perf_counter()
                    with telemetry.tracer.start_as_current_span("collector.round", attributes={"site": site}):
                        results = run_site(self.engine, site, self.s, self.scraper_factory, self.resume,
                                           self.stop_event)
                    self._record(site, results)
                    self._round_finished(site, results)
                    total = {k: sum(getattr(r, k) for r in results) for k in ("inserted", "updated", "unchanged", "skipped")}
                    DB_JOBS.set(db.count_jobs(self.engine))
                    CYCLES.inc()
                    CYCLE_SECONDS.observe(time.perf_counter() - start)
                    log.info("[%s] round done in %.0fs: %s; database has %d jobs",
                             site, time.perf_counter() - start, total, db.count_jobs(self.engine))
            except Exception:  # e.g. DB restart: keep the site's loop alive
                log.exception("[%s] round failed; retrying after the interval", site)
            n += 1
            if max_rounds is not None and n >= max_rounds:
                return
            self.stop_event.wait(self.s.interval)

    def stop(self, *_):
        log.info("stopping after the current step...")
        self.stop_event.set()


def serve(engine, settings: Settings, metrics_port: int, max_cycles: int | None = None) -> None:
    if metrics_port:
        start_http_server(metrics_port)
        log.info("collector metrics on :%d/metrics", metrics_port)
    c = Collector(engine, settings)
    signal.signal(signal.SIGTERM, c.stop)
    signal.signal(signal.SIGINT, c.stop)
    log.info("collector started: sites=%s queries=%s every %.0fs, refresh after %.0fh",
             c.s.sites, c.s.queries, c.s.interval, c.s.refresh_hours)
    for site in c.s.sites:
        if c.s.queries_for(site) != c.s.queries or c.s.delay_for(site) != c.s.delay:
            log.info("  %s: queries=%s delay=%.1fs", site, c.s.queries_for(site), c.s.delay_for(site))
    if max_cycles is None:
        c.run_sites_independently()
    else:
        c.run_forever(max_cycles)
