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
from jobmatcher.collector.scrapers import SCRAPERS, make_scraper
from jobmatcher.collector.scrapers.base import BlockedError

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
    sites: list[str] = field(default_factory=lambda: _env_list("COLLECTOR_SITES", ",".join(SCRAPERS), ","))
    queries: list[str] = field(default_factory=lambda: _env_list(
        "COLLECTOR_QUERIES", "data science;web development;mobile app", ";"))
    location: str = field(default_factory=lambda: os.environ.get("COLLECTOR_LOCATION", "Egypt"))
    max_jobs: int = field(default_factory=lambda: int(os.environ.get("COLLECTOR_MAX_JOBS", "100")))
    interval: float = field(default_factory=lambda: float(os.environ.get("COLLECTOR_INTERVAL_SECONDS", "1800")))
    refresh_hours: float = field(default_factory=lambda: float(os.environ.get("COLLECTOR_REFRESH_HOURS", "24")))
    delay: float = field(default_factory=lambda: float(os.environ.get("COLLECTOR_DELAY", "1.0")))
    headless: bool = field(default_factory=lambda: os.environ.get("COLLECTOR_HEADLESS", "true").lower() == "true")
    max_backoff: int = 8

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


def run_site(engine, site: str, s: Settings, scraper_factory=make_scraper) -> list[RunResult]:
    """All queries for one site, sequentially, with one browser/HTTP session."""
    results: list[RunResult] = []
    with telemetry.tracer.start_as_current_span("collector.site", attributes={"site": site}) as span:
        try:
            scraper = scraper_factory(site, headless=s.headless, delay=s.delay)
        except Exception as exc:  # e.g. no Chrome available
            for q in s.queries:
                results.append(RunResult(site, q, "error", error=f"cannot start: {exc}"))
                db.record_run(engine, site, q, "error", 0, db.now(), f"cannot start: {exc}")
            span.set_attribute("status", "error")
            return results
        try:
            for query in s.queries:
                started = db.now()
                fresh = (db.links_checked_since(engine, started - timedelta(hours=s.refresh_hours), source=site)
                         if s.refresh_hours > 0 else set())
                r = RunResult(site, query, "ok")
                try:
                    jobs = scraper.scrape(query, location=s.location, max_jobs=s.max_jobs, skip=fresh.__contains__)
                    r.skipped = getattr(scraper, "skipped", 0)
                    r.found = len(jobs)
                    res = db.upsert_jobs(engine, [j.to_row() for j in jobs])
                    r.inserted, r.updated, r.unchanged = res.inserted, res.updated, res.unchanged
                    if not jobs and not r.skipped:
                        r.status = "empty"
                except BlockedError as exc:
                    r.status, r.error = "blocked", str(exc)
                except Exception as exc:
                    log.exception("[%s] %r failed", site, query)
                    r.status, r.error = "error", f"{type(exc).__name__}: {exc}"
                db.record_run(engine, site, query, r.status, r.found, started, r.error)
                results.append(r)
                log.info("[%s] %-20r %-7s new=%d updated=%d unchanged=%d skipped(fresh)=%d%s",
                         site, query, r.status, r.inserted, r.updated, r.unchanged, r.skipped,
                         f" error={r.error}" if r.error else "")
                if r.status == "blocked":
                    break  # the whole site is blocking us; stop for this cycle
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
        self.backoff: dict[str, int] = {}   # site -> cycles still to skip
        self.strikes: dict[str, int] = {}   # site -> consecutive blocked cycles

    def _sites_this_cycle(self) -> list[str]:
        active = []
        for site in self.s.sites:
            if self.backoff.get(site, 0) > 0:
                self.backoff[site] -= 1
                log.info("[%s] blocked recently; skipping this cycle (%d more)", site, self.backoff[site])
            else:
                active.append(site)
            BACKOFF.labels(site).set(self.backoff.get(site, 0))
        return active

    def _update_backoff(self, site: str, results: list[RunResult]) -> None:
        if any(r.status == "blocked" for r in results):
            self.strikes[site] = self.strikes.get(site, 0) + 1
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
                                                 self.engine, site, self.s, self.scraper_factory)
                               for site in sites}
                    for site, fut in futures.items():
                        site_results = fut.result()
                        self._update_backoff(site, site_results)
                        results += site_results
        for r in results:
            RUNS.labels(r.site, r.status).inc()
            for name in ("inserted", "updated", "unchanged", "skipped"):
                JOBS.labels(r.site, name).inc(getattr(r, name))
            if r.status == "ok":
                LAST_SUCCESS.labels(r.site).set(time.time())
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
    c.run_forever(max_cycles)
