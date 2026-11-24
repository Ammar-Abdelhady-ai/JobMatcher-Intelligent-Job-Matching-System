import threading
import time

import pytest

from jobmatcher.core import db
from jobmatcher.collector.service import Collector, Settings
from jobmatcher.collector.scrapers.base import BlockedError, Job


class Site:
    """A fake job site whose listings can be changed between cycles."""

    def __init__(self, name, n=3, block=False, delay=0.0):
        self.name, self.block, self.delay = name, block, delay
        self.listings = {f"https://{name}/{i}": f"desc {i}" for i in range(n)}
        self.fetched: list[str] = []
        self.active_threads: set[str] = set()


class FakeScraper:
    def __init__(self, site: Site, concurrency: dict):
        self.site, self.concurrency = site, concurrency
        self.fetcher = type("F", (), {"close": lambda self: None})()
        self.skipped = 0

    def scrape(self, query, location, max_jobs, skip=None):
        c = self.concurrency
        with c["lock"]:
            c["now"] += 1
            c["max"] = max(c["max"], c["now"])
        try:
            time.sleep(self.site.delay)
            if self.site.block:
                raise BlockedError("captcha")
            self.skipped, out = 0, []
            for link, desc in list(self.site.listings.items())[:max_jobs]:
                if skip and skip(link):
                    self.skipped += 1
                    continue
                self.site.fetched.append(link)
                out.append(Job(job_link=link, job_title="Engineer", job_description=desc,
                               label=query, source=self.site.name))
            return out
        finally:
            with c["lock"]:
                c["now"] -= 1


@pytest.fixture
def make_collector(engine):
    def factory(sites, **kw):
        conc = {"lock": threading.Lock(), "now": 0, "max": 0}
        by_name = {s.name: s for s in sites}
        settings = Settings(sites=list(by_name), queries=kw.pop("queries", ["data science"]),
                            max_jobs=50, interval=0, refresh_hours=kw.pop("refresh_hours", 24),
                            delay=0, headless=True)
        settings.validate = lambda: settings  # fake site names
        c = Collector(engine, settings, scraper_factory=lambda name, **_: FakeScraper(by_name[name], conc))
        c.concurrency = conc
        return c

    return factory


def test_sites_run_in_parallel(make_collector):
    sites = [Site(n, delay=0.3) for n in ("a", "b", "c")]
    c = make_collector(sites)
    t = time.perf_counter()
    c.run_cycle()
    assert c.concurrency["max"] == 3  # all three sites scraping at the same time
    assert time.perf_counter() - t < 0.8  # not 3 x 0.3s sequentially


def test_first_cycle_inserts_next_cycle_only_new(make_collector, engine):
    site = Site("a", n=3)
    c = make_collector([site])
    r = c.run_cycle()[0]
    assert (r.status, r.inserted, r.skipped) == ("ok", 3, 0)

    site.listings["https://a/new"] = "fresh posting"
    site.fetched.clear()
    r = c.run_cycle()[0]
    assert site.fetched == ["https://a/new"]  # known jobs not re-downloaded
    assert (r.inserted, r.updated, r.skipped) == (1, 0, 3)
    assert db.count_jobs(engine) == 4


def test_changed_jobs_are_updated_after_refresh_window(make_collector, engine):
    site = Site("a", n=2)
    c = make_collector([site], refresh_hours=0)  # 0 = always re-check
    c.run_cycle()
    site.listings["https://a/0"] = "edited description"
    r = c.run_cycle()[0]
    assert (r.inserted, r.updated, r.unchanged) == (0, 1, 1)
    df = db.load_jobs(engine)
    assert df.loc[df.job_link == "https://a/0", "job_description"].item() == "edited description"


def test_blocked_site_does_not_stop_others_and_backs_off(make_collector, engine):
    good, bad = Site("good"), Site("bad", block=True)
    c = make_collector([good, bad], queries=["q1", "q2"])
    results = c.run_cycle()
    by = {(r.site, r.query): r.status for r in results}
    assert by[("good", "q1")] == "ok" and by[("good", "q2")] == "ok"
    assert by == {("good", "q1"): "ok", ("good", "q2"): "ok", ("bad", "q1"): "blocked"}  # stops after block
    assert c.backoff["bad"] == 1

    sites_run = lambda res: {r.site for r in res}
    assert sites_run(c.run_cycle()) == {"good"}  # bad skipped 1 cycle
    assert sites_run(c.run_cycle()) == {"good", "bad"}  # retried, blocked again
    assert c.backoff["bad"] == 2  # exponential backoff
    bad.block = False
    c.run_cycle(); c.run_cycle()
    assert sites_run(c.run_cycle()) == {"good", "bad"}
    assert c.backoff["bad"] == 0  # recovered


def test_scraper_crash_is_recorded_not_fatal(make_collector, engine):
    site = Site("a")
    c = make_collector([site])
    c.scraper_factory = lambda name, **_: (_ for _ in ()).throw(RuntimeError("chrome missing"))
    r = c.run_cycle()[0]
    assert r.status == "error" and "chrome missing" in r.error
    assert db.last_runs(engine)[0]["status"] == "error"


def test_run_forever_stops_on_signal(make_collector):
    c = make_collector([Site("a")])
    c.s.interval = 10
    t = threading.Thread(target=c.run_forever)
    t.start()
    time.sleep(0.3)
    c.stop()
    t.join(timeout=2)
    assert not t.is_alive()


def test_cycle_failure_keeps_service_alive(make_collector, monkeypatch):
    c = make_collector([Site("a")])
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise RuntimeError("db down")

    monkeypatch.setattr(c, "run_cycle", boom)
    c.run_forever(max_cycles=3)
    assert calls["n"] == 3


def test_metrics_recorded(make_collector):
    from prometheus_client import REGISTRY

    before = REGISTRY.get_sample_value("jobmatcher_collector_jobs_total", {"site": "m", "result": "inserted"}) or 0
    make_collector([Site("m", n=2)]).run_cycle()
    after = REGISTRY.get_sample_value("jobmatcher_collector_jobs_total", {"site": "m", "result": "inserted"})
    assert after - before == 2
    assert REGISTRY.get_sample_value("jobmatcher_collector_runs_total", {"site": "m", "status": "ok"}) >= 1


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("COLLECTOR_SITES", "linkedin, wuzzuf")
    monkeypatch.setenv("COLLECTOR_QUERIES", "data science; devops")
    monkeypatch.setenv("COLLECTOR_INTERVAL_SECONDS", "600")
    s = Settings().validate()
    assert s.sites == ["linkedin", "wuzzuf"] and s.queries == ["data science", "devops"] and s.interval == 600
    monkeypatch.setenv("COLLECTOR_SITES", "monster")
    with pytest.raises(ValueError):
        Settings().validate()
