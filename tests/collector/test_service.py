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

    def scrape(self, query, location, max_jobs, skip=None, on_batch=None):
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
            if on_batch and out:
                on_batch(out)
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


def test_per_site_queries_and_delay(monkeypatch):
    from jobmatcher.collector.service import Settings
    monkeypatch.setenv("COLLECTOR_QUERIES", "data science;backend")
    monkeypatch.setenv("COLLECTOR_QUERIES_WUZZUF", "all jobs")
    monkeypatch.setenv("COLLECTOR_DELAY", "1")
    monkeypatch.setenv("COLLECTOR_DELAY_WUZZUF", "4")
    s = Settings()
    assert s.queries_for("wuzzuf") == ["all jobs"] and s.delay_for("wuzzuf") == 4.0
    assert s.queries_for("linkedin") == ["data science", "backend"] and s.delay_for("linkedin") == 1.0


def test_a_slow_site_does_not_hold_back_the_others(make_collector):
    """Independent loops: the fast site keeps running rounds while the slow one is still busy."""
    c = make_collector([Site("fast"), Site("slow", delay=1.0)])
    c.s.interval = 0.05
    t = threading.Thread(target=c.run_sites_independently, daemon=True)
    t.start()
    time.sleep(0.8)
    c.stop()
    t.join(timeout=3)
    assert not t.is_alive()
    from jobmatcher.core import db
    from sqlalchemy import select, func
    with c.engine.connect() as conn:
        runs = dict(conn.execute(select(db.scrape_runs.c.site, func.count()).group_by(db.scrape_runs.c.site)).all())
    assert runs["fast"] >= 3 and runs.get("slow", 0) <= 1


def test_site_loop_survives_a_failing_round(make_collector, monkeypatch):
    c = make_collector([Site("a")])
    c.s.interval = 0
    calls = {"n": 0}

    def boom(site):
        calls["n"] += 1
        raise RuntimeError("db down")

    monkeypatch.setattr(c, "_site_due", boom)
    c._site_loop("a", max_rounds=3)
    assert calls["n"] == 3


def test_blocked_search_resumes_where_it_stopped(engine):
    from jobmatcher.collector.scrapers.base import BlockedError, Job, Scraper
    from jobmatcher.collector.service import Settings, run_site

    class Paged(Scraper):
        source = "p"
        blocked_at = 2

        def search_url(self, q, page, loc):
            return f"s/{page}"

        def parse_search(self, html):
            return [Job(job_link=l, job_title=l) for l in html.split(",") if l]

        def parse_job(self, html, job):
            return job

    class F:
        calls = []

        def get(self, url):
            self.calls.append(url)
            page = int(url.split("/")[1]) if url.startswith("s/") else None
            if page is not None and page == Paged.blocked_at:
                raise BlockedError("bot check")
            return {0: "a", 1: "b", 2: "c", 3: ""}.get(page, url) if page is not None else url

        def close(self):
            pass

    fetcher = F()
    resume = {}
    s = Settings(sites=["linkedin"], queries=["all jobs"], refresh_hours=0, delay=0)
    factory = lambda site, headless, delay: Paged(fetcher, delay=0)
    r = run_site(engine, "linkedin", s, factory, resume)[0]
    assert r.status == "blocked" and r.inserted == 2 and resume == {("linkedin", "all jobs"): 2}
    Paged.blocked_at = None  # the site lets us in again
    fetcher.calls.clear()
    r = run_site(engine, "linkedin", s, factory, resume)[0]
    assert r.status == "ok" and r.inserted == 1 and fetcher.calls[0] == "s/2"  # continued at page 3
    assert resume == {("linkedin", "all jobs"): -1}  # read to the end: marked complete


def test_blocked_round_with_progress_rests_one_round_only(make_collector):
    from jobmatcher.collector.service import RunResult
    c = make_collector([Site("w")])
    for _ in range(4):  # blocked every round, but each round collected jobs first
        c._update_backoff("w", [RunResult("w", "q", "blocked", inserted=100)])
    assert c.backoff["w"] == 1
    c._update_backoff("w", [RunResult("w", "q", "blocked", skipped=300)])  # read known pages: progress too
    assert c.backoff["w"] == 1
    for _ in range(3):  # blocked straight away: back off longer and longer
        c._update_backoff("w", [RunResult("w", "q", "blocked")])
    assert c.backoff["w"] == 8  # 2, 4, 8 rounds


def test_round_starts_with_the_search_a_block_stopped(engine):
    from jobmatcher.collector.service import Settings, run_site

    order = []

    class S:
        skipped = 0
        min_page_relevance = 0

        class fetcher:
            @staticmethod
            def close():
                pass

        def scrape(self, query, location, max_jobs, skip=None, on_batch=None, start_page=0):
            order.append((query, start_page))
            return []

    resume = {("linkedin", "c"): 4}
    s = Settings(sites=["linkedin"], queries=["a", "b", "c", "d"], refresh_hours=0)
    run_site(engine, "linkedin", s, lambda site, headless, delay: S(), resume)
    assert order == [("c", 4), ("d", 0), ("a", 0), ("b", 0)]


def test_first_pass_of_a_search_reads_past_known_pages_later_passes_stop_early(engine):
    from jobmatcher.collector.service import COMPLETE, Settings, run_site
    seen_limits = []

    class S:
        skipped = 0
        min_page_relevance = 0
        stop_after_known_pages = 3

        class fetcher:
            @staticmethod
            def close():
                pass

        def scrape(self, query, location, max_jobs, skip=None, on_batch=None, start_page=0):
            seen_limits.append(self.stop_after_known_pages)
            return []

    resume = {}
    s = Settings(sites=["linkedin"], queries=["sales"], refresh_hours=0)
    run_site(engine, "linkedin", s, lambda site, headless, delay: S(), resume)
    assert resume == {("linkedin", "sales"): COMPLETE}
    run_site(engine, "linkedin", s, lambda site, headless, delay: S(), resume)
    assert seen_limits == [0, 3]  # first pass: no early stop; afterwards: stop after 3 known pages


def test_pass_modes(engine):
    from datetime import timedelta
    from jobmatcher.collector.service import COMPLETE, pass_mode
    from jobmatcher.core import db
    p = db.SearchProgress(engine)
    assert pass_mode(p, "linkedin", "q", 0, True, 24) == "full"            # never read to the end
    assert pass_mode(p, "wuzzuf", "q", COMPLETE, False, 24) == "known-stop"
    p[("linkedin", "q")] = COMPLETE                                          # full pass just finished
    assert pass_mode(p, "linkedin", "q", COMPLETE, True, 24) == "recent"
    with engine.begin() as conn:                                             # a day later
        conn.execute(db.search_progress.update().values(updated_at=db.now() - timedelta(hours=25)))
    assert pass_mode(p, "linkedin", "q", COMPLETE, True, 24) == "full"


def test_linkedin_recent_only_url():
    from jobmatcher.collector.scrapers.linkedin import LinkedInScraper
    s = LinkedInScraper(None)
    assert "f_TPR" not in s.search_url("x", 0, "Egypt")
    s.recent_only = True
    assert s.search_url("x", 1, "Egypt").endswith("&start=10&f_TPR=r86400")


def test_search_that_errors_midway_keeps_its_position(engine):
    from jobmatcher.collector.service import Settings, run_site

    class S:
        skipped = 0
        min_page_relevance = 0
        last_page = 0

        class fetcher:
            @staticmethod
            def close():
                pass

        def scrape(self, query, location, max_jobs, skip=None, on_batch=None, start_page=0):
            self.last_page = 47
            raise TimeoutError("renderer timed out")

    resume = {}
    r = run_site(engine, "linkedin", Settings(sites=["linkedin"], queries=["sales"], refresh_hours=0),
                 lambda site, headless, delay: S(), resume)[0]
    assert r.status == "error" and resume == {("linkedin", "sales"): 47}


def test_first_pass_saves_its_page_as_it_goes_and_stops_cleanly(engine):
    """A shutdown in the middle of a long search: the jobs so far are saved, and the next start
    continues at the page it reached, not at page 1."""
    import threading
    from jobmatcher.collector.scrapers.base import Job, Scraper
    from jobmatcher.collector.service import Settings, run_site
    from jobmatcher.core import db

    stop = threading.Event()

    class Paged(Scraper):
        source = "p"

        def search_url(self, q, page, loc):
            return f"s/{page}"

        def parse_search(self, html):
            return [Job(job_link=l, job_title=l) for l in html.split(",") if l]

        def parse_job(self, html, job):
            if job.job_link == "j5":
                stop.set()  # the service is asked to stop while fetching page 5's job
            return job

    class F:
        calls = []

        def get(self, url):
            self.calls.append(url)
            return f"j{url.split('/')[1]}" if url.startswith("s/") else url

        def close(self):
            pass

    fetcher = F()
    resume = db.SearchProgress(engine)
    s = Settings(sites=["linkedin"], queries=["all jobs", "other"], refresh_hours=0, delay=0)
    factory = lambda site, headless, delay: Paged(fetcher, delay=0)
    r = run_site(engine, "linkedin", s, factory, resume, stop)
    assert [x.status for x in r] == ["stopped"]          # stopped cleanly, "other" not started
    assert db.count_jobs(engine) == 6                    # j0..j5 were saved
    assert resume.get(("linkedin", "all jobs")) == 5     # position kept in the database
    stop.clear()
    fetcher.calls.clear()
    run_site(engine, "linkedin", s, lambda site, headless, delay: Paged(fetcher, delay=0), resume, stop)
    assert fetcher.calls[0] == "s/5"                     # continued where it stopped


def test_a_resting_site_keeps_resting_after_a_restart(make_collector, engine):
    from jobmatcher.collector.service import Collector, RunResult
    c = make_collector([Site("w")])
    for _ in range(3):
        c._update_backoff("w", [RunResult("w", "q", "blocked")])   # rest 4 rounds
    restarted = Collector(engine, c.s, scraper_factory=c.scraper_factory)
    assert restarted.backoff["w"] == 4 and restarted.strikes["w"] == 3
    assert restarted._site_due("w") is False and restarted.backoff["w"] == 3


def test_a_round_cut_off_by_shutdown_does_not_count_for_the_schedule(make_collector, engine, monkeypatch):
    """LinkedIn runs at most hourly. If a reboot cuts its round short, the next start must carry
    on at once rather than wait for the next hourly slot."""
    from jobmatcher.collector.service import RunResult
    from jobmatcher.core import db
    monkeypatch.setenv("COLLECTOR_EVERY_HOURS_W", "1")
    c = make_collector([Site("w")])
    c._round_finished("w", [RunResult("w", "q1", "ok"), RunResult("w", "q2", "stopped")])
    assert db.last_round_finished(engine, "w") is None and c._site_due("w")
    c._round_finished("w", [RunResult("w", "q1", "ok")])
    assert db.last_round_finished(engine, "w") is not None and not c._site_due("w")


def test_jobs_in_search_results_stay_live_without_downloading_them_again(engine):
    """Re-downloading every known job each day got LinkedIn to rate-limit us. A job seen in the
    search results is live: it is marked so, and its full posting is downloaded again only when the
    last download is older than COLLECTOR_DETAIL_REFRESH_DAYS."""
    from datetime import timedelta
    from sqlalchemy import select, update as sa_update
    from jobmatcher.collector.scrapers.base import Job, Scraper
    from jobmatcher.collector.service import Settings, run_site
    from jobmatcher.core import db

    fetched = []

    class S(Scraper):
        source = "p"

        def search_url(self, q, page, loc):
            return f"s/{page}"

        def parse_search(self, html):
            return [Job(job_link=l, job_title=l) for l in html.split(",") if l]

        def parse_job(self, html, job):
            fetched.append(job.job_link)
            return job

    class F:
        def get(self, url):
            return {"s/0": "https://x/recent,https://x/old", "s/1": ""}.get(url, url)

        def close(self):
            pass

    db.upsert_jobs(engine, [{"job_link": l, "job_title": "t", "source": "linkedin"} for l in ("https://x/recent", "https://x/old")])
    two_days, ten_days = db.now() - timedelta(days=2), db.now() - timedelta(days=10)
    with engine.begin() as conn:  # both last seen 2 days ago; "old" was last downloaded 10 days ago
        conn.execute(sa_update(db.jobs).values(checked_at=two_days, fetched_at=two_days))
        conn.execute(sa_update(db.jobs).where(db.jobs.c.job_link == "https://x/old").values(fetched_at=ten_days))
    s = Settings(sites=["linkedin"], queries=["all jobs"], refresh_hours=24, delay=0)
    run_site(engine, "linkedin", s, lambda site, headless, delay: S(F(), delay=0))
    assert fetched == ["https://x/old"]                       # only the stale one downloaded
    with engine.connect() as conn:
        checked = dict(conn.execute(select(db.jobs.c.job_link, db.jobs.c.checked_at)).all())
    assert all(t > two_days for t in checked.values())       # both marked live now


def test_database_upgrade_adds_fetched_at(engine):
    from sqlalchemy import inspect, text
    from jobmatcher.core import db
    db.upsert_jobs(engine, [{"job_link": "https://x/1", "job_title": "t"}])
    with engine.begin() as conn:  # a database from before the column existed
        conn.execute(text("ALTER TABLE jobs DROP COLUMN fetched_at"))
    db.init_db(engine)
    assert "fetched_at" in {c["name"] for c in inspect(engine).get_columns("jobs")}
    with engine.connect() as conn:
        assert conn.execute(text("SELECT fetched_at IS NOT NULL FROM jobs")).scalar() == 1
