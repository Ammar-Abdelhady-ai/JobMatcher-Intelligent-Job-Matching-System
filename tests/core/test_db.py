import pandas as pd
import pytest

from jobmatcher import JOB_COLUMNS
from jobmatcher.core import db
from jobmatcher.cli import main


def test_init_is_idempotent(engine):
    db.init_db(engine)
    db.init_db(engine)
    assert db.count_jobs(engine) == 0


def test_upsert_inserts_then_updates(engine, jobs_df):
    r = db.upsert_jobs(engine, jobs_df.to_dict(orient="records"))
    assert (r.inserted, r.updated, r.unchanged) == (4, 0, 0)
    assert db.count_jobs(engine) == 4
    changed = jobs_df.iloc[[0]].assign(job_title="Senior ML Engineer")
    r = db.upsert_jobs(engine, changed.to_dict(orient="records"))
    assert (r.inserted, r.updated, r.unchanged) == (0, 1, 0)
    df = db.load_jobs(engine)
    assert len(df) == 4  # updated in place, not duplicated
    assert df.loc[df.job_link == "https://x/1", "job_title"].item() == "Senior ML Engineer"


def test_load_returns_schema_without_nulls(engine, jobs_df):
    db.upsert_jobs(engine, jobs_df.to_dict(orient="records"))
    df = db.load_jobs(engine)
    assert list(df.columns) == JOB_COLUMNS
    assert not df.isna().any().any()  # NaN/None stored as ''
    assert list(df.job_link) == list(jobs_df.job_link)  # insertion order kept


def test_upsert_skips_invalid_and_dedupes_input(engine):
    rows = [
        {"job_link": "https://a", "job_title": "First"},
        {"job_link": "https://a", "job_title": "Second"},  # same link in one batch -> last wins
        {"job_link": "", "job_title": "No link"},
        {"job_link": "https://b", "job_title": None},
    ]
    assert db.upsert_jobs(engine, rows).inserted == 1
    assert db.load_jobs(engine).job_title.tolist() == ["Second"]


def test_unchanged_jobs_only_bump_checked_at(engine, jobs_df, monkeypatch):
    from datetime import datetime

    from sqlalchemy import select

    rows = jobs_df.to_dict(orient="records")
    monkeypatch.setattr(db, "now", lambda: datetime(2026, 1, 1))
    db.upsert_jobs(engine, rows)
    v1 = db.data_version(engine)
    monkeypatch.setattr(db, "now", lambda: datetime(2026, 1, 2))
    r = db.upsert_jobs(engine, rows)
    assert (r.inserted, r.updated, r.unchanged) == (0, 0, 4)
    assert db.data_version(engine) == v1  # nothing changed -> API does not reload
    with engine.connect() as c:
        row = c.execute(select(db.jobs).where(db.jobs.c.job_link == "https://x/1")).mappings().one()
    assert row["updated_at"] == datetime(2026, 1, 1) and row["checked_at"] == datetime(2026, 1, 2)
    assert db.links_checked_since(engine, datetime(2026, 1, 2), source="linkedin") == {"https://x/1"}
    assert db.links_checked_since(engine, datetime(2026, 1, 3)) == set()
    monkeypatch.setattr(db, "now", lambda: datetime(2026, 1, 3))
    db.upsert_jobs(engine, [dict(rows[1], job_description="new text")])
    assert db.data_version(engine) == (4, datetime(2026, 1, 3))  # a real change -> new version


def test_long_values_are_truncated(engine):
    db.upsert_jobs(engine, [{"job_link": "https://a", "job_title": "x" * 1000, "job_description": "d" * 100_000}])
    row = db.load_jobs(engine).iloc[0]
    assert len(row.job_title) == db.LIMITS["job_title"]
    assert len(row.job_description) == 100_000  # long text columns are not cut


def test_counts_and_runs(engine, jobs_df):
    db.upsert_jobs(engine, jobs_df.to_dict(orient="records"))
    assert ("linkedin", "data science", 1) in db.job_counts(engine)
    t = db.now()
    db.record_run(engine, "linkedin", "data science", "ok", 10, t)
    db.record_run(engine, "linkedin", "web development", "blocked", 0, t, "captcha")
    db.record_run(engine, "wuzzuf", "data science", "error", 0, t, "x" * 5000)
    runs = {r["site"]: r for r in db.last_runs(engine)}
    assert runs["linkedin"]["status"] == "blocked"  # latest run per site
    assert len(runs["wuzzuf"]["error"]) == 2000


def test_cli_import_and_export(tmp_path, jobs_df):
    url = f"sqlite:///{tmp_path / 'cli.db'}"
    csv = tmp_path / "jobs.csv"
    jobs_df.to_csv(csv, index=False)
    assert main(["--database-url", url, "import", str(csv)]) == 0
    assert main(["--database-url", url, "import", "--if-empty", str(csv)]) == 0  # no-op
    out = tmp_path / "out.csv"
    assert main(["--database-url", url, "export", "--out", str(out)]) == 0
    assert len(pd.read_csv(out)) == 4
    assert main(["--database-url", url, "stats"]) == 0


def test_cli_import_legacy_dataset(tmp_path, legacy_jobs_df):
    from jobmatcher.core import config
    url = f"sqlite:///{tmp_path / 'legacy.db'}"
    assert main(["--database-url", url, "import", str(config.LEGACY_DIR)]) == 0
    assert db.count_jobs(db.get_engine(url)) == len(legacy_jobs_df)


class FakeScraper:
    """Pretends each site lists the same 3 jobs; 'bayt' always blocks."""

    def __init__(self, site, fetched):
        self.site, self.fetched = site, fetched
        self.fetcher = type("F", (), {"close": lambda self: None})()

    def scrape(self, query, location, max_jobs, skip=None):
        from jobmatcher.collector.scrapers.base import BlockedError, Job

        if self.site == "bayt":
            raise BlockedError("bot check")
        self.skipped, out = 0, []
        for i in range(3):
            link = f"https://{self.site}/{i}"
            if skip and skip(link):
                self.skipped += 1
                continue
            self.fetched.append(link)
            out.append(Job(job_link=link, job_title=f"{query} {i}", label=query, source=self.site))
        return out


def test_cli_scrape_records_runs_and_stores_jobs(tmp_path, monkeypatch):
    from jobmatcher import cli

    fetched = []
    monkeypatch.setattr(cli, "make_scraper", lambda site, **kw: FakeScraper(site, fetched))
    url = f"sqlite:///{tmp_path / 's.db'}"
    rc = main(["--database-url", url, "scrape", "--site", "linkedin", "bayt", "--query", "data science"])
    assert rc == 1  # bayt failed
    engine = db.get_engine(url)
    assert db.count_jobs(engine) == 3
    assert {r["site"]: r["status"] for r in db.last_runs(engine)} == {"linkedin": "ok", "bayt": "blocked"}

    # second run: everything is fresh -> no detail page fetched again
    fetched.clear()
    main(["--database-url", url, "scrape", "--site", "linkedin", "--query", "data science"])
    assert fetched == []
    # --refresh-hours 0 forces a re-check of known jobs
    main(["--database-url", url, "scrape", "--site", "linkedin", "--query", "data science", "--refresh-hours", "0"])
    assert len(fetched) == 3


@pytest.mark.mariadb
def test_mariadb_roundtrip(jobs_df):
    """Same upsert/load behaviour on real MariaDB. Needs TEST_MARIADB_URL (see README)."""
    import os

    from sqlalchemy import text

    url = os.environ.get("TEST_MARIADB_URL")
    if not url:
        pytest.skip("TEST_MARIADB_URL not set")
    engine = db.get_engine(url)
    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS jobs, scrape_runs"))
    db.init_db(engine)
    rows = jobs_df.to_dict(orient="records")
    rows.append({"job_link": "https://x/ar", "job_title": "مهندس بيانات", "job_description": "عربي ✓ emoji 🚀"})
    assert db.upsert_jobs(engine, rows).inserted == 5
    again = db.upsert_jobs(engine, rows)
    assert (again.inserted, again.updated, again.unchanged) == (0, 0, 5)
    assert db.upsert_jobs(engine, [dict(rows[0], job_title="Updated")]).updated == 1
    df = db.load_jobs(engine)
    assert len(df) == 5 and df.iloc[0].job_title == "Updated"
    assert df.iloc[4].job_description == "عربي ✓ emoji 🚀"  # utf8mb4
    db.record_run(engine, "linkedin", "q", "ok", 5, db.now())
    assert db.last_runs(engine)[0]["jobs_found"] == 5
    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS jobs, scrape_runs"))
