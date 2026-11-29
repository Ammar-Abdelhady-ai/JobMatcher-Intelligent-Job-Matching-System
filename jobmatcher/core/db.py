"""Job storage in a SQL database (MariaDB/MySQL in Docker, SQLite for local runs and tests).

Tables
  jobs         one row per job posting, unique on job_link (re-scrapes update in place)
  scrape_runs  one row per (site, query) scrape: when, how many jobs, ok/blocked/error
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from datetime import datetime, timedelta, timezone
from typing import Iterable

import pandas as pd
from sqlalchemy import (Column, DateTime, Integer, MetaData, String, Table, Text, create_engine, func,
                        select, update)
from sqlalchemy.dialects.mysql import MEDIUMTEXT
from sqlalchemy.engine import Engine

from jobmatcher import JOB_COLUMNS
from jobmatcher.core.links import canonical_link

log = logging.getLogger("jobmatcher.db")

# checked_at of jobs that came from CSV files, not from the collector: "never seen live"
NEVER_SEEN = datetime(1970, 1, 1)

metadata = MetaData()

LONG_TEXT = Text().with_variant(MEDIUMTEXT(), "mysql", "mariadb")

# VARCHAR limits; values are truncated to fit so strict-mode MariaDB never rejects a row
LIMITS = {"job_link": 700, "label": 100, "job_title": 300, "company_name": 300,
          "city_name": 200, "job_type": 100, "source": 32}

jobs = Table(
    "jobs", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("job_link", String(LIMITS["job_link"]), nullable=False, unique=True),
    Column("label", String(LIMITS["label"]), nullable=False, default="", index=True),
    Column("job_title", String(LIMITS["job_title"]), nullable=False, default=""),
    Column("company_name", String(LIMITS["company_name"]), nullable=False, default=""),
    Column("job_description", LONG_TEXT, nullable=False, default=""),
    Column("job_requirements", LONG_TEXT, nullable=False, default=""),
    Column("city_name", String(LIMITS["city_name"]), nullable=False, default=""),
    Column("job_type", String(LIMITS["job_type"]), nullable=False, default=""),
    Column("source", String(LIMITS["source"]), nullable=False, default="", index=True),
    Column("content_hash", String(64), nullable=False, default=""),
    Column("created_at", DateTime, nullable=False),   # first seen
    Column("updated_at", DateTime, nullable=False, index=True),   # content last changed
    Column("checked_at", DateTime, nullable=False),   # last time the posting was seen live on its site
    Column("fetched_at", DateTime, nullable=True),    # last time its full posting was downloaded
    mysql_charset="utf8mb4",
    mysql_collate="utf8mb4_unicode_ci",
)

scrape_runs = Table(
    "scrape_runs", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("site", String(32), nullable=False, index=True),
    Column("query", String(200), nullable=False),
    Column("status", String(16), nullable=False),  # ok | empty | blocked | error
    Column("jobs_found", Integer, nullable=False, default=0),
    Column("error", Text),
    Column("started_at", DateTime, nullable=False),
    Column("finished_at", DateTime, nullable=False),
    mysql_charset="utf8mb4",
)


search_progress = Table(
    "search_progress", metadata,   # where a search stopped by a bot check resumes next time
    Column("site", String(32), primary_key=True),
    Column("query", String(200), primary_key=True),
    Column("page", Integer, nullable=False),
    Column("updated_at", DateTime, nullable=False),
    mysql_charset="utf8mb4",
)


site_state = Table(
    "site_state", metadata,   # a blocked site's rest period, kept across restarts
    Column("site", String(32), primary_key=True),
    Column("strikes", Integer, nullable=False, default=0),   # blocked rounds in a row
    Column("backoff", Integer, nullable=False, default=0),   # rounds still to skip
    Column("updated_at", DateTime, nullable=False),
    mysql_charset="utf8mb4",
)


site_rounds = Table(
    "site_rounds", metadata,   # when each site last finished a whole round (for per-site schedules)
    Column("site", String(32), primary_key=True),
    Column("finished_at", DateTime, nullable=False),
    mysql_charset="utf8mb4",
)


def last_round_finished(engine: Engine, site: str) -> datetime | None:
    """When the site last finished a round. A round cut off by a shutdown is not counted, so a
    restart carries on with it instead of waiting for the site's next scheduled slot."""
    with engine.connect() as conn:
        return conn.execute(select(site_rounds.c.finished_at).where(site_rounds.c.site == site)).scalar()


def record_round_finished(engine: Engine, site: str) -> None:
    with engine.begin() as conn:
        n = conn.execute(update(site_rounds).where(site_rounds.c.site == site).values(finished_at=now())).rowcount
        if not n:
            conn.execute(site_rounds.insert().values(site=site, finished_at=now()))


class SiteCounter:
    """Dict-like site -> int stored in one site_state column, so a restart keeps it."""

    def __init__(self, engine: Engine, column: str):
        self.engine, self.col = engine, site_state.c[column]

    def get(self, site: str, default: int = 0) -> int:
        with self.engine.connect() as conn:
            v = conn.execute(select(self.col).where(site_state.c.site == site)).scalar()
        return default if v is None else v

    def __getitem__(self, site: str) -> int:
        return self.get(site)

    def __setitem__(self, site: str, value: int) -> None:
        with self.engine.begin() as conn:
            n = conn.execute(update(site_state).where(site_state.c.site == site)
                             .values({self.col.name: value, "updated_at": now()})).rowcount
            if not n:
                conn.execute(site_state.insert().values(
                    {"site": site, "strikes": 0, "backoff": 0, self.col.name: value, "updated_at": now()}))


class SearchProgress:
    """Dict-like (site, query) -> page, kept in the database so restarts do not lose it."""

    def __init__(self, engine: Engine):
        self.engine = engine

    def get(self, key: tuple[str, str], default: int = 0) -> int:
        site, query = key
        with self.engine.connect() as conn:
            page = conn.execute(select(search_progress.c.page).where(
                (search_progress.c.site == site) & (search_progress.c.query == query[:200]))).scalar()
        return default if page is None else page

    def __setitem__(self, key: tuple[str, str], page: int) -> None:
        site, query = key
        with self.engine.begin() as conn:
            conn.execute(search_progress.delete().where(
                (search_progress.c.site == site) & (search_progress.c.query == query[:200])))
            conn.execute(search_progress.insert().values(site=site, query=query[:200], page=page, updated_at=now()))

    def updated(self, key: tuple[str, str]) -> datetime | None:
        """When the entry was last written (for COMPLETE: when the last full pass finished)."""
        site, query = key
        with self.engine.connect() as conn:
            return conn.execute(select(search_progress.c.updated_at).where(
                (search_progress.c.site == site) & (search_progress.c.query == query[:200]))).scalar()

    def pop(self, key: tuple[str, str], default=None):
        site, query = key
        with self.engine.begin() as conn:
            conn.execute(search_progress.delete().where(
                (search_progress.c.site == site) & (search_progress.c.query == query[:200])))
        return default


def now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def get_engine(url: str) -> Engine:
    kwargs = {"pool_pre_ping": True, "future": True}
    if url.startswith("mysql") or url.startswith("mariadb"):
        kwargs["pool_recycle"] = 3600
    return create_engine(url, **kwargs)


def init_db(engine: Engine) -> None:
    metadata.create_all(engine)
    _add_missing_columns(engine)
    canonicalize_links(engine)


def _add_missing_columns(engine: Engine) -> None:
    """create_all() makes new tables but never changes existing ones: add columns added later."""
    from sqlalchemy import inspect, text

    have = {c["name"] for c in inspect(engine).get_columns("jobs")}
    if "fetched_at" not in have:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE jobs ADD COLUMN fetched_at DATETIME NULL"))
            conn.execute(text("UPDATE jobs SET fetched_at = checked_at WHERE checked_at > :never"),
                         {"never": NEVER_SEEN})
        log.info("database upgraded: jobs.fetched_at added")


def links_fetched_since(engine: Engine, since: datetime, source: str | None = None) -> set[str]:
    """Links whose full posting was downloaded at or after `since`."""
    q = select(jobs.c.job_link).where(jobs.c.fetched_at >= since)
    if source:
        q = q.where(jobs.c.source == source)
    with engine.connect() as conn:
        return {r[0] for r in conn.execute(q)}


def touch_links(engine: Engine, links: Iterable[str], batch: int = 500) -> int:
    """Mark jobs as seen live now (they are in the site's search results) without re-downloading."""
    links, ts = list(dict.fromkeys(links)), now()
    with engine.begin() as conn:
        for i in range(0, len(links), batch):
            conn.execute(update(jobs).where(jobs.c.job_link.in_(links[i : i + batch])).values(checked_at=ts))
    return len(links)


def canonicalize_links(engine: Engine) -> int:
    """Rewrite stored links to their canonical form (see core/links.py); returns rows changed.

    When the clean link is already stored (the collector found the job again), the copy with the
    old tracking link is a duplicate and is deleted. Safe to run on every start: a no-op once clean.
    """
    with engine.begin() as conn:
        rows = conn.execute(select(jobs.c.id, jobs.c.job_link, jobs.c.checked_at)).all()
        by_link = {link: (id_, checked) for id_, link, checked in rows}
        renames, deletes = {}, []
        for id_, link, checked in sorted(rows, key=lambda r: r[2], reverse=True):  # most recently seen first
            clean = canonical_link(link)[: LIMITS["job_link"]]
            if clean == link:
                continue
            if clean in by_link or clean in renames.values():
                deletes.append(id_)
            else:
                renames[id_] = clean
        for i in range(0, len(deletes), 500):
            conn.execute(jobs.delete().where(jobs.c.id.in_(deletes[i : i + 500])))
        for id_, clean in renames.items():
            conn.execute(update(jobs).where(jobs.c.id == id_).values(job_link=clean))
    if renames or deletes:
        log.info("job links cleaned: %d rewritten, %d duplicates removed", len(renames), len(deletes))
    return len(renames) + len(deletes)


def _clean_row(row: dict) -> dict:
    out = {}
    for col in JOB_COLUMNS:
        v = row.get(col, "")
        v = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()
        if col == "job_link":
            v = canonical_link(v)
        if col in LIMITS:
            v = v[: LIMITS[col]]
        out[col] = v
    return out


def content_hash(row: dict) -> str:
    import hashlib

    h = hashlib.sha256()
    for col in JOB_COLUMNS:
        # label/source say which search found the job, not what the job says: a job found by two
        # searches must not count as "changed" every time
        if col not in ("job_link", "label", "source"):
            h.update(row.get(col, "").encode())
            h.update(b"\0")
    return h.hexdigest()


@dataclass
class UpsertResult:
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0

    @property
    def written(self) -> int:
        return self.inserted + self.updated

    def __iadd__(self, other: "UpsertResult"):
        self.inserted += other.inserted
        self.updated += other.updated
        self.unchanged += other.unchanged
        return self


def upsert_jobs(engine: Engine, rows: Iterable[dict], batch: int = 500, seen: bool = True) -> UpsertResult:
    """Insert new jobs; update a job only when its content changed (same job_link, new hash).

    Unchanged jobs just get checked_at bumped, so updated_at means "content really changed".
    seen=False (CSV imports) stores the data without claiming the posting is still live:
    checked_at is not moved, and new rows get NEVER_SEEN, so freshness filters leave them out
    until the collector finds them on the site.
    """
    latest: dict[str, dict] = {}
    for r in rows:
        c = _clean_row(r)
        if c["job_link"] and c["job_title"]:
            latest[c["job_link"]] = c  # last duplicate in the input wins
    result = UpsertResult()
    if not latest:
        return result
    ts = now()
    links = list(latest)
    with engine.begin() as conn:
        existing: dict[str, str] = {}
        for i in range(0, len(links), batch):
            q = select(jobs.c.job_link, jobs.c.content_hash).where(jobs.c.job_link.in_(links[i : i + batch]))
            existing.update(dict(conn.execute(q).all()))
        new, changed, same = [], [], []
        for link, row in latest.items():
            row["content_hash"] = content_hash(row)
            if link not in existing:
                new.append(dict(row, created_at=ts, updated_at=ts, checked_at=ts if seen else NEVER_SEEN,
                                fetched_at=ts if seen else None))
            elif existing[link] != row["content_hash"]:
                changed.append(row)
            else:
                same.append(link)
        for i in range(0, len(new), batch):
            conn.execute(jobs.insert(), new[i : i + batch])
        for row in changed:
            values = {k: v for k, v in row.items() if k not in ("job_link", "label")}  # keep the first label
            stamps = {"updated_at": ts, "checked_at": ts, "fetched_at": ts} if seen else {"updated_at": ts}
            conn.execute(update(jobs).where(jobs.c.job_link == row["job_link"]).values(**values, **stamps))
        for i in range(0, len(same) if seen else 0, batch):
            conn.execute(update(jobs).where(jobs.c.job_link.in_(same[i : i + batch]))
                         .values(checked_at=ts, fetched_at=ts))
    result.inserted, result.updated, result.unchanged = len(new), len(changed), len(same)
    return result


def links_checked_since(engine: Engine, since: datetime, source: str | None = None) -> set[str]:
    """Links fetched at or after `since`; the collector skips these until they are due a refresh."""
    q = select(jobs.c.job_link).where(jobs.c.checked_at >= since)
    if source:
        q = q.where(jobs.c.source == source)
    with engine.connect() as conn:
        return {r[0] for r in conn.execute(q)}


def _fresh(q, max_age_days: float | None):
    """Only jobs the collector saw on the site within max_age_days (None/0 = every job)."""
    if not max_age_days:
        return q
    return q.where(jobs.c.checked_at >= now() - timedelta(days=max_age_days))


def data_version(engine: Engine, max_age_days: float | None = None) -> tuple:
    """Changes whenever jobs are added, change, or (with max_age_days) expire or come back.

    The API polls this to auto-reload.
    """
    with engine.connect() as conn:
        return tuple(conn.execute(_fresh(select(func.count(), func.max(jobs.c.updated_at)), max_age_days)).one())


def load_jobs(engine: Engine, max_age_days: float | None = None) -> pd.DataFrame:
    with engine.connect() as conn:
        q = _fresh(select(*[jobs.c[c] for c in JOB_COLUMNS]).order_by(jobs.c.id), max_age_days)
        rows = conn.execute(q).mappings().all()
    return pd.DataFrame([dict(r) for r in rows], columns=JOB_COLUMNS)


def count_jobs(engine: Engine) -> int:
    with engine.connect() as conn:
        return conn.execute(select(func.count()).select_from(jobs)).scalar_one()


def job_counts(engine: Engine) -> list[tuple[str, str, int]]:
    """(source, label, count) for metrics and the CLI summary."""
    with engine.connect() as conn:
        q = select(jobs.c.source, jobs.c.label, func.count()).group_by(jobs.c.source, jobs.c.label)
        return [tuple(r) for r in conn.execute(q).all()]


def record_run(engine: Engine, site: str, query: str, status: str, jobs_found: int,
               started_at: datetime, error: str | None = None) -> None:
    with engine.begin() as conn:
        conn.execute(scrape_runs.insert().values(
            site=site, query=query[:200], status=status, jobs_found=jobs_found,
            error=(error or None) and error[:2000], started_at=started_at, finished_at=now()))


def last_run_started(engine: Engine, site: str) -> datetime | None:
    """When the site's most recent run started, or None if it never ran."""
    with engine.connect() as conn:
        return conn.execute(select(func.max(scrape_runs.c.started_at)).where(scrape_runs.c.site == site)).scalar()


def last_runs(engine: Engine) -> list[dict]:
    """Most recent run per site."""
    with engine.connect() as conn:
        latest = select(scrape_runs.c.site, func.max(scrape_runs.c.id).label("id")).group_by(scrape_runs.c.site).subquery()
        q = select(scrape_runs).join(latest, scrape_runs.c.id == latest.c.id)
        return [dict(r) for r in conn.execute(q).mappings().all()]
