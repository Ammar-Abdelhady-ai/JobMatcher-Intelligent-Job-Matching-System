"""Command line for the database and data collection.

  python -m jobmatcher init-db
  python -m jobmatcher import                     # 2023 'Save Data' CSVs + data/raw -> database
  python -m jobmatcher import --if-empty          # same, only when the jobs table is empty (Docker seed)
  python -m jobmatcher scrape --site linkedin --query "data science" --max-jobs 50
  python -m jobmatcher scrape --site all --query "data science" --query "web development"
  python -m jobmatcher collect                    # always-on service: every site in parallel, repeat
  python -m jobmatcher stats
  python -m jobmatcher export --out jobs.csv
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from jobmatcher.core import config, db, telemetry
from jobmatcher.collector.merge import find_csvs, merge
from jobmatcher.collector.scrapers import SCRAPERS, default_sites, make_scraper

log = logging.getLogger("jobmatcher.cli")


def engine_from(args):
    engine = db.get_engine(args.database_url)
    telemetry.instrument_engine(engine)
    db.init_db(engine)
    return engine


def cmd_init_db(args) -> int:
    engine_from(args)
    print("database ready")
    return 0


def cmd_import(args) -> int:
    engine = engine_from(args)
    if args.if_empty and db.count_jobs(engine) > 0:
        print(f"database already has {db.count_jobs(engine)} jobs; skipping import")
        return 0
    paths = [Path(p) for p in args.paths] or [config.LEGACY_DIR, config.RAW_DIR]
    files = [p for p in paths if p.is_file()] + find_csvs(*[p for p in paths if p.is_dir()])
    if not files:
        print("no CSV files found", file=sys.stderr)
        return 1
    with telemetry.tracer.start_as_current_span("import", attributes={"files": len(files)}):
        df = merge(files)
        res = db.upsert_jobs(engine, df.to_dict(orient="records"), seen=False)  # CSVs: not proof the job is live
    print(f"imported from {len(files)} files: {res.inserted} new, {res.updated} updated, "
          f"{res.unchanged} unchanged; database now has {db.count_jobs(engine)} jobs")
    return 0


def settings_from(args) -> "Settings":
    from jobmatcher.collector.service import Settings

    return Settings(
        sites=default_sites() if "all" in args.site else args.site,
        queries=args.query, location=args.location, max_jobs=args.max_jobs,
        interval=getattr(args, "interval", 0), refresh_hours=args.refresh_hours,
        delay=args.delay, headless=args.headless,
    )


def cmd_scrape(args) -> int:
    """One collection cycle: all chosen sites in parallel, only new / due-for-refresh jobs."""
    from jobmatcher.collector.service import Collector

    engine = engine_from(args)
    # looked up at call time so tests can swap the scraper factory
    results = Collector(engine, settings_from(args), scraper_factory=lambda *a, **k: make_scraper(*a, **k)).run_cycle()
    for r in results:
        print(f"{r.site:9s} {r.query!r:24s} {r.status:8s} found={r.found} new={r.inserted} "
              f"updated={r.updated} unchanged={r.unchanged} skipped(fresh)={r.skipped}"
              + (f"  ({r.error})" if r.error else ""))
    print(f"database now has {db.count_jobs(engine)} jobs")
    return 0 if results and all(r.status in ("ok", "empty") for r in results) else 1


def cmd_collect(args) -> int:
    """Run the collector service forever (or --cycles N)."""
    from jobmatcher.collector.service import serve

    serve(engine_from(args), settings_from(args), metrics_port=args.metrics_port, max_cycles=args.cycles)
    return 0


def cmd_stats(args) -> int:
    engine = engine_from(args)
    print(f"jobs: {db.count_jobs(engine)}")
    for source, label, n in sorted(db.job_counts(engine)):
        print(f"  {source or '?':9s} {label or '?':20s} {n}")
    for r in sorted(db.last_runs(engine), key=lambda r: r["site"]):
        print(f"last scrape {r['site']:9s} {r['finished_at']} {r['status']:8s} {r['jobs_found']} jobs")
    return 0


def cmd_export(args) -> int:
    df = db.load_jobs(engine_from(args))
    df.to_csv(args.out, index=False)
    print(f"{len(df)} jobs -> {args.out}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="jobmatcher")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--database-url", default=config.DATABASE_URL)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="create tables").set_defaults(func=cmd_init_db)

    i = sub.add_parser("import", help="load CSV files into the database")
    i.add_argument("paths", nargs="*", help="CSV files or folders (default: 'Save Data' and data/raw)")
    i.add_argument("--if-empty", action="store_true", help="only import into an empty database")
    i.set_defaults(func=cmd_import)

    def collection_args(sp, env_defaults: bool):
        from jobmatcher.collector.service import Settings

        d = Settings() if env_defaults else None  # the service reads COLLECTOR_* env vars
        sp.add_argument("--site", nargs="+", default=d.sites if d else ["all"], choices=list(SCRAPERS) + ["all"])
        sp.add_argument("--query", action="append", default=None, help="repeatable")
        sp.add_argument("--location", default=d.location if d else "Egypt")
        sp.add_argument("--max-jobs", type=int, default=d.max_jobs if d else 50, help="per site and query")
        sp.add_argument("--refresh-hours", type=float, default=d.refresh_hours if d else 24,
                        help="re-fetch known jobs older than this (0 = always re-fetch)")
        sp.add_argument("--delay", type=float, default=d.delay if d else 1.0, help="seconds between requests")
        sp.add_argument("--show-browser", dest="headless", action="store_false",
                        help="open a visible browser window (default: runs in the background)")
        sp.add_argument("--headless", dest="headless", action="store_true", help=argparse.SUPPRESS)  # old flag; now the default
        sp.set_defaults(headless=d.headless if d else True)
        return d

    s = sub.add_parser("scrape", help="one collection cycle into the database")
    collection_args(s, env_defaults=False)
    s.set_defaults(func=cmd_scrape)

    c = sub.add_parser("collect", help="run the always-on collector service")
    d = collection_args(c, env_defaults=True)
    c.add_argument("--interval", type=float, default=d.interval, help="seconds between cycles")
    c.add_argument("--metrics-port", type=int, default=int(os.environ.get("COLLECTOR_METRICS_PORT", "9100")))
    c.add_argument("--cycles", type=int, default=None, help="stop after N cycles (default: run forever)")
    c.set_defaults(func=cmd_collect, default_queries=d.queries)

    sub.add_parser("stats", help="job counts and last scrape per site").set_defaults(func=cmd_stats)

    e = sub.add_parser("export", help="dump the jobs table to CSV")
    e.add_argument("--out", default="jobs_export.csv")
    e.set_defaults(func=cmd_export)

    args = p.parse_args(argv)
    if getattr(args, "query", "n/a") is None:
        if getattr(args, "default_queries", None):
            args.query = args.default_queries
        else:
            p.error("--query is required")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    telemetry.setup_tracing(f"jobmatcher-{args.cmd}")
    try:
        return args.func(args)
    finally:
        telemetry.shutdown()


if __name__ == "__main__":
    sys.exit(main())
