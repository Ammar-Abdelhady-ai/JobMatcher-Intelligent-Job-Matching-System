"""Command line: scrape sites and build the dataset.

  python -m jobmatcher scrape --site linkedin --query "data science" --max-jobs 50
  python -m jobmatcher scrape --site all --query "data science" --query "web development"
  python -m jobmatcher merge
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import JOB_COLUMNS, config
from .merge import find_csvs, merge
from .scrapers import SCRAPERS, make_scraper
from .scrapers.base import BlockedError

LEGACY_DIR = config.ROOT / "Save Data"


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def cmd_scrape(args) -> int:
    sites = list(SCRAPERS) if args.site == ["all"] else args.site
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for site in sites:
        scraper = make_scraper(site, headless=args.headless, delay=args.delay)
        try:
            for query in args.query:
                try:
                    jobs = scraper.scrape(query, location=args.location, max_jobs=args.max_jobs)
                except BlockedError as exc:
                    logging.error("[%s] blocked: %s", site, exc)
                    failures += 1
                    break
                if not jobs:
                    logging.warning("[%s] no jobs for %r", site, query)
                    failures += 1
                    continue
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                path = out_dir / f"{site}_{slug(query)}_{stamp}.csv"
                pd.DataFrame([j.to_row() for j in jobs], columns=JOB_COLUMNS).to_csv(path, index=False)
                print(f"{site}: {len(jobs)} jobs for {query!r} -> {path}")
        finally:
            scraper.fetcher.close()
    return 1 if failures else 0


def cmd_merge(args) -> int:
    dirs = [Path(args.raw)] + ([] if args.no_legacy else [LEGACY_DIR])
    out = Path(args.out)
    files = find_csvs(*dirs, exclude=out)
    df = merge(files)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} jobs from {len(files)} files -> {out}")
    print(df.groupby(["source", "label"]).size().to_string())
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="jobmatcher")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scrape", help="scrape job sites into data/raw/")
    s.add_argument("--site", nargs="+", default=["all"], choices=list(SCRAPERS) + ["all"])
    s.add_argument("--query", action="append", required=True, help="repeatable")
    s.add_argument("--location", default="Egypt")
    s.add_argument("--max-jobs", type=int, default=50)
    s.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    s.add_argument("--headless", action="store_true", help="hide the browser (Cloudflare blocks this more often)")
    s.add_argument("--out", default=str(config.RAW_DIR))
    s.set_defaults(func=cmd_scrape)

    m = sub.add_parser("merge", help="combine CSVs into data/all.csv")
    m.add_argument("--raw", default=str(config.RAW_DIR))
    m.add_argument("--no-legacy", action="store_true", help="ignore the 2023 'Save Data' CSVs")
    m.add_argument("--out", default=str(config.JOBS_CSV))
    m.set_defaults(func=cmd_merge)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
