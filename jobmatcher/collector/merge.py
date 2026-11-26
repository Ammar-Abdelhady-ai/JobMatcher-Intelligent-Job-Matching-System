"""Build the single job dataset (data/all.csv) from per-site CSV files.

Replaces Data Collection code/test.ipynb. Accepts both the 2023 column names
(job_name, job_responsibilities, city, location, Employment type) and the new schema.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from jobmatcher import JOB_COLUMNS
from jobmatcher.core.links import canonical_link

log = logging.getLogger("jobmatcher.merge")

RENAMES = {
    "job_name": "job_title",
    "job_responsibilities": "job_description",
    "location": "city_name",
    "city": "city_name",
    "Employment type": "job_type",
}

SOURCES = {
    "linkedin.com": "linkedin",
    "indeed.com": "indeed",
    "bayt.com": "bayt",
    "wuzzuf.net": "wuzzuf",
}


def clean_title(title) -> str:
    """'Data Scientist (Remote) - Cairo | X' -> 'Data Scientist'.

    Unlike the old notebook it keeps in-word '-' and '/', so 'Front-End' and 'UI/UX' survive.
    """
    t = re.split(r"[(|]| [-–/] ", str(title) if pd.notna(title) else "")[0]
    return re.sub(r"\s+", " ", t).strip()


def source_of(link) -> str:
    link = str(link)
    for domain, name in SOURCES.items():
        if domain in link:
            return name
    return ""


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=RENAMES)
    df = df.loc[:, ~df.columns.duplicated()]  # e.g. both 'city' and 'location' present
    for col in JOB_COLUMNS:
        if col not in df:
            df[col] = ""
    df = df[JOB_COLUMNS].copy()
    df["job_title"] = df["job_title"].map(clean_title)
    df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()
    df["job_link"] = df["job_link"].map(lambda v: canonical_link(v) if isinstance(v, str) else v)
    missing_source = df["source"].isna() | (df["source"].astype(str).str.strip() == "")
    df.loc[missing_source, "source"] = df.loc[missing_source, "job_link"].map(source_of)
    return df


def merge(csv_files: list[Path]) -> pd.DataFrame:
    frames = []
    for f in csv_files:
        raw = pd.read_csv(f)
        log.info("%s: %d rows", f.name, len(raw))
        frames.append(normalize(raw))
    if not frames:
        raise ValueError("No CSV files to merge")
    df = pd.concat(frames, ignore_index=True)
    before = len(df)
    df = df[df["job_link"].notna() & (df["job_link"].astype(str).str.strip() != "")]
    df = df[df["job_title"] != ""]
    df = df.drop_duplicates(subset="job_link", keep="last")  # newest scrape wins
    log.info("merged %d rows -> %d after dropping empty/duplicate jobs", before, len(df))
    return df.reset_index(drop=True)


def find_csvs(*dirs: Path, exclude: Path | None = None) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        if d.is_dir():
            files += sorted(p for p in d.rglob("*.csv") if p.name != "all.csv")
    if exclude is not None:
        files = [f for f in files if f.resolve() != exclude.resolve()]
    return files
