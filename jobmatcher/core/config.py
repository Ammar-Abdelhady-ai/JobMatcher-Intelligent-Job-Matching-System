"""Runtime settings, overridable with environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root (jobmatcher/core/config.py)
DATA_DIR = Path(os.environ.get("JOBMATCHER_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / ".cache"
LEGACY_DIR = Path(os.environ.get("JOBMATCHER_LEGACY_DIR", ROOT / "Save Data"))

# Where jobs are stored. Docker uses MariaDB; without Docker a local SQLite file is used.
#   mysql+pymysql://user:pass@host:3306/jobmatcher?charset=utf8mb4
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DATA_DIR / 'jobmatcher.db'}")

# Semantic matching model. "none" = keyword (TF-IDF) matching only, no torch needed.
EMBEDDING_MODEL = os.environ.get("JOBMATCHER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
SEMANTIC_WEIGHT = float(os.environ.get("JOBMATCHER_SEMANTIC_WEIGHT", "0.6"))

# Optional CV summarisation before matching (the 2023 behaviour).
# "none" (default) = match on the full CV text; "bart" = facebook/bart-large-cnn (~1.6 GB).
SUMMARIZER = os.environ.get("JOBMATCHER_SUMMARIZER", "none").lower()
SUMMARIZER_MODEL = os.environ.get("JOBMATCHER_SUMMARIZER_MODEL", "facebook/bart-large-cnn")

# How often the API checks the database for jobs added/changed by the collector (0 = never).
RELOAD_INTERVAL = float(os.environ.get("JOBMATCHER_RELOAD_INTERVAL", "60"))

# Match only jobs the collector has seen on the site in the last N days; older postings are most
# likely closed. Jobs imported from CSV files count as never seen. 0 = match every stored job.
JOB_MAX_AGE_DAYS = float(os.environ.get("JOBMATCHER_JOB_MAX_AGE_DAYS", "14"))

MAX_UPLOAD_BYTES = int(os.environ.get("JOBMATCHER_MAX_UPLOAD_MB", "10")) * 1024 * 1024
