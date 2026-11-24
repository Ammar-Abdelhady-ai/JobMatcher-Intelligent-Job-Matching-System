"""Runtime settings, overridable with environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("JOBMATCHER_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / ".cache"
JOBS_CSV = Path(os.environ.get("JOBMATCHER_JOBS_CSV", DATA_DIR / "all.csv"))

# Semantic matching model. "none" = keyword (TF-IDF) matching only, no torch needed.
EMBEDDING_MODEL = os.environ.get("JOBMATCHER_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
SEMANTIC_WEIGHT = float(os.environ.get("JOBMATCHER_SEMANTIC_WEIGHT", "0.6"))

# Optional CV summarisation before matching (the 2023 behaviour).
# "none" (default) = match on the full CV text; "bart" = facebook/bart-large-cnn (~1.6 GB).
SUMMARIZER = os.environ.get("JOBMATCHER_SUMMARIZER", "none").lower()
SUMMARIZER_MODEL = os.environ.get("JOBMATCHER_SUMMARIZER_MODEL", "facebook/bart-large-cnn")

MAX_UPLOAD_BYTES = int(os.environ.get("JOBMATCHER_MAX_UPLOAD_MB", "10")) * 1024 * 1024
