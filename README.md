# JobMatcher: Intelligent Job Matching System
# [You can try it in HuggingFace](https://huggingface.co/spaces/MoRa2001/Job-Matcher-Intelligent)

JobMatcher keeps collecting job posts from LinkedIn, Wuzzuf, Bayt and Indeed and stores them in MariaDB. Upload your CV as a PDF and it ranks the jobs that fit you best.

## Architecture

Every part runs in its own container:

```
                    ┌──────────────┐   every 30 min, all sites in parallel
 LinkedIn ─────────►│              │   new jobs → INSERT
 Wuzzuf   ─────────►│  collector   │   changed jobs → UPDATE
 Bayt     ─────────►│  (service)   │   unchanged / fresh → skipped
 Indeed   ─────────►│              │
                    └──────┬───────┘
                           ▼
 ┌────────────┐     ┌──────────────┐      ┌─────────────┐
 │ phpMyAdmin │────►│   MariaDB    │◄─────│     api     │◄──── ui (Streamlit)
 └────────────┘     └──────────────┘      │ (FastAPI +  │       browser
                                          │  MiniLM)    │
                                          └─────────────┘
   api + collector ──traces──► OpenTelemetry Collector ──► Jaeger
   api + collector ──/metrics──► Prometheus (+ alert rules)
```

| Service | What it does | URL |
|---|---|---|
| `ui` | Streamlit frontend; talks to the api over HTTP only | http://localhost:8501 |
| `api` | CV → best jobs. Watches the DB and reloads its index when new data arrives | http://localhost:8000/docs |
| `collector` | Standalone, always-on data collection | http://localhost:9100/metrics |
| `db` | MariaDB 11 (`jobs`, `scrape_runs` tables) | localhost:3307 |
| `db-init` | One-shot: creates tables and seeds an empty DB with the 2023 dataset (3,396 jobs), then exits | |
| `phpmyadmin` | Browse and edit the database | http://localhost:8080 |
| `prometheus` | Metrics and alert rules | http://localhost:9090 |
| `otel-collector` | Receives OpenTelemetry traces and forwards them to Jaeger | |
| `jaeger` | Trace viewer: one trace per CV request and per collection cycle | http://localhost:16687 |

## Run everything with Docker

```bash
cp .env.example .env            # then change the passwords
docker compose up -d --build
docker compose ps               # wait until api is "healthy" (first start encodes all jobs, ~2 min)
```

Open http://localhost:8501 and upload a CV. phpMyAdmin login uses `DB_USER` / `DB_PASSWORD` from `.env`.

Useful commands:

```bash
docker compose logs -f collector                                     # watch collection cycles
docker compose exec collector python -m jobmatcher stats             # jobs per site + last scrape status
docker compose run --rm collector python -m jobmatcher scrape --site linkedin --query "devops" --max-jobs 30
docker compose up -d --scale collector=0                             # pause collection
docker compose down                                                  # stop (data is kept)
```

All data lives in `./.docker-data/` (change it with `DATA_ROOT` in `.env`):
- `mariadb/`: the database
- `prometheus/`: metrics history
- `api-cache/`: embedding cache

Back it up or delete it like any folder. The containers keep their temporary files in memory (`tmpfs`), so a nearly full system disk doesn't break the model or Chromium.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Collector logs `NameResolutionError` / every site `error` | The containers have no internet. Check with `docker run --rm python:3.12-slim python -c "import socket;print(socket.gethostbyname('pypi.org'))"`. Restarting Docker usually restores its network rules: `sudo systemctl restart docker`. Until then, run the collector on the host network: `docker compose -f docker-compose.yml -f docker-compose.host-network.yml up -d`. |
| `no space left on device` while building or starting | Docker's own storage (usually on `/`) is full. Free space with `docker builder prune`, or move Docker's `data-root`. |
| api not healthy for a few minutes on first start | It is encoding every job once (about 1 min per 3,000 jobs on CPU). Later starts use the cache. |
| `semantic: false` in `GET /` | The model couldn't load. The API log line `Semantic model unavailable (...)` gives the reason. Matching still works on keywords. |
| Jaeger UI is empty | Send a request first. Pick service `jobmatcher-api` or `jobmatcher-collector`. Jaeger v2's HTTP API is `/api/v3/...`. |

## How data collection works

The `collector` service loops forever:

1. **All sites at the same time.** There is one thread and one browser or HTTP session per site. The queries for one site run one after another, so no single site gets hammered.
2. **Only new data.** Links already in the database are skipped. Their detail pages are not downloaded again until they're older than `COLLECTOR_REFRESH_HOURS` (default 24h).
3. **Updates.** When a known job is re-checked, its content hash is compared. The row is updated only if something changed. `updated_at` records real changes; `checked_at` records the last visit.
4. Each site and query run is written to `scrape_runs`: ok, empty, blocked or error.
5. The collector sleeps `COLLECTOR_INTERVAL_SECONDS` (default 30 min), then starts again.
6. **Blocked sites.** A site that blocks the collector is skipped for 1, 2, 4, then up to 8 cycles. The other sites keep running.

The api checks the database every `API_RELOAD_INTERVAL` seconds. When jobs were added or changed, it rebuilds its index, and only new or changed jobs get re-encoded by the model.

### Site status (checked November 2026)

| Site | Method | Status |
|---|---|---|
| LinkedIn | Public guest pages, plain HTTP | ✅ works |
| Wuzzuf | Browser (Chromium), reads the page's schema.org `JobPosting` data | ✅ works |
| Bayt | Browser, `JobPosting` data | ⛔ Cloudflare blocks automated browsers. Reported as `blocked`, retried with backoff |
| Indeed | Browser, `JobPosting` data | ⛔ "Blocked - Indeed.com" for automated browsers. Reported as `blocked` |

The scrapers do not try to hide automation or get around bot protection. If you run the CLI locally with a visible browser (no `--headless`), you can complete a check by hand when a site shows one.

## How matching works

- **Keyword score:** TF-IDF with cosine similarity, using single words and two-word phrases.
- **Meaning score:** the embedding model [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (about 90 MB, fast on CPU). It knows that "ML engineer" and "machine learning developer" are close.
  - The CV is split into chunks and averaged, so nothing gets cut off.
  - Job vectors are cached per job.
- **Final score:** `0.6 × meaning + 0.4 × keywords`. Change the weight with `SEMANTIC_WEIGHT`.
- **Optional:** the 2023 summariser, `facebook/bart-large-cnn`, can run first. Set `JOBMATCHER_SUMMARIZER=bart`. It's off by default because summarising removes skill keywords.

API: `POST /prediction?number_of_jobs=10`, sent as multipart form data with the field `cv=<pdf>`. It returns `{"summary", "prediction": [{job_title, company_name, city_name, job_type, label, source, job_link, job_description, job_requirements, score}]}`. Other endpoints: `/health`, `/ready`, `/metrics`, `POST /reload`.

## Observability

**Prometheus metrics:**
- **API:** request count and latency per route, predictions by outcome, time per stage (`pdf.extract`, `cv.summarize`, `jobs.rank`, `matcher.build`), best-match score, index reloads, and jobs in the DB per source and label.
- **Collector:** cycles, cycle duration, runs by site and status, jobs inserted, updated, unchanged or skipped per site, the last success per site, and the backoff per site.
- **Alerts** ([docker/prometheus/alerts.yml](docker/prometheus/alerts.yml)): a service is down, a site hasn't been collected for 6h, a site is blocked, prediction errors, or slow matching.

**OpenTelemetry traces (in Jaeger):**
- **API:** each request, with child spans for every stage and every SQL query.
- **Collector:** each cycle, then each site, then each page fetch and SQL query.

## Run locally without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

python -m jobmatcher import                      # seed data/jobmatcher.db (SQLite) from "Save Data"
uvicorn jobmatcher.api.app:app                   # terminal 1
streamlit run ui/streamlit_app.py                # terminal 2
python -m jobmatcher -v collect --interval 600   # terminal 3 (optional)
```

To use the Docker MariaDB from your machine, set `DATABASE_URL=mysql+pymysql://jobmatcher:<pw>@127.0.0.1:3307/jobmatcher?charset=utf8mb4`.

## Tests

```bash
pytest                    # 108 offline tests: parsers on saved real pages, DB, collector, API, metrics, tracing
pytest -m model           # real MiniLM model on the real dataset, API end-to-end
pytest -m live            # real scraping (LinkedIn and Wuzzuf must pass; blocked sites are xfail)
# whole suite on real MariaDB (use a throwaway database: tables are dropped per test)
docker compose exec db mariadb -uroot -p -e "CREATE DATABASE jobmatcher_test; GRANT ALL ON jobmatcher_test.* TO 'jobmatcher'@'%'"
TEST_MARIADB_URL="mysql+pymysql://jobmatcher:<pw>@127.0.0.1:3307/jobmatcher_test?charset=utf8mb4" pytest -m "not live and not model"
```

## Project layout

```
jobmatcher/
  core/                 shared by all services
    config.py             settings (environment variables)
    db.py                 tables, change-detecting upsert, queries
    telemetry.py          OpenTelemetry tracing + Prometheus metrics
  api/                  matching service      -> uvicorn jobmatcher.api.app:app
    app.py                FastAPI app, DB auto-reload, /metrics
    matching.py           TF-IDF + semantic ranking
    embeddings.py         MiniLM + per-job vector cache
    pdf.py, summarizer.py
  collector/            data-collection service -> python -m jobmatcher collect
    service.py            the always-on loop (parallel sites, only new/changed jobs)
    merge.py              CSV clean/merge (2023 data import)
    scrapers/             base.py + linkedin, wuzzuf, bayt, indeed
  cli.py                init-db | import | scrape | collect | stats | export
ui/streamlit_app.py     frontend
docker/                 one folder per container: api/, collector/, ui/ Dockerfiles,
                        prometheus/ (scrape config + alerts), otel/ (collector config)
docker-compose.yml      all services
requirements/           per-service dependencies (requirements.txt = all of them)
tests/                  mirrors jobmatcher/: core/, api/, collector/ + test_live.py
Save Data/              the 2023 scrapes (seed data)
Data Collection code/   original 2023 notebooks (reference only)
```
