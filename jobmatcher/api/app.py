"""FastAPI backend.

Run:  uvicorn jobmatcher.api.app:app        (from the repo root)

Endpoints
  GET  /            service info (jobs loaded, semantic on/off)
  GET  /health      liveness
  GET  /ready       readiness (database reachable, index loaded)
  GET  /metrics     Prometheus metrics
  POST /prediction  upload a CV PDF -> best matching jobs
  POST /reload      rebuild the job index from the database (after a new scrape)
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest
from prometheus_client.core import GaugeMetricFamily
from sqlalchemy import text

from jobmatcher import __version__
from jobmatcher.core import config, db, telemetry
from jobmatcher.api.matching import JobMatcher
from jobmatcher.api.pdf import InvalidPDFError, extract_text_from_pdf
from jobmatcher.api.summarizer import BartSummarizer, Summarizer, make_summarizer
from jobmatcher.core.telemetry import (CV_CHARS, HTTP_LATENCY, HTTP_REQUESTS, JOBS_LOADED, PREDICTIONS,
                                      RELOADS, SEMANTIC_ENABLED, TOP_SCORE, stage)

log = logging.getLogger("jobmatcher")


def make_embedder():
    if config.EMBEDDING_MODEL.lower() == "none":
        return None
    try:
        from jobmatcher.api.embeddings import Embedder

        e = Embedder(config.EMBEDDING_MODEL)
        e.load()
        return e
    except Exception as exc:  # torch / sentence-transformers missing or model download failed
        log.warning("Semantic model unavailable (%s); using keyword matching only", exc)
        return None


class DatabaseCollector:
    """Prometheus collector: job counts and last scrape status, read from the DB (cached 30 s)."""

    def __init__(self, engine, ttl: float = 30):
        self.engine, self.ttl = engine, ttl
        self._cache, self._at = None, 0.0

    def collect(self):
        if self._cache is None or time.time() - self._at > self.ttl:
            try:
                self._cache = (db.job_counts(self.engine), db.last_runs(self.engine))
                self._at = time.time()
            except Exception as exc:
                log.warning("metrics: database query failed: %s", exc)
                self._cache = self._cache or ([], [])
        counts, runs = self._cache
        g = GaugeMetricFamily("jobmatcher_db_jobs", "Jobs stored in the database", labels=["source", "label"])
        for source, label, n in counts:
            g.add_metric([source or "unknown", label or "unknown"], n)
        yield g
        found = GaugeMetricFamily("jobmatcher_last_scrape_jobs", "Jobs found by the latest scrape run",
                                  labels=["site", "status"])
        ts = GaugeMetricFamily("jobmatcher_last_scrape_timestamp_seconds", "When the latest scrape run finished",
                               labels=["site", "status"])
        for r in runs:
            found.add_metric([r["site"], r["status"]], r["jobs_found"])
            ts.add_metric([r["site"], r["status"]], r["finished_at"].timestamp())
        yield found
        yield ts


def create_app(matcher: JobMatcher | None = None, summarizer: Summarizer | None = None,
               engine=None, register_db_metrics: bool = True,
               reload_interval: float | None = None) -> FastAPI:
    """reload_interval: seconds between checks for new/changed jobs in the DB (0 = off)."""
    state: dict = {"matcher": matcher, "summarizer": summarizer, "engine": engine, "embedder": None,
                   "version": None}
    reload_lock = threading.Lock()
    stop_watch = threading.Event()
    interval = config.RELOAD_INTERVAL if reload_interval is None else reload_interval

    def reload_if_changed(force: bool = False) -> bool:
        """Rebuild the index when the collector has added or changed jobs."""
        with reload_lock:
            version = db.data_version(state["engine"], config.JOB_MAX_AGE_DAYS)
            if not force and version == state["version"]:
                return False
            state["matcher"] = build_matcher()  # swap atomically; requests keep using the old one meanwhile
            state["version"] = version
            RELOADS.inc()
            return True

    def watch_database():
        while not stop_watch.wait(interval):
            try:
                if reload_if_changed():
                    log.info("New data in the database; index reloaded (%d jobs)", len(state["matcher"]))
            except Exception as exc:  # DB briefly down, or table emptied: keep serving the old index
                log.warning("auto-reload check failed: %s", exc)

    def build_matcher() -> JobMatcher:
        with stage("matcher.build"):
            df = db.load_jobs(state["engine"], config.JOB_MAX_AGE_DAYS)
            if df.empty and db.count_jobs(state["engine"]) == 0:
                raise RuntimeError("The jobs table is empty. Import data first: python -m jobmatcher import")
            if df.empty:
                # better old jobs than no service; the next reload switches to fresh jobs as they arrive
                log.warning("No job was seen live in the last %g days (JOBMATCHER_JOB_MAX_AGE_DAYS); "
                            "matching every stored job until the collector finds fresh ones",
                            config.JOB_MAX_AGE_DAYS)
                df = db.load_jobs(state["engine"])
            m = JobMatcher(df, embedder=state["embedder"], semantic_weight=config.SEMANTIC_WEIGHT,
                           cache_dir=config.CACHE_DIR)
        JOBS_LOADED.set(len(m))
        SEMANTIC_ENABLED.set(1 if m.embedder is not None else 0)
        log.info("Index built: %d jobs (semantic=%s)", len(m), m.embedder is not None)
        return m

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["engine"] is None and state["matcher"] is None:  # tests may inject a matcher only
            state["engine"] = db.get_engine(config.DATABASE_URL)
            telemetry.instrument_engine(state["engine"])
            db.init_db(state["engine"])
            if register_db_metrics:
                state["collector"] = DatabaseCollector(state["engine"])
                REGISTRY.register(state["collector"])
        if state["matcher"] is None:
            state["embedder"] = make_embedder()
            reload_if_changed(force=True)
            if interval > 0:
                threading.Thread(target=watch_database, daemon=True, name="db-watch").start()
        else:
            JOBS_LOADED.set(len(state["matcher"]))
            SEMANTIC_ENABLED.set(1 if state["matcher"].embedder is not None else 0)
        if state["summarizer"] is None:
            state["summarizer"] = make_summarizer(config.SUMMARIZER, config.SUMMARIZER_MODEL)
        if isinstance(state["summarizer"], BartSummarizer):
            threading.Thread(target=state["summarizer"].load, daemon=True).start()
        try:
            yield
        finally:
            stop_watch.set()
            if state.get("collector") is not None:
                REGISTRY.unregister(state.pop("collector"))
            telemetry.shutdown()

    app = FastAPI(title="JobMatcher", version=__version__, lifespan=lifespan)
    telemetry.instrument_app(app)

    @app.middleware("http")
    async def prometheus_middleware(request: Request, call_next):
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            if path != "/metrics":
                HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
                HTTP_LATENCY.labels(request.method, path).observe(time.perf_counter() - start)

    @app.get("/")
    def root():
        m = state["matcher"]
        return {
            "name": "JobMatcher",
            "version": __version__,
            "jobs": len(m) if m else 0,
            "semantic": bool(m and m.embedder is not None),
            "summarizer": type(state["summarizer"]).__name__,
        }

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        try:
            if state["engine"] is not None:
                with state["engine"].connect() as conn:
                    conn.execute(text("SELECT 1"))
        except Exception as exc:
            raise HTTPException(503, f"database unavailable: {exc}") from exc
        if state["matcher"] is None:
            raise HTTPException(503, "index not loaded")
        return {"status": "ready", "jobs": len(state["matcher"])}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)

    @app.post("/reload")
    def reload():
        if state["engine"] is None:
            raise HTTPException(409, "no database configured")
        try:
            reload_if_changed(force=True)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"jobs": len(state["matcher"])}

    # Plain `def` (not async): FastAPI runs it in a worker thread, so the model call
    # does not block other requests.
    @app.post("/prediction")
    def prediction(cv: UploadFile, number_of_jobs: int = Query(10, ge=1)):
        m: JobMatcher = state["matcher"]
        try:
            if number_of_jobs > len(m):
                raise HTTPException(422, f"number_of_jobs must be between 1 and {len(m)}")
            if not (cv.filename or "").lower().endswith(".pdf"):
                raise HTTPException(415, "Please upload a PDF file")

            data = cv.file.read(config.MAX_UPLOAD_BYTES + 1)
            if len(data) > config.MAX_UPLOAD_BYTES:
                raise HTTPException(413, "File too large")
            try:
                with stage("pdf.extract", bytes=len(data)):
                    cv_text = extract_text_from_pdf(data)
            except InvalidPDFError as exc:
                raise HTTPException(400, str(exc)) from exc
            if not cv_text:
                raise HTTPException(422, "No text found in the PDF (is it a scanned image?)")
            CV_CHARS.observe(len(cv_text))

            with stage("cv.summarize", summarizer=type(state["summarizer"]).__name__):
                summary = state["summarizer"](cv_text)
            with stage("jobs.rank", jobs=len(m), top_n=number_of_jobs, semantic=m.embedder is not None):
                results = m.rank(summary, number_of_jobs)
        except HTTPException as exc:
            PREDICTIONS.labels(f"rejected_{exc.status_code}").inc()
            raise
        except Exception:
            PREDICTIONS.labels("error").inc()
            raise
        PREDICTIONS.labels("ok").inc()
        if results:
            TOP_SCORE.observe(results[0]["score"])
        return {"summary": summary, "prediction": results}

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
telemetry.setup_tracing("jobmatcher-api")
app = create_app()
