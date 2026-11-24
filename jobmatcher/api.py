"""FastAPI backend.

Run:  uvicorn jobmatcher.api:app            (from the repo root)
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, UploadFile

from . import __version__, config
from .matching import JobMatcher
from .pdf import InvalidPDFError, extract_text_from_pdf
from .summarizer import BartSummarizer, Summarizer, make_summarizer

log = logging.getLogger("jobmatcher")


def build_matcher() -> JobMatcher:
    embedder = None
    if config.EMBEDDING_MODEL.lower() != "none":
        try:
            from .embeddings import Embedder

            embedder = Embedder(config.EMBEDDING_MODEL)
            embedder.load()
        except Exception as exc:  # torch / sentence-transformers missing or model download failed
            log.warning("Semantic model unavailable (%s); using keyword matching only", exc)
            embedder = None
    m = JobMatcher.from_csv(config.JOBS_CSV, embedder=embedder,
                            semantic_weight=config.SEMANTIC_WEIGHT, cache_dir=config.CACHE_DIR)
    log.info("Loaded %d jobs from %s (semantic=%s)", len(m), config.JOBS_CSV, embedder is not None)
    return m


def create_app(matcher: JobMatcher | None = None, summarizer: Summarizer | None = None) -> FastAPI:
    state: dict = {"matcher": matcher, "summarizer": summarizer}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["matcher"] is None:
            state["matcher"] = build_matcher()
        if state["summarizer"] is None:
            state["summarizer"] = make_summarizer(config.SUMMARIZER, config.SUMMARIZER_MODEL)
        if isinstance(state["summarizer"], BartSummarizer):
            # warm the model in the background so startup stays fast (as the original app did)
            threading.Thread(target=state["summarizer"].load, daemon=True).start()
        yield

    app = FastAPI(title="JobMatcher", version=__version__, lifespan=lifespan)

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

    # Plain `def` (not async): FastAPI runs it in a worker thread, so the slow model call
    # does not block other requests.
    @app.post("/prediction")
    def prediction(cv: UploadFile, number_of_jobs: int = Query(10, ge=1)):
        m: JobMatcher = state["matcher"]
        if number_of_jobs > len(m):
            raise HTTPException(422, f"number_of_jobs must be between 1 and {len(m)}")
        if not (cv.filename or "").lower().endswith(".pdf"):
            raise HTTPException(415, "Please upload a PDF file")

        data = cv.file.read(config.MAX_UPLOAD_BYTES + 1)
        if len(data) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File too large")
        try:
            text = extract_text_from_pdf(data)
        except InvalidPDFError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not text:
            raise HTTPException(422, "No text found in the PDF (is it a scanned image?)")

        summary = state["summarizer"](text)
        return {"summary": summary, "prediction": m.rank(summary, number_of_jobs)}

    return app


app = create_app()
