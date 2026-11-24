"""Observability: OpenTelemetry traces + Prometheus metrics.

Traces are exported over OTLP/HTTP when OTEL_EXPORTER_OTLP_ENDPOINT is set (in Docker it points
at the OpenTelemetry Collector, which forwards to Jaeger). Without it, tracing is a no-op.
Metrics are plain prometheus_client objects served by the API at /metrics.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager

from opentelemetry import trace
from prometheus_client import Counter, Gauge, Histogram

log = logging.getLogger("jobmatcher.telemetry")
tracer = trace.get_tracer("jobmatcher")

_configured = False


def setup_tracing(service_name: str) -> bool:
    """Install the OTLP exporter once per process. Returns True if traces are being exported."""
    global _configured
    if _configured:
        return True
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint or os.environ.get("OTEL_SDK_DISABLED", "").lower() == "true":
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", service_name),
                                "service.namespace": "jobmatcher"})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))  # reads OTEL_* env vars
    trace.set_tracer_provider(provider)

    from opentelemetry.instrumentation.requests import RequestsInstrumentor

    RequestsInstrumentor().instrument()
    _configured = True
    log.info("OpenTelemetry tracing -> %s", endpoint)
    return True


def instrument_engine(engine) -> None:
    if _configured:
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

        SQLAlchemyInstrumentor().instrument(engine=engine)


def instrument_app(app) -> None:
    if _configured:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, excluded_urls="metrics,health,ready")


def shutdown() -> None:
    provider = trace.get_tracer_provider()
    if hasattr(provider, "shutdown"):
        provider.shutdown()  # flush pending spans (important for the short-lived scraper CLI)


# ---------------- Prometheus metrics ----------------

HTTP_REQUESTS = Counter("jobmatcher_http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram("jobmatcher_http_request_duration_seconds", "HTTP request latency",
                         ["method", "route"], buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60))
PREDICTIONS = Counter("jobmatcher_predictions_total", "CV match requests by outcome", ["outcome"])
STAGE_SECONDS = Histogram("jobmatcher_stage_duration_seconds", "Time per CV processing stage", ["stage"],
                          buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30))
CV_CHARS = Histogram("jobmatcher_cv_text_chars", "Characters of text extracted from uploaded CVs",
                     buckets=(500, 1000, 2000, 4000, 8000, 16000, 32000))
TOP_SCORE = Histogram("jobmatcher_top_match_score", "Score of the best match per request",
                      buckets=(0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))
JOBS_LOADED = Gauge("jobmatcher_jobs_loaded", "Jobs held in the matcher's in-memory index")
RELOADS = Counter("jobmatcher_index_reloads_total", "Times the job index was rebuilt from the database")
SEMANTIC_ENABLED = Gauge("jobmatcher_semantic_matching_enabled", "1 if the embedding model is active")


@contextmanager
def stage(name: str, **attrs):
    """Time a pipeline stage as both a trace span and a Prometheus histogram observation."""
    start = time.perf_counter()
    with tracer.start_as_current_span(name, attributes=attrs) as span:
        try:
            yield span
        finally:
            STAGE_SECONDS.labels(name).observe(time.perf_counter() - start)
