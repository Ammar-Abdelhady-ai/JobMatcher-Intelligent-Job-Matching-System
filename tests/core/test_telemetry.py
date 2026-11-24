import pytest

from jobmatcher.core import telemetry
from jobmatcher.api.summarizer import BartSummarizer, PassthroughSummarizer, make_summarizer


def test_make_summarizer():
    assert isinstance(make_summarizer("none", "x"), PassthroughSummarizer)
    assert isinstance(make_summarizer("bart", "x"), BartSummarizer)  # lazy: no download here
    with pytest.raises(ValueError):
        make_summarizer("gpt", "x")


def test_bart_chunks_in_order_and_joins(monkeypatch):
    """No model download: a fake pipeline checks chunking/ordering/joining logic."""

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": text.split()}

        def decode(self, ids):
            return " ".join(ids)

    class Pipe:
        tokenizer = Tok()

        def __call__(self, parts, **kw):
            assert kw["truncation"] is True
            return [{"summary_text": f"<{p.split()[0]}>"} for p in parts]

    s = BartSummarizer(chunk_tokens=3)
    s._pipe = Pipe()
    assert s("a b c d e f g") == "<a> <d> <g>"  # in original order, every chunk covered
    assert s("   ") == ""


def test_tracing_off_without_endpoint(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.setattr(telemetry, "_configured", False)
    assert telemetry.setup_tracing("test") is False


def test_stage_records_histogram_even_on_error():
    from prometheus_client import REGISTRY

    def count():
        return REGISTRY.get_sample_value("jobmatcher_stage_duration_seconds_count", {"stage": "unit.test"}) or 0

    before = count()
    with telemetry.stage("unit.test"):
        pass
    with pytest.raises(ZeroDivisionError):
        with telemetry.stage("unit.test"):
            1 / 0
    assert count() - before == 2


def test_tracing_exports_spans(monkeypatch):
    """With an SDK provider, pipeline stages produce named spans with attributes."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", provider.get_tracer("test"))
    with telemetry.stage("jobs.rank", top_n=5):
        pass
    (span,) = exporter.get_finished_spans()
    assert span.name == "jobs.rank" and span.attributes["top_n"] == 5
