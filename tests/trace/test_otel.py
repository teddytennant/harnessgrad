from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from harnessgrad.env.mock import MockEnvironment, default_harness, default_suite
from harnessgrad.trace.otel import ATTR, OtelIngestError, export_spans, from_otel, to_readable_spans
from harnessgrad.types import ContextSegment, Span, Trace


def _trace() -> Trace:
    return Trace(
        trace_id="ref:task:0",
        task_id="task",
        harness_ref="ref",
        seed=7,
        spans=[
            Span(span_id="root", t=0, kind="env", request={"prompt": "hi"}),
            Span(
                span_id="m",
                parent_id="root",
                t=1,
                kind="model_call",
                provenance=[
                    ContextSegment(0, 10, "system_rules:core"),
                    ContextSegment(10, 25, "skill:refund_policy"),
                ],
                request={"prompt": "rendered"},
                response={"satisfied": True, "tool": None},
                prefix_hash="abc123",
                metrics={"bytes": 25.0, "satisfied": 1.0},
            ),
        ],
        metrics={"tokens": 6.25, "divergence_t": -1.0},
        immutables_checksum={"verifier": "mock-verifier-v1"},
    )


def test_round_trip_is_lossless() -> None:
    original = _trace()
    rebuilt = from_otel(to_readable_spans(original))
    assert rebuilt.model_dump() == original.model_dump()


async def test_a_real_mock_trace_round_trips() -> None:
    env = MockEnvironment()
    suite = default_suite()
    original = await env.rollout(default_harness(), suite.get("airline-002"), seed=2)
    rebuilt = from_otel(to_readable_spans(original))
    assert rebuilt.model_dump() == original.model_dump()
    assert rebuilt.mass() == original.mass()


def test_provenance_travels_as_queryable_arrays() -> None:
    spans = {s.name: s for s in to_readable_spans(_trace())}
    attrs = spans["m"].attributes or {}
    assert list(cast(Sequence[str], attrs[ATTR.prov_component])) == [
        "system_rules:core",
        "skill:refund_policy",
    ]
    assert list(cast(Sequence[int], attrs[ATTR.prov_start])) == [0, 10]
    assert list(cast(Sequence[int], attrs[ATTR.prov_end])) == [10, 25]


def test_metrics_are_separate_attributes_not_a_blob() -> None:
    spans = {s.name: s for s in to_readable_spans(_trace())}
    attrs = spans["m"].attributes or {}
    assert attrs[f"{ATTR.metric_prefix}bytes"] == 25.0
    assert attrs[f"{ATTR.metric_prefix}satisfied"] == 1.0
    # Span metrics live on the span, trace metrics on the carrier, and the two
    # prefixes must not shadow each other or ingest folds them together.
    assert not ATTR.trace_metric_prefix.startswith(ATTR.metric_prefix)
    assert f"{ATTR.trace_metric_prefix}tokens" not in attrs


def test_trace_level_fields_ride_on_the_root_span() -> None:
    spans = {s.name: s for s in to_readable_spans(_trace())}
    root = spans["root"].attributes or {}
    child = spans["m"].attributes or {}
    assert root[ATTR.carrier] is True
    assert root[f"{ATTR.trace_metric_prefix}tokens"] == 6.25
    assert root[f"{ATTR.immutable_prefix}verifier"] == "mock-verifier-v1"
    assert ATTR.carrier not in child


def test_otel_parentage_matches_our_parent_ids() -> None:
    spans = {s.name: s for s in to_readable_spans(_trace())}
    root_ctx = spans["root"].get_span_context()
    assert spans["root"].parent is None
    assert spans["m"].parent is not None
    assert root_ctx is not None
    assert spans["m"].parent.span_id == root_ctx.span_id


def test_start_times_order_by_t() -> None:
    spans = to_readable_spans(_trace(), base_time_ns=0)
    by_name = {s.name: s for s in spans}
    assert by_name["root"].start_time is not None
    assert by_name["m"].start_time is not None
    assert by_name["root"].start_time < by_name["m"].start_time


def test_export_into_a_caller_owned_tracer() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    export_spans(_trace(), provider.get_tracer("test"), base_time_ns=0)
    provider.shutdown()
    assert from_otel(exporter.get_finished_spans()).task_id == "task"


def test_ingesting_nothing_is_an_error() -> None:
    with pytest.raises(OtelIngestError, match="no spans"):
        from_otel([])


def test_strict_ingest_rejects_foreign_spans() -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("someone-elses-agent")
    with tracer.start_as_current_span("llm.call"):
        pass
    provider.shutdown()

    with pytest.raises(OtelIngestError, match="missing"):
        from_otel(exporter.get_finished_spans())


def test_lenient_ingest_accepts_foreign_spans_with_no_provenance() -> None:
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("someone-elses-agent")
    with tracer.start_as_current_span("llm.call"), tracer.start_as_current_span("tool.call"):
        pass
    provider.shutdown()

    rebuilt = from_otel(exporter.get_finished_spans(), strict=False)
    assert len(rebuilt.spans) == 2
    assert rebuilt.task_id == ""
    # The cheap on-ramp gives you a trace and no mask, which is not the valuable path.
    assert rebuilt.mass() == {}
    assert all(s.kind == "env" for s in rebuilt.spans)


def test_dangling_parent_ids_still_export() -> None:
    trace = Trace(
        trace_id="t",
        task_id="task",
        harness_ref="ref",
        spans=[Span(span_id="orphan", parent_id="gone", t=1, kind="model_call")],
    )
    rebuilt = from_otel(to_readable_spans(trace))
    assert rebuilt.spans[0].parent_id == "gone"
