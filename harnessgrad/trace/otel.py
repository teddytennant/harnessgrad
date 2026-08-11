"""OTel export and ingest.

Existing deployments already emit spans. Re-collecting a trace to attribute it
would rule out every trace anyone already has, so the schema round-trips through
plain OTel attributes and nothing else.

Provenance rides as three parallel arrays rather than a JSON blob, because OTel
attribute values have to be scalars or homogeneous sequences and a collector that
can filter on `harnessgrad.provenance.component_id` is worth more than one that
stores an opaque string. Requests and responses are JSON strings; they are free
shaped, so there is no honest alternative.

Ingesting foreign spans works in `strict=False` mode and gives back a trace with
no provenance at all. That is the cheap on-ramp and it is not the valuable one:
without the provenance-emitting renderer the structural prior degrades to
whole-harness credit, which is the thing this framework exists to stop doing.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

from opentelemetry import trace as otel_trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from harnessgrad.types import ContextSegment, Span, SpanKind, Trace

__all__ = [
    "ATTR",
    "OtelIngestError",
    "export_spans",
    "from_otel",
    "to_readable_spans",
]


class _Attrs:
    """Attribute names, in one place, because ingest and export must agree."""

    trace_id = "harnessgrad.trace_id"
    task_id = "harnessgrad.task_id"
    harness_ref = "harnessgrad.harness_ref"
    seed = "harnessgrad.seed"
    carrier = "harnessgrad.trace.carrier"

    span_id = "harnessgrad.span_id"
    parent_id = "harnessgrad.parent_id"
    t = "harnessgrad.t"
    kind = "harnessgrad.kind"
    prefix_hash = "harnessgrad.prefix_hash"
    request = "harnessgrad.request"
    response = "harnessgrad.response"

    prov_start = "harnessgrad.provenance.start"
    prov_end = "harnessgrad.provenance.end"
    prov_component = "harnessgrad.provenance.component_id"

    metric_prefix = "harnessgrad.metric."
    trace_metric_prefix = "harnessgrad.trace.metric."
    immutable_prefix = "harnessgrad.immutable."


ATTR = _Attrs()

_SPAN_KINDS: frozenset[str] = frozenset(
    {"model_call", "tool_call", "middleware", "judge", "env", "memory"}
)

# One logical step per millisecond. Keeps t orderings visible in a trace viewer
# without pretending we recorded real durations.
_STEP_NS = 1_000_000


class OtelIngestError(ValueError):
    """A span did not carry the attributes ingest needs, and strict mode was on."""


def export_spans(
    trace: Trace, tracer: otel_trace.Tracer, *, base_time_ns: int | None = None
) -> None:
    """Emit a trace into a caller-owned tracer, parents before children."""
    base = time.time_ns() if base_time_ns is None else base_time_ns
    carrier_id = _carrier_id(trace)
    contexts: dict[str, Context] = {}

    for span in _emission_order(trace):
        parent_ctx = contexts.get(span.parent_id) if span.parent_id else None
        attributes = _span_attributes(trace, span, is_carrier=span.span_id == carrier_id)
        start = base + span.t * _STEP_NS
        otel_span = tracer.start_span(
            span.span_id,
            context=parent_ctx,
            attributes=attributes,
            start_time=start,
        )
        contexts[span.span_id] = otel_trace.set_span_in_context(otel_span)
        otel_span.end(end_time=start + _STEP_NS)


def to_readable_spans(trace: Trace, *, base_time_ns: int = 0) -> tuple[ReadableSpan, ...]:
    """Export through a private in-memory pipeline. The round-trip path."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    export_spans(trace, provider.get_tracer("harnessgrad.trace"), base_time_ns=base_time_ns)
    provider.shutdown()
    return exporter.get_finished_spans()


def from_otel(spans: Iterable[ReadableSpan], *, strict: bool = True) -> Trace:
    """Rebuild a Trace. In strict mode a missing attribute is an error, not a default."""
    collected = list(spans)
    if not collected:
        raise OtelIngestError("no spans to ingest")

    rebuilt: list[Span] = []
    trace_fields: dict[str, Any] = {}
    trace_metrics: dict[str, float] = {}
    immutables: dict[str, str] = {}

    for index, raw in enumerate(collected):
        attrs: Mapping[str, Any] = raw.attributes or {}
        rebuilt.append(_span_from_attributes(raw, attrs, index, strict=strict))
        for key, value in attrs.items():
            if key.startswith(ATTR.trace_metric_prefix):
                trace_metrics[key[len(ATTR.trace_metric_prefix) :]] = float(value)
            elif key.startswith(ATTR.immutable_prefix):
                immutables[key[len(ATTR.immutable_prefix) :]] = str(value)
        for field, attr in (
            ("trace_id", ATTR.trace_id),
            ("task_id", ATTR.task_id),
            ("harness_ref", ATTR.harness_ref),
        ):
            if attr in attrs:
                trace_fields[field] = str(attrs[attr])
        if ATTR.seed in attrs:
            trace_fields["seed"] = int(attrs[ATTR.seed])

    missing = [f for f in ("trace_id", "task_id", "harness_ref") if f not in trace_fields]
    if missing:
        if strict:
            raise OtelIngestError(f"no span carried {', '.join(missing)}")
        ctx = collected[0].get_span_context()
        fallback = "unknown" if ctx is None else format(ctx.trace_id, "032x")
        trace_fields.setdefault("trace_id", fallback)
        trace_fields.setdefault("task_id", "")
        trace_fields.setdefault("harness_ref", "")

    rebuilt.sort(key=lambda s: s.t)
    return Trace(
        spans=rebuilt,
        metrics=trace_metrics,
        immutables_checksum=immutables,
        **trace_fields,
    )


# -- internals -------------------------------------------------------------


def _carrier_id(trace: Trace) -> str:
    """Trace level fields go on one span. The root if there is one, else the earliest."""
    ordered = trace.ordered()
    for span in ordered:
        if span.parent_id is None:
            return span.span_id
    return ordered[0].span_id if ordered else ""


def _emission_order(trace: Trace) -> list[Span]:
    """Parents first, so a child can be started inside its parent's context."""
    remaining = trace.ordered()
    done: set[str] = set()
    out: list[Span] = []
    while remaining:
        deferred: list[Span] = []
        for span in remaining:
            if span.parent_id is None or span.parent_id in done:
                out.append(span)
                done.add(span.span_id)
            else:
                deferred.append(span)
        if len(deferred) == len(remaining):
            # Dangling or cyclic parent ids. Emit flat and let parent_id speak.
            out.extend(deferred)
            break
        remaining = deferred
    return out


def _span_attributes(trace: Trace, span: Span, *, is_carrier: bool) -> dict[str, Any]:
    attrs: dict[str, Any] = {
        ATTR.trace_id: trace.trace_id,
        ATTR.task_id: trace.task_id,
        ATTR.harness_ref: trace.harness_ref,
        ATTR.seed: trace.seed,
        ATTR.span_id: span.span_id,
        ATTR.t: span.t,
        ATTR.kind: span.kind,
        ATTR.prefix_hash: span.prefix_hash,
    }
    if span.parent_id is not None:
        attrs[ATTR.parent_id] = span.parent_id
    if span.provenance:
        attrs[ATTR.prov_start] = [s.start for s in span.provenance]
        attrs[ATTR.prov_end] = [s.end for s in span.provenance]
        attrs[ATTR.prov_component] = [s.component_id for s in span.provenance]
    if span.request is not None:
        attrs[ATTR.request] = json.dumps(span.request, sort_keys=True)
    if span.response is not None:
        attrs[ATTR.response] = json.dumps(span.response, sort_keys=True)
    for name, value in span.metrics.items():
        attrs[f"{ATTR.metric_prefix}{name}"] = value
    if is_carrier:
        attrs[ATTR.carrier] = True
        for name, value in trace.metrics.items():
            attrs[f"{ATTR.trace_metric_prefix}{name}"] = value
        for name, digest in trace.immutables_checksum.items():
            attrs[f"{ATTR.immutable_prefix}{name}"] = digest
    return attrs


def _span_from_attributes(
    raw: ReadableSpan, attrs: Mapping[str, Any], index: int, *, strict: bool
) -> Span:
    if strict:
        missing = [a for a in (ATTR.span_id, ATTR.t, ATTR.kind) if a not in attrs]
        if missing:
            raise OtelIngestError(f"span {raw.name!r} is missing {', '.join(missing)}")

    span_id = str(attrs.get(ATTR.span_id) or _fallback_span_id(raw))
    parent_id = attrs.get(ATTR.parent_id)
    if parent_id is None and raw.parent is not None:
        parent_id = format(raw.parent.span_id, "016x")

    kind = str(attrs.get(ATTR.kind, "env"))
    if kind not in _SPAN_KINDS:
        if strict:
            raise OtelIngestError(f"span {span_id!r} has unknown kind {kind!r}")
        kind = "env"

    metrics = {
        key[len(ATTR.metric_prefix) :]: float(value)
        for key, value in attrs.items()
        if key.startswith(ATTR.metric_prefix)
    }
    return Span(
        span_id=span_id,
        parent_id=None if parent_id is None else str(parent_id),
        t=int(attrs.get(ATTR.t, index)),
        kind=cast(SpanKind, kind),
        provenance=_provenance_from_attributes(attrs, span_id, strict=strict),
        request=_json_attr(attrs.get(ATTR.request)),
        response=_json_attr(attrs.get(ATTR.response)),
        prefix_hash=str(attrs.get(ATTR.prefix_hash, "")),
        metrics=metrics,
    )


def _provenance_from_attributes(
    attrs: Mapping[str, Any], span_id: str, *, strict: bool
) -> list[ContextSegment]:
    starts = cast(Sequence[int], attrs.get(ATTR.prov_start, ()))
    ends = cast(Sequence[int], attrs.get(ATTR.prov_end, ()))
    cids = cast(Sequence[str], attrs.get(ATTR.prov_component, ()))
    if not (len(starts) == len(ends) == len(cids)):
        if strict:
            raise OtelIngestError(f"span {span_id!r} has ragged provenance arrays")
        return []
    return [
        ContextSegment(int(a), int(b), str(c)) for a, b, c in zip(starts, ends, cids, strict=True)
    ]


def _fallback_span_id(raw: ReadableSpan) -> str:
    ctx = raw.get_span_context()
    return raw.name if ctx is None else format(ctx.span_id, "016x")


def _json_attr(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    return cast("dict[str, Any]", json.loads(str(value)))
