"""Table shapes and the row mapping between our types and columns.

Spans go to Parquet partitioned by harness_ref; everything else is a duckdb
table. Nested fields are stored as JSON text in a VARCHAR rather than as duckdb
STRUCTs, because the pydantic model is the authority on their shape and a struct
would have to be migrated every time a type gains a field.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

from harnessgrad.ledger._native import pa
from harnessgrad.types import (
    ComponentKind,
    FailureCode,
    FlipProvenance,
    FlipRecord,
    ProbeResult,
    Span,
    Split,
    Trace,
    Verdict,
)

__all__ = [
    "DDL",
    "SPAN_SCHEMA",
    "TABLES",
    "check_harness_ref",
    "flip_row",
    "probe_row",
    "span_rows",
    "trace_content_key",
    "trace_row",
    "verdict_row",
]

# Hive partition directories carry this value verbatim, so it has to be a plain
# path segment. Git refs and the mock harness digest already are.
_REF_RE = re.compile(r"^[A-Za-z0-9._-]{1,200}$")

TABLES = ("traces", "spans", "verdicts", "verdicts_quarantine", "flips", "probes")

SPAN_SCHEMA = pa.schema(
    [
        ("trace_id", pa.string()),
        ("task_id", pa.string()),
        ("span_id", pa.string()),
        ("parent_id", pa.string()),
        ("t", pa.int64()),
        ("kind", pa.string()),
        ("prefix_hash", pa.string()),
        ("n_components", pa.int32()),
        ("mass_bytes", pa.int64()),
        ("mass_json", pa.string()),
        ("span_json", pa.string()),
        # Last, because hive partition columns come back last from read_parquet.
        ("harness_ref", pa.string()),
    ]
)

DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS traces (
        content_key TEXT PRIMARY KEY,
        trace_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        harness_ref TEXT NOT NULL,
        seed BIGINT NOT NULL,
        split TEXT NOT NULL,
        run_id TEXT NOT NULL DEFAULT '',
        n_spans INTEGER NOT NULL,
        body_hash TEXT NOT NULL,
        metrics TEXT NOT NULL DEFAULT '{}',
        immutables_checksum TEXT NOT NULL DEFAULT '{}',
        created_at TIMESTAMP NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS verdicts (
        trace_id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        harness_ref TEXT NOT NULL,
        split TEXT NOT NULL,
        run_id TEXT NOT NULL DEFAULT '',
        reward DOUBLE NOT NULL,
        passed BOOLEAN NOT NULL,
        n_failing INTEGER NOT NULL,
        n_invariant_violations INTEGER NOT NULL,
        objectives TEXT NOT NULL DEFAULT '{}',
        checks TEXT NOT NULL DEFAULT '[]',
        feedback TEXT NOT NULL DEFAULT '',
        signature TEXT NOT NULL DEFAULT '',
        signature_verified BOOLEAN NOT NULL,
        created_at TIMESTAMP NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS verdicts_quarantine (
        trace_id TEXT NOT NULL,
        task_id TEXT NOT NULL,
        harness_ref TEXT NOT NULL,
        split TEXT NOT NULL,
        run_id TEXT NOT NULL DEFAULT '',
        reward DOUBLE NOT NULL,
        passed BOOLEAN NOT NULL,
        n_failing INTEGER NOT NULL,
        n_invariant_violations INTEGER NOT NULL,
        objectives TEXT NOT NULL DEFAULT '{}',
        checks TEXT NOT NULL DEFAULT '[]',
        feedback TEXT NOT NULL DEFAULT '',
        signature TEXT NOT NULL DEFAULT '',
        signature_verified BOOLEAN NOT NULL,
        reason TEXT NOT NULL,
        created_at TIMESTAMP NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS flips (
        id TEXT PRIMARY KEY,
        provenance TEXT NOT NULL,
        component_id TEXT NOT NULL,
        component_kind TEXT NOT NULL,
        intervention_kind TEXT NOT NULL,
        task_id TEXT NOT NULL,
        split TEXT NOT NULL,
        harness_ref TEXT NOT NULL,
        seed BIGINT NOT NULL,
        before_passed BOOLEAN NOT NULL,
        after_passed BOOLEAN NOT NULL,
        before_reward DOUBLE NOT NULL,
        after_reward DOUBLE NOT NULL,
        mass_bytes BIGINT NOT NULL,
        failure_code TEXT,
        run_id TEXT NOT NULL DEFAULT '',
        flipped BOOLEAN NOT NULL,
        direction TEXT NOT NULL,
        created_at TIMESTAMP NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS probes (
        id TEXT PRIMARY KEY,
        intervention_key TEXT NOT NULL,
        component_id TEXT NOT NULL,
        intervention_kind TEXT NOT NULL,
        at_span TEXT,
        task_id TEXT NOT NULL,
        seed BIGINT NOT NULL,
        run_id TEXT NOT NULL DEFAULT '',
        baseline_passed BOOLEAN NOT NULL,
        probe_passed BOOLEAN NOT NULL,
        baseline_reward DOUBLE NOT NULL,
        probe_reward DOUBLE NOT NULL,
        baseline_trace_id TEXT NOT NULL DEFAULT '',
        probe_trace_id TEXT NOT NULL DEFAULT '',
        divergence_t INTEGER,
        replayed_fraction DOUBLE NOT NULL,
        cost_rollouts DOUBLE NOT NULL,
        flipped BOOLEAN NOT NULL,
        payload TEXT,
        created_at TIMESTAMP NOT NULL
    )
    """,
)


def to_db_time(moment: datetime | None = None) -> datetime:
    """duckdb only decodes TIMESTAMPTZ through pytz, which we do not depend on.

    So every column is a naive TIMESTAMP holding UTC, and the tzinfo is put back
    on the way out.
    """
    value = moment or datetime.now(UTC)
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


def from_db_time(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def check_harness_ref(harness_ref: str) -> str:
    if not _REF_RE.match(harness_ref):
        raise ValueError(
            f"harness_ref {harness_ref!r} is not a usable partition name; "
            "expected letters, digits, dot, dash or underscore"
        )
    return harness_ref


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def trace_content_key(harness_ref: str, task_id: str, seed: int) -> str:
    """Identity of a rollout. Two rollouts with this key are the same experiment."""
    return hashlib.sha256(f"{harness_ref}|{task_id}|{seed}".encode()).hexdigest()[:32]


def trace_body_hash(trace: Trace) -> str:
    body = trace.model_dump(mode="json")
    return hashlib.sha256(_dumps(body).encode()).hexdigest()


def trace_row(trace: Trace, split: Split, run_id: str) -> list[Any]:
    check_harness_ref(trace.harness_ref)
    return [
        trace_content_key(trace.harness_ref, trace.task_id, trace.seed),
        trace.trace_id,
        trace.task_id,
        trace.harness_ref,
        trace.seed,
        split.value,
        run_id,
        len(trace.spans),
        trace_body_hash(trace),
        _dumps(trace.metrics),
        _dumps(trace.immutables_checksum),
        to_db_time(),
    ]


def span_rows(trace: Trace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for span in trace.spans:
        mass = span.mass()
        rows.append(
            {
                "trace_id": trace.trace_id,
                "task_id": trace.task_id,
                "span_id": span.span_id,
                "parent_id": span.parent_id,
                "t": span.t,
                "kind": span.kind,
                "prefix_hash": span.prefix_hash,
                "n_components": len(mass),
                "mass_bytes": sum(mass.values()),
                "mass_json": _dumps(mass),
                "span_json": span.model_dump_json(),
                "harness_ref": trace.harness_ref,
            }
        )
    return rows


def span_from_row(span_json: str) -> Span:
    return Span.model_validate_json(span_json)


def verdict_row(
    verdict: Verdict,
    *,
    trace_id: str,
    task_id: str,
    harness_ref: str,
    split: Split,
    run_id: str,
    verified: bool,
) -> list[Any]:
    return [
        trace_id,
        task_id,
        harness_ref,
        split.value,
        run_id,
        verdict.reward,
        verdict.passed,
        len(verdict.failing_checks()),
        len(verdict.invariant_violations()),
        _dumps(verdict.model_dump(mode="json")["objectives"]),
        _dumps(verdict.model_dump(mode="json")["checks"]),
        verdict.feedback,
        verdict.signature,
        verified,
        to_db_time(),
    ]


def verdict_from_row(row: tuple[Any, ...]) -> Verdict:
    """Columns 5, 9, 10, 11, 12 of the verdicts table, in declaration order."""
    return Verdict(
        reward=float(row[5]),
        objectives=json.loads(row[9]),
        checks=json.loads(row[10]),
        feedback=str(row[11]),
        signature=str(row[12]),
    )


def flip_row(record: FlipRecord) -> list[Any]:
    return [
        record.id,
        record.provenance.value,
        record.component_id,
        record.component_kind.value,
        record.intervention_kind,
        record.task_id,
        record.split.value,
        record.harness_ref,
        record.seed,
        record.before_passed,
        record.after_passed,
        record.before_reward,
        record.after_reward,
        record.mass_bytes,
        record.failure_code.value if record.failure_code else None,
        record.run_id,
        record.flipped,
        record.direction,
        to_db_time(record.created_at),
    ]


def flip_from_row(row: tuple[Any, ...]) -> FlipRecord:
    return FlipRecord(
        id=str(row[0]),
        provenance=FlipProvenance(row[1]),
        component_id=str(row[2]),
        component_kind=ComponentKind(row[3]),
        intervention_kind=row[4],
        task_id=str(row[5]),
        split=Split(row[6]),
        harness_ref=str(row[7]),
        seed=int(row[8]),
        before_passed=bool(row[9]),
        after_passed=bool(row[10]),
        before_reward=float(row[11]),
        after_reward=float(row[12]),
        mass_bytes=int(row[13]),
        failure_code=FailureCode(row[14]) if row[14] else None,
        run_id=str(row[15]),
        created_at=from_db_time(row[18]),
    )


def probe_id(result: ProbeResult, run_id: str) -> str:
    raw = f"{run_id}|{result.intervention.key}|{result.task_id}|{result.seed}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def probe_row(result: ProbeResult, run_id: str) -> list[Any]:
    return [
        probe_id(result, run_id),
        result.intervention.key,
        result.intervention.component_id,
        result.intervention.kind,
        result.intervention.at_span,
        result.task_id,
        result.seed,
        run_id,
        result.baseline_passed,
        result.probe_passed,
        result.baseline_reward,
        result.probe_reward,
        result.baseline_trace_id,
        result.probe_trace_id,
        result.divergence_t,
        result.replayed_fraction,
        result.cost_rollouts,
        result.flipped,
        result.intervention.payload,
        to_db_time(),
    ]
