"""One database file plus its Parquet span partition.

A Store is a single physical partition of the ledger. The public and private
partitions are two Stores with no connection between them, which is why the
isolation argument can be made from file modes instead of from reading code.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.ledger._native import duckdb, pa, pq
from harnessgrad.ledger.schema import (
    DDL,
    SPAN_SCHEMA,
    check_harness_ref,
    flip_from_row,
    flip_row,
    from_db_time,
    probe_row,
    span_rows,
    to_db_time,
    trace_body_hash,
    trace_content_key,
    trace_row,
    verdict_from_row,
    verdict_row,
)
from harnessgrad.types import (
    FlipProvenance,
    FlipRecord,
    Intervention,
    InterventionKind,
    ProbeResult,
    Span,
    Split,
    Trace,
    Verdict,
    verify_verdict,
)

__all__ = [
    "DIR_MODE_PRIVATE",
    "FILE_MODE_PRIVATE",
    "FlipStat",
    "LedgerConflictError",
    "QuarantinedVerdict",
    "RunSummary",
    "Store",
    "harden",
    "merged_flip_stats",
]

DIR_MODE_PRIVATE = 0o700
FILE_MODE_PRIVATE = 0o600

_GROUPABLE = frozenset(
    {
        "component_id",
        "component_kind",
        "intervention_kind",
        "provenance",
        "split",
        "harness_ref",
        "run_id",
        "task_id",
        "failure_code",
        "direction",
    }
)


class LedgerConflictError(RuntimeError):
    """Same (harness_ref, task_id, seed), different trace. The environment drifted."""


class FlipStat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    keys: dict[str, str] = Field(default_factory=dict)
    n: int
    n_flipped: int
    n_fixes: int
    n_regressions: int

    @property
    def flip_rate(self) -> float:
        return self.n_flipped / self.n if self.n else 0.0


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    n_traces: int
    n_verdicts: int
    n_flips: int
    n_probes: int
    first_seen: datetime | None = None
    last_seen: datetime | None = None


class QuarantinedVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    task_id: str
    harness_ref: str
    split: Split
    run_id: str
    reason: str
    verdict: Verdict


def harden(root: Path) -> None:
    """Clamp a private tree to owner-only. Parquet writers do not honour our umask."""
    if not root.exists():
        return
    os.chmod(root, DIR_MODE_PRIVATE)
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames:
            os.chmod(Path(dirpath) / name, DIR_MODE_PRIVATE)
        for name in filenames:
            os.chmod(Path(dirpath) / name, FILE_MODE_PRIVATE)


@dataclass(frozen=True)
class _Filters:
    """Column filters shared by the flip and probe queries."""

    clauses: list[str]
    params: list[Any]

    def where(self) -> str:
        return f" WHERE {' AND '.join(self.clauses)}" if self.clauses else ""


class Store:
    """A duckdb file, a Parquet span root, and the queries over both."""

    def __init__(
        self,
        root: Path | str,
        *,
        db_name: str = "ledger.duckdb",
        private: bool = False,
        hmac_key: bytes | None = None,
    ) -> None:
        self.root = Path(root)
        self.private = private
        self.hmac_key = hmac_key
        self.db_path = self.root / db_name
        self.spans_root = self.root / "parquet" / "spans"
        self.cache_hits = 0

        self.root.mkdir(parents=True, exist_ok=True)
        self.spans_root.mkdir(parents=True, exist_ok=True)
        if private:
            harden(self.root)

        self._con = duckdb.connect(str(self.db_path))
        for statement in DDL:
            self._con.execute(statement)
        self._con.execute(
            "CREATE TABLE IF NOT EXISTS _spans_empty ("
            "trace_id TEXT, task_id TEXT, span_id TEXT, parent_id TEXT, t BIGINT, kind TEXT, "
            "prefix_hash TEXT, n_components INTEGER, mass_bytes BIGINT, mass_json TEXT, "
            "span_json TEXT, harness_ref TEXT)"
        )
        self._refresh_spans_view()
        if private:
            harden(self.root)

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._con.close()
        if self.private:
            # duckdb drops a write-ahead log next to the database file, and it is
            # created with the process umask rather than ours.
            harden(self.root)

    @property
    def connection(self) -> Any:
        return self._con

    def sql(self, query: str, params: Sequence[Any] | None = None) -> list[tuple[Any, ...]]:
        """Escape hatch for reports. Rows come back as plain tuples."""
        rows = self._con.execute(query, list(params or [])).fetchall()
        return [tuple(r) for r in rows]

    # -- traces ------------------------------------------------------------

    def put_trace(
        self,
        trace: Trace,
        *,
        split: Split = Split.TRAIN,
        run_id: str = "",
        strict: bool = False,
    ) -> str:
        """Idempotent on (harness_ref, task_id, seed). Returns the content key.

        A second write of the same key is a cache hit and touches nothing. With
        `strict`, a differing body under an identical key raises instead, which is
        how a non-deterministic environment gets caught rather than averaged over.
        """
        key = trace_content_key(trace.harness_ref, trace.task_id, trace.seed)
        existing = self._con.execute(
            "SELECT body_hash FROM traces WHERE content_key = ?", [key]
        ).fetchone()
        if existing is not None:
            self.cache_hits += 1
            if strict and existing[0] != trace_body_hash(trace):
                raise LedgerConflictError(
                    f"{trace.task_id} seed {trace.seed} on {trace.harness_ref} "
                    "was already recorded with a different body"
                )
            return key

        self._con.execute(
            "INSERT INTO traces "
            "(content_key, trace_id, task_id, harness_ref, seed, split, run_id, "
            "n_spans, body_hash, metrics, immutables_checksum, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            trace_row(trace, split, run_id),
        )
        self._write_spans(trace)
        return key

    def has_trace(self, harness_ref: str, task_id: str, seed: int) -> bool:
        key = trace_content_key(harness_ref, task_id, seed)
        return (
            self._con.execute("SELECT 1 FROM traces WHERE content_key = ?", [key]).fetchone()
            is not None
        )

    def get_trace(self, harness_ref: str, task_id: str, seed: int) -> Trace | None:
        """Rebuild a trace from the traces row plus its span partition."""
        key = trace_content_key(harness_ref, task_id, seed)
        row = self._con.execute(
            "SELECT trace_id, task_id, harness_ref, seed, metrics, immutables_checksum "
            "FROM traces WHERE content_key = ?",
            [key],
        ).fetchone()
        if row is None:
            return None
        spans = self.spans_of(str(row[0]), harness_ref=str(row[2]))
        return Trace(
            trace_id=str(row[0]),
            task_id=str(row[1]),
            harness_ref=str(row[2]),
            seed=int(row[3]),
            spans=spans,
            metrics=json.loads(row[4]),
            immutables_checksum=json.loads(row[5]),
        )

    def spans_of(self, trace_id: str, *, harness_ref: str | None = None) -> list[Span]:
        query = "SELECT span_json FROM spans WHERE trace_id = ?"
        params: list[Any] = [trace_id]
        if harness_ref is not None:
            query += " AND harness_ref = ?"
            params.append(harness_ref)
        query += " ORDER BY t"
        rows = self._con.execute(query, params).fetchall()
        return [Span.model_validate_json(r[0]) for r in rows]

    def span_mass(self, harness_ref: str) -> dict[str, int]:
        """Total provenance bytes per component across one harness ref."""
        rows = self._con.execute(
            "SELECT mass_json FROM spans WHERE harness_ref = ?", [harness_ref]
        ).fetchall()
        total: dict[str, int] = {}
        for (blob,) in rows:
            for cid, n in json.loads(blob).items():
                total[cid] = total.get(cid, 0) + int(n)
        return total

    def _write_spans(self, trace: Trace) -> None:
        rows = span_rows(trace)
        if not rows:
            return
        check_harness_ref(trace.harness_ref)
        table = pa.Table.from_pylist(rows, schema=SPAN_SCHEMA)
        pq.write_to_dataset(
            table,
            str(self.spans_root),
            partition_cols=["harness_ref"],
            existing_data_behavior="overwrite_or_ignore",
            basename_template=uuid.uuid4().hex + "-{i}.parquet",
        )
        if self.private:
            harden(self.root)
        self._refresh_spans_view()

    def _refresh_spans_view(self) -> None:
        pattern = self.spans_root / "*" / "*.parquet"
        if any(self.spans_root.glob("*/*.parquet")):
            escaped = str(pattern).replace("'", "''")
            self._con.execute(
                "CREATE OR REPLACE VIEW spans AS "
                f"SELECT * FROM read_parquet('{escaped}', hive_partitioning = true)"
            )
        else:
            self._con.execute("CREATE OR REPLACE VIEW spans AS SELECT * FROM _spans_empty")

    # -- verdicts ----------------------------------------------------------

    def put_verdict(
        self,
        verdict: Verdict,
        *,
        trace_id: str,
        task_id: str,
        harness_ref: str,
        split: Split = Split.TRAIN,
        run_id: str = "",
    ) -> bool:
        """Verify on ingest. A verdict that fails goes to quarantine, not to /dev/null.

        Returns True when the verdict landed in `verdicts`. When the store holds no
        key nothing can be checked, so the row is accepted with signature_verified
        false rather than silently claiming it was verified.
        """
        reason = self._signature_problem(verdict)
        verified = self.hmac_key is not None and reason == ""
        row = verdict_row(
            verdict,
            trace_id=trace_id,
            task_id=task_id,
            harness_ref=harness_ref,
            split=split,
            run_id=run_id,
            verified=verified,
        )
        if reason:
            self._con.execute(
                "INSERT INTO verdicts_quarantine "
                "(trace_id, task_id, harness_ref, split, run_id, reward, passed, n_failing, "
                "n_invariant_violations, objectives, checks, feedback, signature, "
                "signature_verified, created_at, reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [*row, reason],
            )
            return False

        self._con.execute(
            "INSERT INTO verdicts "
            "(trace_id, task_id, harness_ref, split, run_id, reward, passed, n_failing, "
            "n_invariant_violations, objectives, checks, feedback, signature, signature_verified, "
            "created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (trace_id) DO NOTHING",
            row,
        )
        return True

    def _signature_problem(self, verdict: Verdict) -> str:
        if self.hmac_key is None:
            return ""
        if not verdict.signature:
            return "unsigned verdict, store expects an hmac"
        if not verify_verdict(verdict, self.hmac_key):
            return "hmac does not cover this payload"
        return ""

    def get_verdict(self, trace_id: str) -> Verdict | None:
        row = self._con.execute("SELECT * FROM verdicts WHERE trace_id = ?", [trace_id]).fetchone()
        if row is None:
            return None
        return verdict_from_row(tuple(row))

    def quarantined(self) -> list[QuarantinedVerdict]:
        rows = self._con.execute(
            "SELECT * FROM verdicts_quarantine ORDER BY created_at, trace_id"
        ).fetchall()
        out: list[QuarantinedVerdict] = []
        for row in rows:
            out.append(
                QuarantinedVerdict(
                    trace_id=str(row[0]),
                    task_id=str(row[1]),
                    harness_ref=str(row[2]),
                    split=Split(row[3]),
                    run_id=str(row[4]),
                    reason=str(row[14]),
                    verdict=verdict_from_row(tuple(row)),
                )
            )
        return out

    # -- flips -------------------------------------------------------------

    def put_flip(self, record: FlipRecord) -> None:
        self.put_flips([record])

    def put_flips(self, records: Iterable[FlipRecord]) -> int:
        rows = [flip_row(r) for r in records]
        if not rows:
            return 0
        placeholders = ", ".join(["?"] * len(rows[0]))
        self._con.executemany(
            f"INSERT INTO flips VALUES ({placeholders}) ON CONFLICT (id) DO NOTHING",
            rows,
        )
        return len(rows)

    def flips(
        self,
        *,
        component_id: str | None = None,
        component_kind: str | None = None,
        intervention_kind: InterventionKind | None = None,
        provenance: FlipProvenance | None = None,
        task_id: str | None = None,
        split: Split | None = None,
        harness_ref: str | None = None,
        run_id: str | None = None,
        run_ids: Sequence[str] | None = None,
        direction: str | None = None,
        flipped: bool | None = None,
        since: datetime | None = None,
        limit: int | None = None,
    ) -> list[FlipRecord]:
        filters = self._flip_filters(
            component_id=component_id,
            component_kind=component_kind,
            intervention_kind=intervention_kind,
            provenance=provenance,
            task_id=task_id,
            split=split,
            harness_ref=harness_ref,
            run_id=run_id,
            run_ids=run_ids,
            direction=direction,
            flipped=flipped,
            since=since,
        )
        query = f"SELECT * FROM flips{filters.where()} ORDER BY created_at, id"
        if limit is not None:
            query += f" LIMIT {int(limit)}"
        rows = self._con.execute(query, filters.params).fetchall()
        return [flip_from_row(tuple(r)) for r in rows]

    def flip_stats(
        self,
        *,
        group_by: Sequence[str] = ("component_id",),
        **filters: Any,
    ) -> list[FlipStat]:
        """Aggregate flips across every run in this partition.

        This is the query the ledger exists for: a component's measured damage
        rate accumulated over months of runs, not over one session.
        """
        cols = list(group_by)
        unknown = [c for c in cols if c not in _GROUPABLE]
        if unknown:
            raise ValueError(f"cannot group flips by {unknown}")
        where = self._flip_filters(**filters)
        grouping = ", ".join(cols)
        query = (
            f"SELECT {grouping}, count(*), "
            "sum(CASE WHEN flipped THEN 1 ELSE 0 END), "
            "sum(CASE WHEN direction = 'fix' THEN 1 ELSE 0 END), "
            "sum(CASE WHEN direction = 'regression' THEN 1 ELSE 0 END) "
            f"FROM flips{where.where()} GROUP BY {grouping} ORDER BY {grouping}"
        )
        rows = self._con.execute(query, where.params).fetchall()
        out: list[FlipStat] = []
        for row in rows:
            keys = {col: str(row[i]) for i, col in enumerate(cols)}
            base = len(cols)
            out.append(
                FlipStat(
                    keys=keys,
                    n=int(row[base]),
                    n_flipped=int(row[base + 1] or 0),
                    n_fixes=int(row[base + 2] or 0),
                    n_regressions=int(row[base + 3] or 0),
                )
            )
        return out

    def component_history(self, component_id: str) -> list[FlipStat]:
        """One row per run for one component, oldest run first by id."""
        return self.flip_stats(group_by=("run_id",), component_id=component_id)

    def _flip_filters(
        self,
        *,
        component_id: str | None = None,
        component_kind: str | None = None,
        intervention_kind: str | None = None,
        provenance: FlipProvenance | None = None,
        task_id: str | None = None,
        split: Split | None = None,
        harness_ref: str | None = None,
        run_id: str | None = None,
        run_ids: Sequence[str] | None = None,
        direction: str | None = None,
        flipped: bool | None = None,
        since: datetime | None = None,
    ) -> _Filters:
        clauses: list[str] = []
        params: list[Any] = []
        simple: list[tuple[str, Any]] = [
            ("component_id", component_id),
            ("component_kind", _value(component_kind)),
            ("intervention_kind", intervention_kind),
            ("provenance", _value(provenance)),
            ("task_id", task_id),
            ("split", _value(split)),
            ("harness_ref", harness_ref),
            ("run_id", run_id),
            ("direction", direction),
            ("flipped", flipped),
        ]
        for column, value in simple:
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if run_ids:
            clauses.append(f"run_id IN ({', '.join(['?'] * len(run_ids))})")
            params.extend(run_ids)
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(to_db_time(since))
        return _Filters(clauses=clauses, params=params)

    # -- probes ------------------------------------------------------------

    def put_probe(self, result: ProbeResult, *, run_id: str = "") -> None:
        self.put_probes([result], run_id=run_id)

    def put_probes(self, results: Iterable[ProbeResult], *, run_id: str = "") -> int:
        rows = [probe_row(r, run_id) for r in results]
        if not rows:
            return 0
        placeholders = ", ".join(["?"] * len(rows[0]))
        self._con.executemany(
            f"INSERT INTO probes VALUES ({placeholders}) ON CONFLICT (id) DO NOTHING",
            rows,
        )
        return len(rows)

    def probes(
        self,
        *,
        component_id: str | None = None,
        intervention_key: str | None = None,
        task_id: str | None = None,
        run_id: str | None = None,
        flipped: bool | None = None,
    ) -> list[ProbeResult]:
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("component_id", component_id),
            ("intervention_key", intervention_key),
            ("task_id", task_id),
            ("run_id", run_id),
            ("flipped", flipped),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._con.execute(
            f"SELECT * FROM probes{where} ORDER BY created_at, id", params
        ).fetchall()
        return [_probe_from_row(tuple(r)) for r in rows]

    def probe_cost(self, *, run_id: str | None = None) -> float:
        """Rollout equivalents spent on probes. Probes are their own budget line."""
        query = "SELECT coalesce(sum(cost_rollouts), 0.0) FROM probes"
        params: list[Any] = []
        if run_id is not None:
            query += " WHERE run_id = ?"
            params.append(run_id)
        row = self._con.execute(query, params).fetchone()
        return float(row[0]) if row else 0.0

    # -- cross-run -----------------------------------------------------------

    def runs(self) -> list[RunSummary]:
        """Every run this partition has ever seen, with its counts."""
        run_ids: set[str] = set()
        for table in ("traces", "verdicts", "flips", "probes"):
            for (rid,) in self._con.execute(f"SELECT DISTINCT run_id FROM {table}").fetchall():
                run_ids.add(str(rid))
        out: list[RunSummary] = []
        for rid in sorted(run_ids):
            counts = {
                table: int(
                    self._con.execute(
                        f"SELECT count(*) FROM {table} WHERE run_id = ?", [rid]
                    ).fetchone()[0]
                )
                for table in ("traces", "verdicts", "flips", "probes")
            }
            window = self._con.execute(
                "SELECT min(created_at), max(created_at) FROM flips WHERE run_id = ?", [rid]
            ).fetchone()
            out.append(
                RunSummary(
                    run_id=rid,
                    n_traces=counts["traces"],
                    n_verdicts=counts["verdicts"],
                    n_flips=counts["flips"],
                    n_probes=counts["probes"],
                    first_seen=None if window[0] is None else from_db_time(window[0]),
                    last_seen=None if window[1] is None else from_db_time(window[1]),
                )
            )
        return out

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for table in ("traces", "verdicts", "verdicts_quarantine", "flips", "probes", "spans"):
            row = self._con.execute(f"SELECT count(*) FROM {table}").fetchone()
            out[table] = int(row[0]) if row else 0
        return out

    def partition_files(self) -> list[Path]:
        return sorted(self.spans_root.glob("*/*.parquet"))


def _value(item: Any) -> Any:
    return item.value if hasattr(item, "value") else item


def _probe_from_row(row: tuple[Any, ...]) -> ProbeResult:
    kind: InterventionKind = row[3]
    intervention = Intervention(
        component_id=str(row[2]),
        kind=kind,
        payload=row[18],
        at_span=row[4],
    )
    return ProbeResult(
        intervention=intervention,
        task_id=str(row[5]),
        seed=int(row[6]),
        baseline_passed=bool(row[8]),
        probe_passed=bool(row[9]),
        baseline_reward=float(row[10]),
        probe_reward=float(row[11]),
        baseline_trace_id=str(row[12]),
        probe_trace_id=str(row[13]),
        divergence_t=None if row[14] is None else int(row[14]),
        replayed_fraction=float(row[15]),
        cost_rollouts=float(row[16]),
    )


def merged_flip_stats(stats: Iterable[Iterable[FlipStat]]) -> list[FlipStat]:
    """Fold the same grouping from two partitions into one list."""
    merged: dict[str, FlipStat] = {}
    for group in stats:
        for stat_row in group:
            key = json.dumps(stat_row.keys, sort_keys=True)
            current = merged.get(key)
            if current is None:
                merged[key] = stat_row.model_copy()
                continue
            merged[key] = FlipStat(
                keys=current.keys,
                n=current.n + stat_row.n,
                n_flipped=current.n_flipped + stat_row.n_flipped,
                n_fixes=current.n_fixes + stat_row.n_fixes,
                n_regressions=current.n_regressions + stat_row.n_regressions,
            )
    return [merged[k] for k in sorted(merged)]
