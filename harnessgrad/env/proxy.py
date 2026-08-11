"""The zero-code on-ramp: record an existing agent through a LiteLLM proxy.

Point an agent at a base_url, or register `LiteLLMRecorder.on_success` as a
LiteLLM success callback, and every model call lands in a JSONL file that turns
into a `Trace`. No change to the agent.

Be clear about what this buys. The proxy sees requests and responses, so it can
reconstruct the shape of a run and the free text the verifier produced. It does
not see which component authored which bytes of the prompt, because that
information only exists inside the renderer. So traces recorded this way carry
no provenance, the structural prior is empty, and attribution degrades to
reflective only. The adapter declares `emits_provenance=False`, and the honesty
check reports `degraded` rather than passing. The cheap path and the valuable
path are not the same path.

Wiring, for reference:

    import litellm
    recorder = LiteLLMRecorder(JsonlRecordStore(path).append)
    litellm.success_callback = [recorder.on_success]
    # per call, so records land under the right task:
    litellm.completion(..., metadata={"task_id": task.id})
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.env.capabilities import CapabilityError
from harnessgrad.types import (
    EnvCapabilities,
    Harness,
    ReplayPlan,
    Span,
    Task,
    Trace,
    Verdict,
)

__all__ = [
    "JsonlRecordStore",
    "LiteLLMRecorder",
    "ProxyRecord",
    "RecordingProxyEnvironment",
    "record_from_litellm",
    "trace_from_records",
]

Verifier = Callable[[Task, Trace], Verdict]


class ProxyRecord(BaseModel):
    """One intercepted model call. Everything the proxy tier can honestly know."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    t: int
    model: str = ""
    request: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @property
    def prefix_hash(self) -> str:
        blob = json.dumps(self.request, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(blob.encode()).hexdigest()


class JsonlRecordStore:
    """Append-only JSONL. One file per run keeps concurrent agents from interleaving."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, record: ProxyRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")

    def read_all(self) -> list[ProxyRecord]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [ProxyRecord.model_validate_json(line) for line in fh if line.strip()]

    def by_task(self) -> dict[str, list[ProxyRecord]]:
        grouped: dict[str, list[ProxyRecord]] = {}
        for record in sorted(self.read_all(), key=lambda r: r.t):
            grouped.setdefault(record.task_id, []).append(record)
        return grouped


def _as_dict(obj: Any) -> dict[str, Any]:
    """Providers hand back pydantic models, dicts, or their own classes."""
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        dumped = dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    to_dict = getattr(obj, "to_dict", None)
    if callable(to_dict):
        converted = to_dict()
        if isinstance(converted, Mapping):
            return dict(converted)
    return {"repr": repr(obj)}


def _latency_ms(start: Any, end: Any) -> float:
    try:
        return float((end - start).total_seconds() * 1000.0)
    except (TypeError, AttributeError):
        return 0.0


def record_from_litellm(
    kwargs: Mapping[str, Any],
    response: Any,
    start_time: Any = None,
    end_time: Any = None,
    *,
    task_id: str = "",
    t: int = 0,
) -> ProxyRecord:
    """Map LiteLLM's success-callback arguments onto a record.

    The task id rides in `metadata`, which LiteLLM copies into `litellm_params`.
    Without it the record still lands, just under whatever the caller passed.
    """
    params = kwargs.get("litellm_params") or {}
    metadata = params.get("metadata") if isinstance(params, Mapping) else None
    if isinstance(metadata, Mapping):
        task_id = str(metadata.get("task_id", task_id))
    request = {
        "model": kwargs.get("model", ""),
        "messages": kwargs.get("messages", []),
        "tools": kwargs.get("tools", []),
    }
    return ProxyRecord(
        task_id=task_id,
        t=t,
        model=str(kwargs.get("model", "")),
        request=request,
        response=_as_dict(response),
        latency_ms=_latency_ms(start_time, end_time),
    )


class LiteLLMRecorder:
    """Counts calls per task so the spans come back in the order they happened."""

    def __init__(self, sink: Callable[[ProxyRecord], None], *, default_task_id: str = "") -> None:
        self.sink = sink
        self.default_task_id = default_task_id
        self._counts: dict[str, int] = {}

    def on_success(
        self,
        kwargs: Mapping[str, Any],
        response: Any,
        start_time: Any = None,
        end_time: Any = None,
    ) -> None:
        record = record_from_litellm(
            kwargs, response, start_time, end_time, task_id=self.default_task_id
        )
        t = self._counts.get(record.task_id, 0) + 1
        self._counts[record.task_id] = t
        self.sink(record.model_copy(update={"t": t}))


def trace_from_records(
    records: Sequence[ProxyRecord],
    *,
    task_id: str,
    harness_ref: str = "",
    trace_id: str | None = None,
) -> Trace:
    """Build a trace with empty provenance, deliberately.

    Every span carries an empty segment list, so `Trace.mass()` is empty and any
    structural ranking over this trace is empty too. That is the honest encoding
    of "the proxy did not see the renderer".
    """
    root_id = f"{task_id}:root"
    spans: list[Span] = [
        Span(span_id=root_id, parent_id=None, t=0, kind="env", request={"task_id": task_id})
    ]
    latency = 0.0
    for i, record in enumerate(sorted(records, key=lambda r: r.t), start=1):
        latency += record.latency_ms
        spans.append(
            Span(
                span_id=f"{task_id}:call{i}",
                parent_id=root_id,
                t=i,
                kind="model_call",
                provenance=[],
                request=record.request,
                response=record.response,
                prefix_hash=record.prefix_hash,
                metrics={"latency_ms": record.latency_ms},
            )
        )
    return Trace(
        trace_id=trace_id or f"proxy:{task_id}",
        task_id=task_id,
        harness_ref=harness_ref,
        spans=spans,
        metrics={
            "model_calls": float(len(records)),
            "latency_s": latency / 1000.0,
            "provenance_bytes": 0.0,
        },
    )


class RecordingProxyEnvironment:
    """Serves recorded traces. It cannot re-run anything, so it cannot probe.

    `verify` needs a verifier because the proxy has no idea what the task wanted.
    Inject one; there is no default that could be right.
    """

    def __init__(
        self,
        records: Mapping[str, Sequence[ProxyRecord]] | None = None,
        *,
        verifier: Verifier | None = None,
        name: str = "litellm-proxy",
    ) -> None:
        self.records: dict[str, list[ProxyRecord]] = {
            k: list(v) for k, v in (records or {}).items()
        }
        self.verifier = verifier
        self.name = name

    @classmethod
    def from_store(
        cls,
        store: JsonlRecordStore,
        *,
        verifier: Verifier | None = None,
        name: str = "litellm-proxy",
    ) -> RecordingProxyEnvironment:
        return cls(store.by_task(), verifier=verifier, name=name)

    def add(self, records: Iterable[ProxyRecord]) -> None:
        for record in records:
            self.records.setdefault(record.task_id, []).append(record)

    def capabilities(self) -> EnvCapabilities:
        return EnvCapabilities(
            name=self.name,
            supports_replay=False,
            supports_span_injection=False,
            deterministic=True,
            emits_provenance=False,
            max_parallel=1,
        )

    async def rollout(
        self,
        harness: Harness,
        task: Task,
        *,
        seed: int = 0,
        replay: ReplayPlan | None = None,
    ) -> Trace:
        if replay is not None:
            raise CapabilityError(
                "the recording proxy replays nothing; it only serves what it captured"
            )
        if task.id not in self.records:
            raise KeyError(f"no recorded calls for task {task.id!r}")
        return trace_from_records(
            self.records[task.id],
            task_id=task.id,
            harness_ref=harness.git_ref(),
            trace_id=f"proxy:{task.id}:{seed}",
        )

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        if self.verifier is None:
            raise CapabilityError(
                "the recording proxy has no verifier; pass one that scores this domain"
            )
        return self.verifier(task, trace)
