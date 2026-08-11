"""The consensus gate.

A cluster backed by fewer than three distinct tasks may not produce a
`Gradient`. That is the structural defence against "hardcode the answer to task
47", and it is worth more than a runtime check in some downstream caller, so it
is enforced by making the unsafe call unwritable rather than merely wrong.

Three layers, weakest last:

1. `emit_gradient` is the only gradient constructor in this package and it
   takes a `SupportedCluster`. Handing it a bare `FailureCluster` is a type
   error before anything runs. It also has no `support` parameter, so the
   supporting task list is read off the gated cluster and cannot be forged by
   the caller.
2. `SupportedCluster` is final and its constructor demands a module private
   sentinel, so `consensus_gate` is the only way to obtain one. Python cannot
   make that airtight, but it cannot be done by accident.
3. `Gradient` itself refuses to validate below `MIN_CLUSTER_SUPPORT`, which
   catches anyone who builds one without going through here at all.

`min_support` may be raised above three and never lowered below it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import final

from harnessgrad.types import (
    MIN_CLUSTER_SUPPORT,
    AttributionEvidence,
    FailureCluster,
    Gradient,
)

__all__ = [
    "ConsensusReport",
    "RejectedCluster",
    "SupportAccounting",
    "SupportedCluster",
    "accounting",
    "consensus_gate",
    "emit_gradient",
]

# Module private. Holding this is what proves the gate ran.
_GATE_KEY = object()


@dataclass(frozen=True)
class SupportAccounting:
    """Support, spelled out. `distinct_tasks` is the number the gate compares."""

    observations: int
    distinct_tasks: int
    distinct_traces: int
    per_task: Mapping[str, int]

    @property
    def repeated_tasks(self) -> list[str]:
        """Tasks contributing more than one episode. Repetition is not support."""
        return sorted(task for task, n in self.per_task.items() if n > 1)


def accounting(cluster: FailureCluster) -> SupportAccounting:
    counts = Counter(cluster.task_ids)
    return SupportAccounting(
        observations=len(cluster.task_ids),
        distinct_tasks=len(counts),
        distinct_traces=len(set(cluster.trace_ids)),
        per_task=dict(counts),
    )


@final
class SupportedCluster:
    """A cluster that has already cleared the gate. Obtain one from `consensus_gate`."""

    __slots__ = ("_cluster", "_min_support")

    def __init__(self, cluster: FailureCluster, min_support: int, *, gate: object = None) -> None:
        if gate is not _GATE_KEY:
            raise TypeError("SupportedCluster is produced by consensus_gate, not constructed")
        self._cluster = cluster
        self._min_support = min_support

    @property
    def cluster(self) -> FailureCluster:
        return self._cluster

    @property
    def min_support(self) -> int:
        return self._min_support

    @property
    def support(self) -> int:
        return self._cluster.support

    @property
    def support_tasks(self) -> list[str]:
        return sorted(set(self._cluster.task_ids))

    def __repr__(self) -> str:
        return f"SupportedCluster({self._cluster.id!r}, support={self.support})"


@dataclass(frozen=True)
class RejectedCluster:
    """Kept, not deleted. A rejected cluster is the signal to sample a larger batch."""

    cluster: FailureCluster
    support: int
    min_support: int

    @property
    def reason(self) -> str:
        return f"support {self.support} below minimum {self.min_support} distinct tasks"


@dataclass(frozen=True)
class ConsensusReport:
    admitted: tuple[SupportedCluster, ...]
    rejected: tuple[RejectedCluster, ...]
    min_support: int

    @property
    def admitted_ids(self) -> list[str]:
        return [s.cluster.id for s in self.admitted]

    @property
    def rejected_ids(self) -> list[str]:
        return [r.cluster.id for r in self.rejected]

    def __bool__(self) -> bool:
        return bool(self.admitted)


def consensus_gate(
    clusters: Iterable[FailureCluster], min_support: int = MIN_CLUSTER_SUPPORT
) -> ConsensusReport:
    """Split clusters into those that may produce an edit and those that may not."""
    if min_support < MIN_CLUSTER_SUPPORT:
        raise ValueError(f"min_support may be raised above {MIN_CLUSTER_SUPPORT}, never lowered")
    admitted: list[SupportedCluster] = []
    rejected: list[RejectedCluster] = []
    for cluster in clusters:
        if cluster.clears_consensus(min_support):
            admitted.append(SupportedCluster(cluster, min_support, gate=_GATE_KEY))
        else:
            rejected.append(RejectedCluster(cluster, cluster.support, min_support))
    return ConsensusReport(tuple(admitted), tuple(rejected), min_support)


def emit_gradient(
    supported: SupportedCluster,
    *,
    component_id: str,
    credit: float,
    ci_low: float,
    ci_high: float,
    evidence: AttributionEvidence,
    exonerated: Sequence[str] = (),
) -> Gradient:
    """Build a gradient from a gated cluster. There is no ungated overload."""
    return Gradient(
        cluster_id=supported.cluster.id,
        code=supported.cluster.code,
        component_id=component_id,
        credit=credit,
        ci_low=ci_low,
        ci_high=ci_high,
        support=supported.support_tasks,
        evidence=evidence,
        exonerated=list(exonerated),
    )
