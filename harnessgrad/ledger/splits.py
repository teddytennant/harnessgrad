"""Four-way split assignment that survives the suite growing.

Every task is bucketed from a hash of its own id and the run seed, never from
its position in a shuffled list. Adding a task therefore cannot move any other
task across the train/test boundary, which is the property that makes a split
reproducible months later from nothing but the seed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping

from harnessgrad.types import Split, Task, TaskSuite

__all__ = [
    "DEFAULT_WEIGHTS",
    "assign_split",
    "assign_splits",
    "assign_suite",
    "split_digest",
    "split_fraction",
    "split_sizes",
]

# Test is small on purpose. It is opened once, at the end.
DEFAULT_WEIGHTS: Mapping[Split, float] = {
    Split.TRAIN: 0.6,
    Split.PROBE_ANCHOR: 0.1,
    Split.DEV: 0.2,
    Split.TEST: 0.1,
}

# Fixed order, so the same weights always map to the same intervals.
_ORDER: tuple[Split, ...] = (Split.TRAIN, Split.PROBE_ANCHOR, Split.DEV, Split.TEST)

_RESOLUTION = 1 << 52


def split_fraction(task_id: str, seed: int) -> float:
    """Position of this task in [0, 1). Depends on nothing but the id and the seed."""
    digest = hashlib.sha256(f"{seed}|{task_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % _RESOLUTION / _RESOLUTION


def _normalized(weights: Mapping[Split, float] | None) -> list[tuple[Split, float]]:
    src = DEFAULT_WEIGHTS if weights is None else weights
    picked = [(s, float(src.get(s, 0.0))) for s in _ORDER]
    total = sum(w for _, w in picked)
    if total <= 0.0:
        raise ValueError("split weights must sum to something positive")
    if any(w < 0.0 for _, w in picked):
        raise ValueError("split weights must not be negative")
    return [(s, w / total) for s, w in picked]


def assign_split(task_id: str, seed: int, weights: Mapping[Split, float] | None = None) -> Split:
    fraction = split_fraction(task_id, seed)
    upper = 0.0
    bounds = _normalized(weights)
    for split, weight in bounds:
        upper += weight
        if fraction < upper:
            return split
    return bounds[-1][0]


def assign_splits(
    task_ids: Iterable[str], seed: int, weights: Mapping[Split, float] | None = None
) -> dict[str, Split]:
    return {tid: assign_split(tid, seed, weights) for tid in task_ids}


def assign_suite(
    suite: TaskSuite, seed: int, weights: Mapping[Split, float] | None = None
) -> TaskSuite:
    """A copy of the suite with every task's split reassigned from the seed."""
    tasks: list[Task] = [
        t.model_copy(update={"split": assign_split(t.id, seed, weights)}) for t in suite.tasks
    ]
    return TaskSuite(name=suite.name, tasks=tasks)


def split_sizes(assignments: Mapping[str, Split]) -> dict[Split, int]:
    sizes = dict.fromkeys(_ORDER, 0)
    for split in assignments.values():
        sizes[split] += 1
    return sizes


def split_digest(assignments: Mapping[str, Split]) -> str:
    """Short fingerprint of an assignment, so two runs can prove they used the same one."""
    body = "\n".join(f"{tid}={assignments[tid].value}" for tid in sorted(assignments))
    return hashlib.sha256(body.encode()).hexdigest()[:16]
