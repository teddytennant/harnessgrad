from __future__ import annotations

import pytest

from harnessgrad.env.mock import default_suite
from harnessgrad.ledger.splits import (
    DEFAULT_WEIGHTS,
    assign_split,
    assign_splits,
    assign_suite,
    split_digest,
    split_fraction,
    split_sizes,
)
from harnessgrad.types import Split

IDS = [f"task-{i:04d}" for i in range(2000)]


def test_same_seed_gives_the_same_assignment() -> None:
    assert assign_splits(IDS, 7) == assign_splits(IDS, 7)


def test_different_seed_moves_tasks() -> None:
    a, b = assign_splits(IDS, 7), assign_splits(IDS, 8)
    moved = sum(1 for tid in IDS if a[tid] != b[tid])
    assert moved > len(IDS) // 10


def test_adding_tasks_does_not_move_existing_ones() -> None:
    before = assign_splits(IDS[:100], 3)
    after = assign_splits(IDS, 3)
    assert all(after[tid] == before[tid] for tid in IDS[:100])


def test_fraction_is_in_the_unit_interval() -> None:
    assert all(0.0 <= split_fraction(tid, 11) < 1.0 for tid in IDS)


def test_proportions_track_the_weights() -> None:
    sizes = split_sizes(assign_splits(IDS, 5))
    for split, weight in DEFAULT_WEIGHTS.items():
        assert abs(sizes[split] / len(IDS) - weight) < 0.03


def test_custom_weights_can_close_a_split() -> None:
    weights = {Split.TRAIN: 0.5, Split.DEV: 0.5, Split.PROBE_ANCHOR: 0.0, Split.TEST: 0.0}
    assigned = assign_splits(IDS, 1, weights)
    assert set(assigned.values()) == {Split.TRAIN, Split.DEV}


def test_weights_must_be_usable() -> None:
    with pytest.raises(ValueError):
        assign_split("x", 0, {Split.TRAIN: 0.0})
    with pytest.raises(ValueError):
        assign_split("x", 0, {Split.TRAIN: -1.0, Split.DEV: 2.0})


def test_assign_suite_rewrites_every_task() -> None:
    suite = default_suite()
    reassigned = assign_suite(suite, 42)
    assert len(reassigned) == len(suite)
    expected = assign_splits([t.id for t in suite.tasks], 42)
    assert {t.id: t.split for t in reassigned.tasks} == expected


def test_digest_detects_a_single_moved_task() -> None:
    base = assign_splits(IDS[:50], 2)
    moved = dict(base)
    moved[IDS[0]] = Split.TEST if base[IDS[0]] is not Split.TEST else Split.DEV
    assert split_digest(base) != split_digest(moved)
    assert split_digest(base) == split_digest(dict(reversed(list(base.items()))))
