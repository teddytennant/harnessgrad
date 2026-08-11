from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from harnessgrad.env.mock import MockEnvironment, MockHarness
from harnessgrad.ledger import Ledger, Store
from harnessgrad.ledger.partition import (
    PRIVATE_DB_NAME,
    PUBLIC_DB_NAME,
    PrivatePartitionClosedError,
    default_private_root,
)
from harnessgrad.types import FlipProvenance, Split

from .conftest import HMAC_KEY, flip, probe, rollout, verdict_for


def test_the_two_database_files_are_physically_separate(ledger: Ledger) -> None:
    public_db = ledger.public_root / PUBLIC_DB_NAME
    private_db = ledger.private_root / PRIVATE_DB_NAME
    assert public_db.exists() and private_db.exists()
    assert public_db.parent != private_db.parent
    assert not default_private_root(ledger.public_root).is_relative_to(ledger.public_root)


def test_split_decides_the_partition(ledger: Ledger) -> None:
    assert ledger.store_for(Split.TEST) is ledger.private
    for split in (Split.TRAIN, Split.PROBE_ANCHOR, Split.DEV):
        assert ledger.store_for(split) is ledger.public


async def test_test_split_rows_never_touch_the_public_file(
    ledger: Ledger, env: MockEnvironment, harness: MockHarness
) -> None:
    for task in env.suite.tasks:
        trace = await env.rollout(harness, task, seed=0)
        ledger.record_rollout(trace, await env.verify(task, trace), split=task.split)
    counts = ledger.counts()
    assert counts["private"]["traces"] == 1
    assert counts["public"]["traces"] == len(env.suite) - 1

    public_splits = {row[0] for row in ledger.public.sql("SELECT DISTINCT split FROM traces")}
    assert "test" not in public_splits
    assert ledger.public.get_trace(harness.git_ref(), "airline-007", 0) is None
    assert ledger.private.get_trace(harness.git_ref(), "airline-007", 0) is not None


def test_a_loop_process_cannot_reach_the_private_partition(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub") as loop:
        with pytest.raises(PrivatePartitionClosedError):
            loop.store_for(Split.TEST)
        with pytest.raises(PrivatePartitionClosedError):
            loop.record_flip(flip(fid="f1", split=Split.TEST))
        assert loop.stores() == [loop.public]
        assert "private" not in loop.counts()


def test_a_loop_process_still_records_the_other_splits(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", run_id="run-a") as loop:
        loop.record_flip(flip(fid="f1", split=Split.DEV))
        assert [f.id for f in loop.flips()] == ["f1"]


async def test_a_repeated_rollout_is_reported_as_a_cache_hit(
    ledger: Ledger, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    first = ledger.record_rollout(trace, await verdict_for(env, trace))
    second = ledger.record_rollout(trace, await verdict_for(env, trace))
    assert not first.cache_hit
    assert second.cache_hit
    assert first.content_key == second.content_key
    assert ledger.public.counts()["traces"] == 1


async def test_a_forged_verdict_shows_up_on_the_receipt(
    ledger: Ledger, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    verdict = await verdict_for(env, trace)
    receipt = ledger.record_rollout(trace, verdict.model_copy(update={"reward": 0.5}))
    assert not receipt.verdict_accepted
    assert len(ledger.public.quarantined()) == 1
    assert ledger.public.counts()["verdicts"] == 0


def test_flips_span_both_partitions_when_both_are_open(ledger: Ledger) -> None:
    ledger.record_flips(
        [
            flip(fid="f1", split=Split.TRAIN, task_id="t1"),
            flip(fid="f2", split=Split.DEV, task_id="t2"),
            flip(fid="f3", split=Split.TEST, task_id="t3"),
        ]
    )
    assert {f.id for f in ledger.flips()} == {"f1", "f2", "f3"}
    assert {f.id for f in ledger.public.flips()} == {"f1", "f2"}
    assert {f.id for f in ledger.private.flips()} == {"f3"}

    stats = ledger.flip_stats()
    assert len(stats) == 1
    assert stats[0].n == 3


def test_flip_stats_merge_matching_groups_across_partitions(ledger: Ledger) -> None:
    ledger.record_flips(
        [
            flip(fid="f1", component_id="a", split=Split.TRAIN, task_id="t1"),
            flip(
                fid="f2", component_id="a", split=Split.TEST, task_id="t2", before=False, after=True
            ),
            flip(fid="f3", component_id="b", split=Split.TEST, task_id="t3"),
        ]
    )
    stats = {s.keys["component_id"]: s for s in ledger.flip_stats()}
    assert stats["a"].n == 2
    assert stats["a"].n_regressions == 1
    assert stats["a"].n_fixes == 1
    assert stats["b"].n == 1


def test_records_survive_the_process_that_wrote_them(tmp_path: Path) -> None:
    root = tmp_path / "pub"
    with Ledger(root, run_id="run-a", hmac_key=HMAC_KEY) as first:
        first.record_flip(flip(fid="f1", run_id="run-a", task_id="t1"))
        first.record_probe(probe())
    with Ledger(root, run_id="run-b", hmac_key=HMAC_KEY) as second:
        second.record_flip(flip(fid="f2", run_id="run-b", task_id="t2"))
        assert {f.id for f in second.flips()} == {"f1", "f2"}
        runs = {r.run_id: r for r in second.runs()}
        assert runs["run-a"].n_flips == 1
        assert runs["run-a"].n_probes == 1
        assert runs["run-b"].n_flips == 1
        history = {
            s.keys["run_id"]: s.n
            for s in second.public.component_history("tool_description:lookup_reservation")
        }
        assert history == {"run-a": 1, "run-b": 1}


def test_run_id_is_stamped_on_writes(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", run_id="run-x") as led:
        led.record_probe(probe())
        assert led.public.probes(run_id="run-x")
        assert not led.public.probes(run_id="run-y")


async def test_cross_run_flip_rate_for_one_component(
    tmp_path: Path, env: MockEnvironment, harness: MockHarness
) -> None:
    root = tmp_path / "pub"
    for run in ("run-a", "run-b", "run-c"):
        with Ledger(root, run_id=run) as led:
            led.record_flips(
                [
                    flip(
                        fid=f"{run}-{i}",
                        component_id="skill:refund_policy",
                        task_id=f"t{i}",
                        run_id=run,
                        before=i != 0,
                        after=i == 0,
                        provenance=FlipProvenance.PROBE,
                    )
                    for i in range(3)
                ]
            )
    with Ledger(root) as led:
        stats = led.flip_stats(component_id="skill:refund_policy")
        assert stats[0].n == 9
        assert stats[0].n_fixes == 3
        assert stats[0].n_regressions == 6
        assert stats[0].flip_rate == 1.0
        assert len(led.flips(provenance=FlipProvenance.PROBE)) == 9


async def test_spans_are_still_there_after_a_reopen(
    tmp_path: Path, env: MockEnvironment, harness: MockHarness
) -> None:
    root = tmp_path / "pub"
    trace = await rollout(env, harness, "airline-002")
    with Store(root) as first:
        assert first.counts()["spans"] == 0
        first.put_trace(trace)
    with Store(root) as second:
        assert second.counts()["spans"] == len(trace.spans)
        assert second.get_trace(trace.harness_ref, trace.task_id, trace.seed) == trace


def test_since_accepts_an_aware_datetime(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", run_id="run-a") as led:
        led.record_flip(flip(fid="f1"))
        assert led.since(datetime(2000, 1, 1, tzinfo=UTC))
        assert not led.since(datetime.now(UTC) + timedelta(hours=1))
