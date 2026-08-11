from __future__ import annotations

import json
from pathlib import Path

import pytest

from harnessgrad.env.mock import MockEnvironment, MockHarness
from harnessgrad.ledger.schema import TABLES, check_harness_ref, trace_content_key
from harnessgrad.ledger.store import LedgerConflictError, Store
from harnessgrad.types import (
    FlipProvenance,
    Intervention,
    Split,
    sign_verdict,
)

from .conftest import flip, probe, rollout, verdict_for


def test_tables_exist_on_a_fresh_store(store: Store) -> None:
    names = {row[0] for row in store.sql("SELECT table_name FROM information_schema.tables")}
    assert set(TABLES) - {"spans"} <= names
    assert store.counts()["spans"] == 0


async def test_trace_round_trips_through_parquet(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-002")
    store.put_trace(trace, split=Split.TRAIN, run_id="run-a")
    back = store.get_trace(trace.harness_ref, trace.task_id, trace.seed)
    assert back == trace


async def test_repeated_rollout_is_a_cache_hit(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    first = store.put_trace(trace)
    again = await rollout(env, harness, "airline-001")
    second = store.put_trace(again)
    assert first == second == trace_content_key(trace.harness_ref, trace.task_id, trace.seed)
    assert store.cache_hits == 1
    assert store.counts()["traces"] == 1
    assert store.has_trace(trace.harness_ref, trace.task_id, trace.seed)


async def test_seed_is_part_of_the_content_key(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    for seed in (0, 1):
        store.put_trace(await rollout(env, harness, "airline-001", seed=seed))
    assert store.counts()["traces"] == 2
    assert store.cache_hits == 0


async def test_strict_mode_catches_a_changed_body(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    store.put_trace(trace)
    drifted = trace.model_copy(update={"metrics": {**trace.metrics, "tokens": 999.0}})
    with pytest.raises(LedgerConflictError):
        store.put_trace(drifted, strict=True)


async def test_missing_trace_reads_as_none(store: Store) -> None:
    assert store.get_trace("deadbeef", "airline-001", 0) is None


async def test_spans_partition_by_harness_ref(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    ablated = harness.with_intervention(
        Intervention(component_id="skill:baggage_policy", kind="ablate")
    )
    for h in (harness, ablated):
        store.put_trace(await rollout(env, h, "airline-001"))
    dirs = sorted({p.parent.name for p in store.partition_files()})
    assert dirs == sorted({f"harness_ref={harness.git_ref()}", f"harness_ref={ablated.git_ref()}"})
    rows = store.sql("SELECT DISTINCT harness_ref FROM spans")
    assert {r[0] for r in rows} == {harness.git_ref(), ablated.git_ref()}


async def test_span_mass_survives_the_round_trip(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-003")
    store.put_trace(trace)
    assert store.span_mass(trace.harness_ref) == trace.mass()


def test_harness_ref_must_be_a_path_segment() -> None:
    check_harness_ref("a1b2c3")
    with pytest.raises(ValueError):
        check_harness_ref("../escape")
    with pytest.raises(ValueError):
        check_harness_ref("")


async def test_signed_verdict_is_accepted(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    verdict = await verdict_for(env, trace)
    accepted = store.put_verdict(
        verdict,
        trace_id=trace.trace_id,
        task_id=trace.task_id,
        harness_ref=trace.harness_ref,
    )
    assert accepted
    assert store.get_verdict(trace.trace_id) == verdict
    assert store.sql("SELECT signature_verified FROM verdicts")[0][0] is True


async def test_tampered_verdict_is_quarantined_not_dropped(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    verdict = await verdict_for(env, trace)
    forged = verdict.model_copy(update={"reward": 0.5})
    accepted = store.put_verdict(
        forged,
        trace_id=trace.trace_id,
        task_id=trace.task_id,
        harness_ref=trace.harness_ref,
    )
    assert not accepted
    assert store.get_verdict(trace.trace_id) is None
    held = store.quarantined()
    assert [q.reason for q in held] == ["hmac does not cover this payload"]
    assert held[0].verdict.reward == 0.5


async def test_verdict_signed_with_the_wrong_key_is_quarantined(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    verdict = await verdict_for(env, trace)
    other = sign_verdict(verdict.model_copy(update={"signature": ""}), b"not-the-key")
    assert not store.put_verdict(
        other, trace_id=trace.trace_id, task_id=trace.task_id, harness_ref=trace.harness_ref
    )
    assert store.quarantined()[0].reason == "hmac does not cover this payload"


async def test_unsigned_verdict_is_quarantined_when_a_key_is_configured(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    verdict = await verdict_for(env, trace)
    bare = verdict.model_copy(update={"signature": ""})
    assert not store.put_verdict(
        bare, trace_id=trace.trace_id, task_id=trace.task_id, harness_ref=trace.harness_ref
    )
    assert store.quarantined()[0].reason == "unsigned verdict, store expects an hmac"


async def test_a_keyless_store_records_that_it_verified_nothing(
    tmp_path: Path, env: MockEnvironment, harness: MockHarness
) -> None:
    with Store(tmp_path / "nokey") as store:
        trace = await rollout(env, harness, "airline-001")
        verdict = await verdict_for(env, trace)
        assert store.put_verdict(
            verdict, trace_id=trace.trace_id, task_id=trace.task_id, harness_ref=trace.harness_ref
        )
        assert store.sql("SELECT signature_verified FROM verdicts")[0][0] is False


def test_flip_round_trip(store: Store) -> None:
    record = flip(fid="f1")
    store.put_flip(record)
    back = store.flips()
    assert len(back) == 1
    assert back[0].model_dump() == record.model_dump()
    assert back[0].direction == "regression"


def test_flip_ids_are_idempotent(store: Store) -> None:
    store.put_flip(flip(fid="f1"))
    store.put_flip(flip(fid="f1"))
    assert store.counts()["flips"] == 1


def test_flip_filters(store: Store) -> None:
    store.put_flips(
        [
            flip(fid="f1", component_id="a", task_id="t1"),
            flip(fid="f2", component_id="b", task_id="t2", after=True, before=False),
            flip(fid="f3", component_id="a", task_id="t3", run_id="run-b"),
            flip(fid="f4", component_id="a", task_id="t4", provenance=FlipProvenance.PROBE),
        ]
    )
    assert {f.id for f in store.flips(component_id="a")} == {"f1", "f3", "f4"}
    assert {f.id for f in store.flips(run_id="run-b")} == {"f3"}
    assert {f.id for f in store.flips(direction="fix")} == {"f2"}
    assert {f.id for f in store.flips(provenance=FlipProvenance.PROBE)} == {"f4"}
    assert {f.id for f in store.flips(run_ids=["run-a", "run-b"])} == {"f1", "f2", "f3", "f4"}
    assert len(store.flips(limit=2)) == 2


def test_flip_stats_aggregate_across_runs(store: Store) -> None:
    store.put_flips(
        [
            flip(fid="f1", component_id="a", task_id="t1", run_id="run-a"),
            flip(fid="f2", component_id="a", task_id="t2", run_id="run-b"),
            flip(fid="f3", component_id="a", task_id="t3", run_id="run-b", after=True),
            flip(fid="f4", component_id="b", task_id="t1", run_id="run-b"),
        ]
    )
    stats = {s.keys["component_id"]: s for s in store.flip_stats()}
    assert stats["a"].n == 3
    assert stats["a"].n_flipped == 2
    assert stats["a"].n_regressions == 2
    assert stats["a"].n_fixes == 0
    assert stats["a"].flip_rate == pytest.approx(2 / 3)
    assert stats["b"].n == 1

    history = {s.keys["run_id"]: s.n for s in store.component_history("a")}
    assert history == {"run-a": 1, "run-b": 2}


def test_flip_stats_rejects_an_unknown_grouping(store: Store) -> None:
    with pytest.raises(ValueError):
        store.flip_stats(group_by=("mass_bytes",))


def test_probe_round_trip(store: Store) -> None:
    original = probe()
    store.put_probe(original, run_id="run-a")
    back = store.probes()
    assert len(back) == 1
    assert back[0].model_dump() == original.model_dump()
    assert back[0].intervention.key == original.intervention.key


def test_probe_payload_survives_a_substitution(store: Store) -> None:
    original = probe(kind="substitute", payload="replacement text")
    store.put_probe(original)
    assert store.probes()[0].intervention.payload == "replacement text"


def test_probe_cost_is_its_own_line(store: Store) -> None:
    store.put_probes([probe(seed=s) for s in range(3)], run_id="run-a")
    assert store.probe_cost(run_id="run-a") == pytest.approx(1.2)
    assert store.probe_cost(run_id="run-z") == 0.0


async def test_runs_summarizes_every_run(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    store.put_trace(trace, run_id="run-a")
    store.put_flips([flip(fid="f1", run_id="run-a"), flip(fid="f2", run_id="run-b")])
    store.put_probes([probe()], run_id="run-b")
    summaries = {r.run_id: r for r in store.runs()}
    assert summaries["run-a"].n_traces == 1
    assert summaries["run-a"].n_flips == 1
    assert summaries["run-b"].n_flips == 1
    assert summaries["run-b"].n_probes == 1
    assert summaries["run-a"].first_seen is not None


async def test_span_json_column_holds_the_whole_span(
    store: Store, env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await rollout(env, harness, "airline-001")
    store.put_trace(trace)
    rows = store.sql("SELECT span_json FROM spans WHERE kind = 'model_call' LIMIT 1")
    payload = json.loads(rows[0][0])
    assert payload["provenance"]
    assert payload["request"]["prompt"]
