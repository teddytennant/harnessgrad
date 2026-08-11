"""The sweep: measured flips, resumable state, and no silent no-ops."""

from __future__ import annotations

from pathlib import Path

import pytest

from harnessgrad.env.mock import (
    MockEnvironment,
    MockHarness,
    default_harness,
    default_suite,
    ground_truth_flips,
)
from harnessgrad.predict.faultgen import (
    FaultInjector,
    InMemorySweepStore,
    JsonlSweepStore,
    MisorderInstructions,
    SilentInterventionError,
    TruncateDescription,
)
from harnessgrad.types import (
    ComponentKind,
    ComponentRef,
    FlipProvenance,
    Harness,
    Intervention,
    Split,
)

DESCRIPTION = "tool_description:lookup_reservation"
REFUND = "skill:refund_policy"


def _injector(**kwargs: object) -> FaultInjector:
    suite = default_suite()
    return FaultInjector(MockEnvironment(suite), suite, **kwargs)  # type: ignore[arg-type]


async def test_sweep_recovers_the_ground_truth_flip_set() -> None:
    harness = default_harness()
    suite = default_suite()
    injector = _injector(mutators=[TruncateDescription()])
    report = await injector.sweep(harness, components=[DESCRIPTION])

    assert len(report.faults) == 1
    fault = report.faults[0]
    assert fault.component_id == DESCRIPTION
    assert fault.harness_ref == harness.git_ref()
    expected = ground_truth_flips(harness, suite, DESCRIPTION)
    assert set(fault.expected_flips) == expected
    assert {r.task_id for r in report.regressions} == expected


async def test_a_second_provider_is_not_blamed() -> None:
    """Truncating the refund skill kills its sole capability and nothing shared."""
    harness = default_harness()
    suite = default_suite()
    injector = _injector(mutators=[TruncateDescription()])
    report = await injector.sweep(harness, components=[REFUND])

    flipped = {r.task_id for r in report.regressions}
    assert flipped == ground_truth_flips(harness, suite, REFUND)
    # cite_policy also comes from system_rules:core, so the tasks that need it hold.
    assert "airline-003" not in flipped
    assert "airline-007" not in flipped


async def test_records_carry_what_the_predictor_needs() -> None:
    harness = default_harness()
    injector = _injector(mutators=[TruncateDescription()], run_id="run-1")
    report = await injector.sweep(harness, components=[DESCRIPTION])

    assert len(report.records) == len(default_suite())
    for record in report.records:
        assert record.provenance is FlipProvenance.INJECTION
        assert record.intervention_kind == "substitute"
        assert record.component_kind is ComponentKind.TOOL_DESCRIPTION
        assert record.harness_ref == harness.git_ref()
        assert record.run_id == "run-1"
        assert record.mass_bytes > 0
        assert record.split in set(Split)
    assert len({r.id for r in report.records}) == len(report.records)


async def test_splits_can_be_restricted() -> None:
    injector = _injector(mutators=[TruncateDescription()])
    report = await injector.sweep(default_harness(), components=[DESCRIPTION], splits=[Split.TRAIN])
    assert {r.split for r in report.records} == {Split.TRAIN}


async def test_plan_is_deterministic_and_only_lists_applicable_mutators() -> None:
    harness = default_harness()
    injector = _injector()
    first = injector.plan(harness, seeds=(0, 1))
    assert first == injector.plan(harness, seeds=(0, 1))
    assert len({p.fault_id for p in first}) == len(first)
    refs = harness.components()
    for plan in first:
        mutator = next(m for m in injector.mutators if m.name == plan.mutator)
        assert refs[plan.component_id].kind in mutator.applies_to
    # Two seeds per (component, mutator) pair.
    assert len(first) == 2 * len({(p.component_id, p.mutator) for p in first})


async def test_declining_mutators_are_reported_not_recorded() -> None:
    harness = default_harness()
    injector = _injector()
    report = await injector.sweep(harness, components=[DESCRIPTION])

    # A one line tool description carries no worked example, so that mutator has
    # nothing to remove and says so instead of inventing damage.
    assert {name.split("@")[0] for name, _ in report.skipped} == {"remove_example_block"}
    assert {f.fault_id.split("@")[0] for f in report.faults} == {"truncate_description"}
    assert all(reason for _, reason in report.skipped)


async def test_max_faults_caps_the_campaign() -> None:
    injector = _injector()
    report = await injector.sweep(default_harness(), max_faults=3)
    assert len(report.faults) + len(report.skipped) == 3


async def test_a_resumed_sweep_does_not_redo_committed_faults(tmp_path: Path) -> None:
    harness = default_harness()
    store = JsonlSweepStore(tmp_path / "sweep.jsonl")

    first = _injector(store=store)
    partial = await first.sweep(harness, max_faults=4)
    assert partial.faults

    second = _injector(store=JsonlSweepStore(tmp_path / "sweep.jsonl"))
    env = second.env
    assert isinstance(env, MockEnvironment)
    before = env.rollouts
    resumed = await second.sweep(harness, max_faults=4)
    assert env.rollouts == before
    assert {f.fault_id for f in resumed.faults} == {f.fault_id for f in partial.faults}

    third = _injector(store=JsonlSweepStore(tmp_path / "sweep.jsonl"))
    full = await third.sweep(harness, max_faults=8)
    assert {f.fault_id for f in partial.faults} <= {f.fault_id for f in full.faults}
    assert len(full.faults) >= len(partial.faults)
    assert len({f.fault_id for f in full.faults}) == len(full.faults)


async def test_a_fault_interrupted_mid_flight_is_redone(tmp_path: Path) -> None:
    path = tmp_path / "sweep.jsonl"
    harness = default_harness()
    store = JsonlSweepStore(path)
    await _injector(store=store, mutators=[TruncateDescription()]).sweep(
        harness, components=[DESCRIPTION]
    )

    # Drop the commit marker and mangle the tail, as a kill mid write would.
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + '{"type": "flip", "fau')

    resumed = JsonlSweepStore(path)
    assert resumed.completed() == set()
    assert resumed.load() == ([], [])

    report = await _injector(store=resumed, mutators=[TruncateDescription()]).sweep(
        harness, components=[DESCRIPTION]
    )
    assert len(report.faults) == 1
    assert len(report.records) == len(default_suite())


async def test_a_full_campaign_stays_inside_the_ground_truth() -> None:
    """Text damage can only take capability away, so a flip set can never exceed ablation's."""
    harness = default_harness()
    suite = default_suite()
    report = await _injector().sweep(harness, seeds=(0, 1))

    assert len(report.faults) >= 20
    for fault in report.faults:
        truth = ground_truth_flips(harness, suite, fault.component_id)
        assert set(fault.expected_flips) <= truth, fault.detail
    assert report.regressions
    assert len(report.flips) < len(report.records)


async def test_a_harmless_edit_is_recorded_as_a_negative() -> None:
    # Nothing in the suite depends on the order of the escalation rules, so
    # permuting them is a real edit with no consequence. system_rules:core is
    # not interchangeable here: one task does depend on its order.
    injector = _injector(mutators=[MisorderInstructions()])
    report = await injector.sweep(default_harness(), components=["system_rules:escalation"])

    assert len(report.faults) == 1
    assert report.faults[0].expected_flips == []
    assert len(report.records) == len(default_suite())
    assert all(r.direction == "none" for r in report.records)


async def test_in_memory_store_is_the_default() -> None:
    injector = _injector(mutators=[TruncateDescription()])
    assert isinstance(injector.store, InMemorySweepStore)
    report = await injector.sweep(default_harness(), components=[DESCRIPTION])
    assert injector.store.completed() == {f.fault_id for f in report.faults}


class _DeafHarness:
    """Accepts an intervention and ignores it. Every label from it would be a lie."""

    def __init__(self, inner: MockHarness) -> None:
        self.inner = inner

    def components(self) -> dict[str, ComponentRef]:
        return self.inner.components()

    def read(self, cid: str) -> str:
        return self.inner.read(cid)

    def git_ref(self) -> str:
        return self.inner.git_ref()

    def checksum_immutables(self) -> dict[str, str]:
        return self.inner.checksum_immutables()

    def with_intervention(self, intervention: Intervention) -> Harness:
        return self


async def test_a_harness_that_ignores_interventions_fails_loudly() -> None:
    injector = _injector(mutators=[TruncateDescription()])
    with pytest.raises(SilentInterventionError):
        await injector.sweep(_DeafHarness(default_harness()), components=[DESCRIPTION])
