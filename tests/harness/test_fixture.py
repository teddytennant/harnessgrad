"""The fixture is a shared contract too, so it gets checked against the mock."""

from __future__ import annotations

from harnessgrad.env.mock import (
    MockEnvironment,
    default_harness,
    default_suite,
    ground_truth_flips,
)
from harnessgrad.harness import GitHarness
from harnessgrad.types import Intervention
from tests.harness.fixture import as_mock_harness

BAGGAGE = "skill:baggage_policy"


def test_every_component_declares_what_the_mock_declares(harness: GitHarness) -> None:
    bridged = as_mock_harness(harness)
    reference = default_harness()
    for cid in reference.components():
        assert bridged.capabilities_of(cid) == reference.capabilities_of(cid), cid


def test_the_ground_truth_oracle_agrees(harness: GitHarness) -> None:
    bridged = as_mock_harness(harness)
    suite = default_suite()
    for cid in bridged.components():
        assert ground_truth_flips(bridged, suite, cid) == ground_truth_flips(
            default_harness(), suite, cid
        ), cid


async def test_a_git_candidate_runs_against_the_mock_environment(harness: GitHarness) -> None:
    env = MockEnvironment()
    task = default_suite().get("airline-004")

    trace = await env.rollout(as_mock_harness(harness), task, seed=0)
    assert (await env.verify(task, trace)).passed

    ablated = harness.with_intervention(Intervention(component_id=BAGGAGE, kind="ablate"))
    trace = await env.rollout(as_mock_harness(ablated), task, seed=0)
    verdict = await env.verify(task, trace)
    assert not verdict.passed
    assert "quote_baggage_fee" in verdict.feedback


async def test_restore_through_git_puts_the_capability_back(harness: GitHarness) -> None:
    env = MockEnvironment()
    task = default_suite().get("airline-004")
    ablated = harness.with_intervention(Intervention(component_id=BAGGAGE, kind="ablate"))
    restored = ablated.with_intervention(Intervention(component_id=BAGGAGE, kind="restore"))
    trace = await env.rollout(as_mock_harness(restored), task, seed=0)
    assert (await env.verify(task, trace)).passed
