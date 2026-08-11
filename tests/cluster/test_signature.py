import pytest

from harnessgrad.cluster.signature import (
    observe,
    observe_all,
    primary_failing_check,
    signature_of,
    strip_step_prefix,
)
from harnessgrad.env.mock import MockEnvironment, MockHarness
from harnessgrad.types import Check, TaskSuite, Verdict

from .conftest import ablated, episodes


async def test_a_passing_episode_is_not_an_observation(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    for task, trace, verdict in await episodes(env, harness, suite):
        assert verdict.passed
        assert observe(task, trace, verdict) is None
        with pytest.raises(ValueError):
            signature_of(trace, verdict)


async def test_ablating_one_component_produces_observations(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    damaged = ablated(harness, "tool_description:lookup_reservation")
    seen = observe_all(await episodes(env, damaged, suite))
    assert {o.task_id for o in seen} == {"airline-001", "airline-002", "airline-003", "airline-005"}
    assert len({o.signature.key for o in seen}) == 1


async def test_description_and_impl_faults_differ_at_step_level(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    """Same task, same tool, different terminal span. This is the 14.2% case."""
    task = suite.get("airline-001")

    by_kind: dict[str, str] = {}
    for cid in ("tool_description:lookup_reservation", "tool_impl:lookup_reservation"):
        damaged = ablated(harness, cid)
        trace = await env.rollout(damaged, task, seed=0)
        verdict = await env.verify(task, trace)
        seen = observe(task, trace, verdict)
        assert seen is not None
        by_kind[cid] = seen.signature.terminal_span_kind

    assert by_kind["tool_description:lookup_reservation"] == "model_call"
    assert by_kind["tool_impl:lookup_reservation"] == "tool_call"


async def test_mask_drops_the_ablated_component(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    task = suite.get("airline-001")
    one = ablated(harness, "tool_description:lookup_reservation")
    two = ablated(one, "skill:baggage_policy")

    signatures = []
    for candidate in (one, two):
        trace = await env.rollout(candidate, task, seed=0)
        verdict = await env.verify(task, trace)
        signatures.append(signature_of(trace, verdict))

    assert signatures[0].failing_check == signatures[1].failing_check
    assert signatures[0].terminal_span_kind == signatures[1].terminal_span_kind
    # Different set of components in the room, so a different cluster.
    assert signatures[0].mask_signature != signatures[1].mask_signature


async def test_invariant_failure_lands_on_the_middleware_span(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    task = suite.get("airline-001")
    damaged = ablated(harness, "middleware:redact_pii")
    trace = await env.rollout(damaged, task, seed=0)
    verdict = await env.verify(task, trace)
    seen = observe(task, trace, verdict)
    assert seen is not None
    assert seen.signature.failing_check == "pii_redacted"
    assert seen.signature.terminal_span_kind == "middleware"


def test_primary_check_ignores_soft_checks() -> None:
    verdict = Verdict(
        reward=0.0,
        checks=[
            Check(name="style", passed=False, severity="soft"),
            Check(name="step0:verify_identity", passed=False, severity="task"),
        ],
    )
    check = primary_failing_check(verdict)
    assert check is not None
    assert check.name == "step0:verify_identity"


def test_primary_check_is_none_when_everything_passes() -> None:
    assert primary_failing_check(Verdict(reward=1.0, checks=[])) is None


def test_strip_step_prefix_merges_the_same_failure_at_different_positions() -> None:
    assert strip_step_prefix("step7:select:lookup_reservation") == "select:lookup_reservation"
    assert strip_step_prefix("pii_redacted") == "pii_redacted"


async def test_check_name_normalizer_is_applied_to_the_signature(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    task = suite.get("airline-001")
    damaged = ablated(harness, "tool_description:lookup_reservation")
    trace = await env.rollout(damaged, task, seed=0)
    verdict = await env.verify(task, trace)
    signature = signature_of(trace, verdict, check_name=strip_step_prefix)
    assert signature.failing_check == "select:lookup_reservation"


async def test_observation_carries_whole_trace_mass(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    task = suite.get("airline-001")
    damaged = ablated(harness, "tool_description:lookup_reservation")
    trace = await env.rollout(damaged, task, seed=0)
    seen = observe(task, trace, await env.verify(task, trace))
    assert seen is not None
    assert seen.mass == trace.mass()
    # An ablated component contributes no bytes, so it cannot be blamed by mass.
    assert "tool_description:lookup_reservation" not in seen.mass
    assert seen.terminal_span_id == "airline-001:s1:model"
