"""End to end on the mock: damage one component, cluster, gate, emit."""

from harnessgrad.cluster import (
    cluster_failures,
    consensus_gate,
    emit_gradient,
    observe_all,
    strip_step_prefix,
)
from harnessgrad.env.mock import MockEnvironment, MockHarness
from harnessgrad.types import (
    AttributionEvidence,
    AttributionMethod,
    FailureCode,
    TaskSuite,
)

from .conftest import ablated, episodes


async def test_injected_fault_clears_the_gate_and_produces_a_gradient(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    damaged = ablated(harness, "tool_description:lookup_reservation")
    clusters = cluster_failures(observe_all(await episodes(env, damaged, suite)))
    report = consensus_gate(clusters)

    assert len(report.admitted) == 1
    (supported,) = report.admitted
    assert supported.support_tasks == [
        "airline-001",
        "airline-002",
        "airline-003",
        "airline-005",
    ]

    gradient = emit_gradient(
        supported,
        component_id="tool_description:lookup_reservation",
        credit=1.0,
        ci_low=0.55,
        ci_high=1.0,
        evidence=AttributionEvidence(method=AttributionMethod.CAUSAL, flip_rate=1.0),
        exonerated=["system_rules:core"],
    )
    assert gradient.significant
    assert gradient.code is FailureCode.TOOL_WRONG_SELECTION
    assert len(set(gradient.support)) >= 3


async def test_a_single_task_fault_is_gated_out(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    """Only airline-005 needs the memory policy, so no edit may be proposed for it."""
    damaged = ablated(harness, "memory_policy:recent_first")
    clusters = cluster_failures(observe_all(await episodes(env, damaged, suite)))
    report = consensus_gate(clusters)

    assert [c.support for c in clusters] == [1]
    assert not report.admitted
    assert report.rejected[0].cluster.code is FailureCode.CONTEXT_NEEDED_FACT_EVICTED


async def test_two_faults_land_in_two_clusters(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    damaged = ablated(
        ablated(harness, "tool_description:lookup_reservation"),
        "middleware:redact_pii",
    )
    clusters = cluster_failures(observe_all(await episodes(env, damaged, suite)))
    codes = {c.code for c in clusters}
    assert FailureCode.TOOL_WRONG_SELECTION in codes
    assert FailureCode.POLICY_SAFETY_VIOLATION in codes


async def test_the_exoneration_case_produces_no_failures_at_all(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    """cite_policy has two providers, so ablating one flips nothing to cluster."""
    damaged = ablated(harness, "skill:refund_policy")
    observations = observe_all(await episodes(env, damaged, suite))
    assert {o.task_id for o in observations} == {"airline-006"}
    assert not consensus_gate(cluster_failures(observations)).admitted


async def test_step_prefix_normalization_merges_positions(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite
) -> None:
    damaged = ablated(harness, "tool_impl:change_flight")
    observations = observe_all(await episodes(env, damaged, suite), check_name=strip_step_prefix)
    assert {o.signature.failing_check for o in observations} == {"call:change_flight"}
