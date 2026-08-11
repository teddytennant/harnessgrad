import pytest
from pydantic import ValidationError

from harnessgrad.cluster.consensus import (
    SupportedCluster,
    accounting,
    consensus_gate,
    emit_gradient,
)
from harnessgrad.types import (
    MIN_CLUSTER_SUPPORT,
    AttributionEvidence,
    AttributionMethod,
    ClusterSignature,
    FailureCluster,
    FailureCode,
    Gradient,
)

SIGNATURE = ClusterSignature("step1:select:lookup_reservation", "model_call", "abc123")


def cluster(*task_ids: str, cid: str = "cl_test") -> FailureCluster:
    return FailureCluster(
        id=cid,
        code=FailureCode.TOOL_WRONG_SELECTION,
        leaf="airline.model_call.step1_select_lookup_reservation.00",
        signature=SIGNATURE,
        task_ids=list(task_ids),
        trace_ids=[f"trace-{t}" for t in task_ids],
        mass={"system_rules:core": 120},
    )


def evidence() -> AttributionEvidence:
    return AttributionEvidence(
        method=AttributionMethod.CAUSAL,
        flip_rate=1.0,
        ci_low=0.6,
        ci_high=1.0,
        n_probes=12,
        n_seeds=3,
    )


def test_gate_admits_three_distinct_tasks() -> None:
    report = consensus_gate([cluster("t1", "t2", "t3")])
    assert report.admitted_ids == ["cl_test"]
    assert not report.rejected
    assert report


def test_gate_rejects_two_distinct_tasks() -> None:
    report = consensus_gate([cluster("t1", "t2")])
    assert not report.admitted
    assert report.rejected_ids == ["cl_test"]
    assert "below minimum 3" in report.rejected[0].reason
    assert not report


def test_repeating_one_task_is_not_support() -> None:
    """Ten seeds of task 47 is still one task, which is the whole point."""
    report = consensus_gate([cluster("t47", "t47", "t47", "t47")])
    assert not report.admitted
    assert report.rejected[0].support == 1


def test_min_support_can_be_raised_but_not_lowered() -> None:
    assert consensus_gate([cluster("t1", "t2", "t3")], min_support=4).rejected
    with pytest.raises(ValueError, match="never lowered"):
        consensus_gate([cluster("t1", "t2", "t3")], min_support=2)


def test_supported_cluster_cannot_be_constructed_directly() -> None:
    """Layer two of the gate. The gate is the only producer of this type."""
    with pytest.raises(TypeError):
        SupportedCluster(cluster("t1", "t2", "t3"), MIN_CLUSTER_SUPPORT)


def test_emit_gradient_takes_its_support_from_the_gated_cluster() -> None:
    (supported,) = consensus_gate([cluster("t3", "t1", "t2", "t1")]).admitted
    gradient = emit_gradient(
        supported,
        component_id="tool_description:lookup_reservation",
        credit=0.82,
        ci_low=0.41,
        ci_high=0.97,
        evidence=evidence(),
    )
    assert gradient.support == ["t1", "t2", "t3"]
    assert gradient.cluster_id == "cl_test"
    assert gradient.code is FailureCode.TOOL_WRONG_SELECTION
    assert gradient.significant


def test_a_thin_cluster_cannot_reach_the_gradient_constructor() -> None:
    """Layer one. There is no gated object to pass, so the call cannot be written."""
    report = consensus_gate([cluster("t1", "t2")])
    assert report.admitted == ()


def test_gradient_itself_still_refuses_thin_support() -> None:
    """Layer three, for anyone who skips this package entirely."""
    with pytest.raises(ValidationError):
        Gradient(
            cluster_id="cl_test",
            code=FailureCode.TOOL_WRONG_SELECTION,
            component_id="tool_description:lookup_reservation",
            credit=1.0,
            ci_low=0.5,
            ci_high=0.9,
            support=["t1", "t1", "t2"],
            evidence=evidence(),
        )


def test_supported_cluster_exposes_what_the_ranker_needs() -> None:
    (supported,) = consensus_gate([cluster("t1", "t2", "t3")]).admitted
    assert supported.support == 3
    assert supported.min_support == MIN_CLUSTER_SUPPORT
    assert supported.cluster.id == "cl_test"
    assert "cl_test" in repr(supported)


def test_accounting_separates_episodes_from_tasks() -> None:
    counted = accounting(cluster("t1", "t1", "t2", "t3"))
    assert counted.observations == 4
    assert counted.distinct_tasks == 3
    assert counted.distinct_traces == 3
    assert counted.per_task == {"t1": 2, "t2": 1, "t3": 1}
    assert counted.repeated_tasks == ["t1"]


def test_gate_keeps_rejected_clusters_for_the_next_batch() -> None:
    report = consensus_gate([cluster("t1", "t2", "t3", cid="wide"), cluster("t9", cid="thin")])
    assert report.admitted_ids == ["wide"]
    assert report.rejected_ids == ["thin"]
    assert report.rejected[0].cluster.leaf.startswith("airline.")
