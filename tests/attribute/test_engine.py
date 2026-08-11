"""M1 in one file: an injected fault goes in, the component that caused it comes out."""

from __future__ import annotations

from harnessgrad.attribute.engine import AttributionEngine
from harnessgrad.attribute.probe import CounterfactualProber
from harnessgrad.attribute.reflective import ReflectiveRanker
from harnessgrad.attribute.stats import StopReason
from harnessgrad.types import AttributionMethod
from tests.attribute.conftest import FAULT, FAULT_TASKS, FakeLLM, Scenario, hypotheses_json

# The diagnoser is deliberately wrong in the way the field measures it to be
# wrong: it blames the biggest block of prose and ranks the real culprit third.
WRONG_GUESS = hypotheses_json(
    ("system_rules:core", 0.9), ("skill:baggage_policy", 0.5), (FAULT, 0.3)
)


def _prober(scenario: Scenario) -> CounterfactualProber:
    return CounterfactualProber(scenario.env, scenario.harness, scenario.suite)


async def test_the_engine_recovers_the_injected_fault(scenario: Scenario) -> None:
    client = FakeLLM([WRONG_GUESS])
    engine = AttributionEngine(
        ranker=ReflectiveRanker(client=client), prober=_prober(scenario), top_k=4
    )

    report = await engine.attribute(
        scenario.cluster,
        scenario.traces,
        verdicts=scenario.verdicts,
        universe=scenario.universe,
    )

    top = report.attributions[0]
    assert top.component_id == FAULT
    assert top.score == 1.0
    assert top.evidence.method is AttributionMethod.CAUSAL
    assert top.evidence.flip_rate == 1.0
    assert top.evidence.ci_low is not None and top.evidence.ci_low > 0.0
    assert report.method is AttributionMethod.CAUSAL
    assert len(client.calls) == 1


async def test_the_probe_overrules_the_diagnoser_and_labels_the_negative(
    scenario: Scenario,
) -> None:
    client = FakeLLM([WRONG_GUESS])
    engine = AttributionEngine(
        ranker=ReflectiveRanker(client=client), prober=_prober(scenario), top_k=4
    )

    report = await engine.attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    cleared = {
        c.intervention.component_id for c in report.campaigns if c.decision is StopReason.CLEARED
    }

    assert "system_rules:core" in report.exonerated
    assert cleared == set(report.exonerated)
    assert FAULT not in report.exonerated
    # Exonerations are the labelled negatives, so they ride along with the gradient.
    assert report.gradients[0].exonerated == report.exonerated


async def test_the_gradient_carries_credit_support_and_an_interval(scenario: Scenario) -> None:
    client = FakeLLM([WRONG_GUESS])
    engine = AttributionEngine(
        ranker=ReflectiveRanker(client=client), prober=_prober(scenario), top_k=4
    )

    report = await engine.attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    assert len(report.gradients) == 1
    gradient = report.gradients[0]
    assert gradient.component_id == FAULT
    assert gradient.credit == 1.0
    assert gradient.significant
    assert sorted(gradient.support) == sorted(FAULT_TASKS)
    assert gradient.code is scenario.cluster.code
    assert gradient.evidence.method is AttributionMethod.CAUSAL


async def test_a_cluster_of_two_tasks_produces_no_gradient(scenario: Scenario) -> None:
    """Support is a structural gate, not a warning. Two tasks cannot justify an edit."""
    small = scenario.cluster.model_copy(update={"task_ids": list(FAULT_TASKS[:2])})
    engine = AttributionEngine(
        ranker=ReflectiveRanker(client=FakeLLM([WRONG_GUESS])), prober=_prober(scenario), top_k=4
    )

    report = await engine.attribute(
        small, scenario.traces[:2], verdicts=scenario.verdicts, universe=scenario.universe
    )
    measured = {c.intervention.component_id: c for c in report.campaigns}

    assert measured[FAULT].decision is StopReason.CAUSAL
    assert report.gradients == []


async def test_structural_alone_blames_the_wrong_component(scenario: Scenario) -> None:
    """The honest structural-only arm of the M1 table. A deleted component has no
    bytes to rank, so mass puts the biggest prose block first and is wrong."""
    engine = AttributionEngine()

    report = await engine.attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    assert report.method is AttributionMethod.STRUCTURAL
    assert report.attributions[0].component_id != FAULT
    assert report.gradients == []
    assert report.exonerated == []
    # It does still hand the culprit to the next layer, for free.
    assert report.absent == [FAULT]
    assert FAULT in {a.component_id for a in report.attributions}


async def test_reflective_alone_reports_a_guess_and_nothing_more(scenario: Scenario) -> None:
    client = FakeLLM([WRONG_GUESS])
    engine = AttributionEngine(ranker=ReflectiveRanker(client=client))

    report = await engine.attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    assert report.method is AttributionMethod.REFLECTIVE
    assert report.attributions[0].component_id == "system_rules:core"
    assert report.attributions[0].evidence.confidence == 0.9
    assert report.gradients == []
    assert report.exonerated == []


async def test_an_unmeasured_score_never_reaches_a_measured_one(scenario: Scenario) -> None:
    client = FakeLLM([WRONG_GUESS])
    engine = AttributionEngine(
        ranker=ReflectiveRanker(client=client), prober=_prober(scenario), top_k=4
    )

    report = await engine.attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    unmeasured = [
        a for a in report.attributions if a.evidence.method is not AttributionMethod.CAUSAL
    ]

    assert unmeasured
    assert max(a.score for a in unmeasured) <= engine.weights.unmeasured_ceiling


async def test_the_mask_reports_who_was_not_in_the_room(scenario: Scenario) -> None:
    report = await AttributionEngine().attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    assert "tool_impl:lookup_reservation" in report.ruled_out
    assert "system_rules:core" not in report.ruled_out


async def test_the_cluster_rollouts_are_reused_as_baselines(scenario: Scenario) -> None:
    prober = _prober(scenario)
    engine = AttributionEngine(prober=prober, top_k=2)

    report = await engine.attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    assert prober.baselines.rollouts_spent == 0.0
    assert report.rollouts_spent == 2 * len(FAULT_TASKS)
