"""M1 in one file: an injected fault goes in, a component comes out.

The default arm probes by damage against the reference harness, so it can and
does name the wrong component. The tests below are split accordingly: the ones
about mechanism assert what the engine is allowed to do, and the ones about
answers assert both a case it gets right and a case it gets wrong.
"""

from __future__ import annotations

import pytest

from harnessgrad.attribute.engine import (
    AttributionEngine,
    DamageProbe,
    ProbeStrategy,
    RestoreProbe,
)
from harnessgrad.attribute.probe import CounterfactualProber, reference_harness
from harnessgrad.attribute.reflective import ReflectiveRanker
from harnessgrad.attribute.stats import StopReason
from harnessgrad.env.mock import MockHarness
from harnessgrad.trace.render import UNATTRIBUTED_ID
from harnessgrad.types import AttributionMethod, TaskSuite
from tests.attribute.conftest import (
    FAULT,
    FAULT_TASKS,
    FakeLLM,
    Scenario,
    hypotheses_json,
    truncated_tool_case,
    with_framing,
)

# The diagnoser is deliberately wrong in the way the field measures it to be
# wrong: it blames the biggest block of prose and ranks the real culprit third.
WRONG_GUESS = hypotheses_json(
    ("system_rules:core", 0.9), ("skill:baggage_policy", 0.5), (FAULT, 0.3)
)


def _prober(scenario: Scenario) -> CounterfactualProber:
    return CounterfactualProber(scenario.env, scenario.harness, scenario.suite)


def _engine(
    scenario: Scenario, *, top_k: int = 4, strategy: ProbeStrategy | None = None
) -> AttributionEngine:
    return AttributionEngine(
        ranker=ReflectiveRanker(client=FakeLLM([WRONG_GUESS])),
        prober=_prober(scenario),
        top_k=top_k,
        strategy=strategy,
    )


# --------------------------------------------------------------------------
# What the default probe is, and what it is not
# --------------------------------------------------------------------------


def test_the_default_probe_damages_and_does_not_repair() -> None:
    """The whole point of the round. Restore undoes the substitute that injected
    the fault, so it cannot be the arm the M1 number rests on."""
    engine = AttributionEngine()
    assert isinstance(engine.strategy, DamageProbe)
    assert engine.strategy.intervention("skill:refund_policy").kind == "ablate"
    assert engine.strategy.oracle is False
    assert RestoreProbe().intervention("skill:refund_policy").kind == "restore"
    assert RestoreProbe().oracle is True


def test_both_shipped_strategies_satisfy_the_protocol() -> None:
    assert isinstance(DamageProbe(), ProbeStrategy)
    assert isinstance(RestoreProbe(), ProbeStrategy)


async def test_the_report_says_which_probe_produced_the_number(scenario: Scenario) -> None:
    """An oracle result that is not labelled an oracle is the failure mode."""
    damage = await _engine(scenario).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    oracle = await _engine(scenario, strategy=RestoreProbe()).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    assert (damage.probe_strategy, damage.oracle_probe) == ("damage", False)
    assert (oracle.probe_strategy, oracle.oracle_probe) == ("restore", True)
    assert {c.intervention.kind for c in damage.campaigns} == {"ablate"}
    assert {c.intervention.kind for c in oracle.campaigns} == {"restore"}


async def test_a_run_with_no_prober_claims_no_strategy(scenario: Scenario) -> None:
    report = await AttributionEngine().attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    assert report.probe_strategy == ""
    assert report.oracle_probe is False


async def test_the_damage_arm_never_reads_the_pristine_text_of_its_suspects(
    scenario: Scenario,
) -> None:
    """Ablation is applied to the reference harness, so the only thing the probe
    needs to know about a candidate is its id."""
    engine = _engine(scenario)
    reference = reference_harness(scenario.harness)
    assert isinstance(reference, MockHarness)
    # The reference is the harness before this round's damage, not a hint about
    # where the damage is: restoring an untouched component is a no-op.
    assert reference.texts[FAULT] != scenario.harness.texts[FAULT]
    assert reference.texts["system_rules:core"] == scenario.harness.texts["system_rules:core"]

    report = await engine.attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    assert all(c.intervention.payload is None for c in report.campaigns)


# --------------------------------------------------------------------------
# Answers: one it gets right, one it gets wrong
# --------------------------------------------------------------------------


async def test_the_engine_recovers_an_ablated_tool_description(scenario: Scenario) -> None:
    report = await _engine(scenario).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    top = report.attributions[0]
    assert top.component_id == FAULT
    assert top.score == 1.0
    assert top.evidence.method is AttributionMethod.CAUSAL
    assert top.evidence.flip_rate == 1.0
    assert top.evidence.ci_low is not None and top.evidence.ci_low > 0.0
    assert report.method is AttributionMethod.CAUSAL


async def test_the_engine_blames_the_wrong_component_on_a_clipped_tool_result(
    suite: TaskSuite,
) -> None:
    """The case the structural prior is exactly wrong about.

    `tool_impl` text is never rendered into a model prompt, so a tool whose
    result lost a field contributes zero bytes to the model call that later
    wanted it, and the one direction the mask is supposed to be exact in rules
    the true culprit out. Ablating the memory policy reproduces the same dead
    span, so the probe measures a real effect and still answers wrong.
    """
    case = await truncated_tool_case(suite)
    engine = AttributionEngine(
        ranker=ReflectiveRanker(client=FakeLLM([hypotheses_json(("skill:baggage_policy", 0.6))])),
        prober=CounterfactualProber(case.env, case.harness, suite),
        top_k=4,
    )

    report = await engine.attribute(
        case.cluster, case.traces, verdicts=case.verdicts, universe=case.universe
    )
    top = report.attributions[0]

    assert case.truth == "tool_impl:lookup_reservation"
    assert top.component_id != case.truth
    assert top.component_id == "memory_policy:recent_first"
    assert top.evidence.method is AttributionMethod.CAUSAL
    assert top.evidence.flip_rate == 1.0
    assert case.truth in report.ruled_out


# --------------------------------------------------------------------------
# Evidence, exoneration and the gradient
# --------------------------------------------------------------------------


async def test_a_causal_verdict_needs_more_than_one_trial(scenario: Scenario) -> None:
    """One task in the cluster means one trial, which is an anecdote."""
    single = scenario.cluster.model_copy(update={"task_ids": [FAULT_TASKS[0]]})
    report = await _engine(scenario).attribute(
        single, scenario.traces[:1], verdicts=scenario.verdicts, universe=scenario.universe
    )
    measured = {c.intervention.component_id: c for c in report.campaigns}

    assert measured[FAULT].n_trials == 1
    assert measured[FAULT].flip_rate == 1.0
    assert measured[FAULT].decision is StopReason.EXHAUSTED
    assert report.attributions[0].component_id == FAULT
    assert report.gradients == []


async def test_the_attribution_carries_the_trial_count_it_rests_on(scenario: Scenario) -> None:
    report = await _engine(scenario).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    measured = {c.intervention.component_id: c for c in report.campaigns}
    top = report.attributions[0]

    assert top.evidence.n_probes == measured[top.component_id].n_trials == len(FAULT_TASKS)
    assert "4 trials" in top.evidence.rationale
    assert "span_outcome" in top.evidence.rationale


async def test_exonerated_is_the_diagnosers_blame_that_the_probe_took_back(
    scenario: Scenario,
) -> None:
    """Narrower than `cleared`, and deliberately so. The spec's exonerated list is
    labelled negative data for the ranker, so a component the ranker never named
    is on `cleared` and not on `exonerated`."""
    report = await _engine(scenario).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    named = {a.component_id for a in report.attributions if a.evidence.confidence is not None}

    assert "system_rules:core" in report.exonerated
    assert set(report.exonerated) <= set(report.cleared)
    assert set(report.exonerated) <= named
    assert FAULT not in report.cleared
    assert report.gradients[0].exonerated == report.exonerated


async def test_a_probe_with_no_diagnoser_clears_but_exonerates_nobody(
    scenario: Scenario,
) -> None:
    report = await AttributionEngine(prober=_prober(scenario), top_k=4).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    assert report.cleared
    assert report.exonerated == []


async def test_the_gradient_carries_credit_support_and_an_interval(scenario: Scenario) -> None:
    report = await _engine(scenario).attribute(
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
    report = await _engine(scenario).attribute(
        small, scenario.traces[:2], verdicts=scenario.verdicts, universe=scenario.universe
    )
    measured = {c.intervention.component_id: c for c in report.campaigns}

    assert measured[FAULT].flip_rate == 1.0
    assert measured[FAULT].n_trials == 2
    assert report.gradients == []


async def test_the_gradient_support_is_the_tasks_that_flipped(scenario: Scenario) -> None:
    """Routed through the consensus gate, so support is read off a gated cluster
    rather than supplied by this module."""
    report = await _engine(scenario).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    gradient = report.gradients[0]
    measured = {c.intervention.component_id: c for c in report.campaigns}

    assert gradient.support == measured[FAULT].flipped_task_ids
    assert len(gradient.support) >= 3


# --------------------------------------------------------------------------
# The free arms, and the framing bytes that are not a component
# --------------------------------------------------------------------------


async def test_structural_alone_blames_the_wrong_component(scenario: Scenario) -> None:
    """The honest structural-only arm of the M1 table. A deleted component has no
    bytes to rank, so mass puts the biggest prose block first and is wrong."""
    report = await AttributionEngine().attribute(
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


async def test_render_framing_never_reaches_a_probe(scenario: Scenario) -> None:
    """End to end through the leak path. Framing bytes flow from the renderer into
    span mass, and if the ranker keeps them the prober asks the harness to ablate
    a component that does not exist."""
    framed = [with_framing(trace, 4000) for trace in scenario.traces]
    verdicts = {tr.trace_id: v for tr, v in zip(framed, scenario.verdicts.values(), strict=True)}

    report = await _engine(scenario).attribute(
        scenario.cluster, framed, verdicts=verdicts, universe=scenario.universe
    )
    ranked = {a.component_id for a in report.attributions}

    assert any(UNATTRIBUTED_ID in tr.mass() for tr in framed)
    assert UNATTRIBUTED_ID not in ranked
    assert ranked <= set(scenario.universe)
    assert UNATTRIBUTED_ID not in {c.intervention.component_id for c in report.campaigns}


async def test_an_unmeasured_score_never_reaches_a_measured_one(scenario: Scenario) -> None:
    report = await _engine(scenario).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    unmeasured = [
        a for a in report.attributions if a.evidence.method is not AttributionMethod.CAUSAL
    ]

    assert unmeasured
    assert max(a.score for a in unmeasured) <= AttributionEngine().weights.unmeasured_ceiling


async def test_the_mask_reports_who_was_not_in_the_room(scenario: Scenario) -> None:
    report = await AttributionEngine().attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )

    assert "tool_impl:lookup_reservation" in report.ruled_out
    assert "system_rules:core" not in report.ruled_out


# --------------------------------------------------------------------------
# What it costs
# --------------------------------------------------------------------------


async def test_the_damage_arm_pays_for_its_own_baselines(scenario: Scenario) -> None:
    """The cluster's rollouts were measured on the damaged harness, so they are
    not baselines for a probe that damages the reference instead."""
    report = await _engine(scenario).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    probes = sum(c.n_trials for c in report.campaigns)

    assert report.rollouts_spent == pytest.approx(len(FAULT_TASKS) + probes)


async def test_the_oracle_arm_reuses_the_rollouts_that_made_the_cluster(
    scenario: Scenario,
) -> None:
    report = await _engine(scenario, strategy=RestoreProbe()).attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    probes = sum(c.n_trials for c in report.campaigns)

    assert report.rollouts_spent == pytest.approx(probes)


async def test_probing_stops_at_the_first_wave_that_reproduces_anything(
    scenario: Scenario,
) -> None:
    engine = _engine(scenario, top_k=2)
    report = await engine.attribute(
        scenario.cluster, scenario.traces, verdicts=scenario.verdicts, universe=scenario.universe
    )
    flipped = [c for c in report.campaigns if c.flip_rate > 0.0]

    assert flipped
    assert len(report.campaigns) % 2 == 0
    assert len(report.campaigns) <= 2 * engine.max_waves
