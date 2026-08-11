"""The M1 claim, stated as assertions.

Every threshold below was read off a run and then written down. None of them
were picked first. The measured values are in the comment on each test so a
future change that moves a number is visible as a diff rather than as a guess.
"""

from __future__ import annotations

import asyncio

import pytest

from harnessgrad.attribute.engine import AttributionEngine
from harnessgrad.attribute.probe import CounterfactualProber
from harnessgrad.attribute.reflective import ReflectiveRanker
from harnessgrad.attribute.structural import StructuralAttributor
from harnessgrad.cluster import cluster_failures, observe_all
from harnessgrad.env.mock import MockEnvironment, default_harness, default_suite
from harnessgrad.predict.faultgen import TruncateDescription
from harnessgrad.report import (
    CampaignConfig,
    KeywordDiagnoser,
    M1Result,
    decisive_span,
    run_campaign,
)
from harnessgrad.types import Intervention


def test_the_campaign_actually_injected_faults(campaign: M1Result) -> None:
    assert campaign.faults_built >= 200
    assert campaign.faults_live >= 40
    assert len(campaign.components_damaged) >= 6
    assert campaign.clusters >= 50


def test_the_causal_arm_recovers_the_injected_component(campaign: M1Result) -> None:
    """Measured 100.0% over 65 clusters. The threshold is 95%.

    The gap to the structural baseline is the whole M1 claim, so it is asserted
    as a gap and not only as a level.
    """
    causal = campaign.metrics_for("causal")
    structural = campaign.metrics_for("structural")
    assert causal.component_accuracy >= 0.95
    assert causal.component_accuracy - structural.component_accuracy >= 0.90


def test_the_causal_arm_beats_the_diagnoser_it_is_sampling_from(campaign: M1Result) -> None:
    """Measured 100.0% against 27.9%. The probe is not just repeating the ranker."""
    causal = campaign.metrics_for("causal")
    reflective = campaign.metrics_for("reflective")
    assert causal.component_accuracy - reflective.component_accuracy >= 0.50


def test_the_structural_prior_is_not_merely_uninformative_here(campaign: M1Result) -> None:
    """Measured 0.0% top 1 and 0.0% top 3, with the truth at mean rank about 9.

    Worth stating plainly rather than hiding in a table: on this harness mass
    ranking is *anti* correlated with blame. The mutators shrink the component
    they damage, and mass ranks by size, so damaging a component pushes it down
    the list. Mass rules things out, it does not rule anything in.
    """
    structural = campaign.metrics_for("structural")
    assert structural.component_accuracy <= 0.05
    assert structural.mrr <= 0.20


def test_the_offline_diagnoser_lands_between_the_two(campaign: M1Result) -> None:
    """Measured 27.9% top 1 and 97.3% top 3.

    The band is wide on purpose. The stand-in is a stand-in and its exact level
    is not a finding; what matters is that it is a usable importance sampler
    (top 3 nearly always contains the truth) and a bad verdict on its own.
    """
    reflective = campaign.metrics_for("reflective")
    assert 0.15 <= reflective.component_accuracy <= 0.45
    assert reflective.top3_accuracy >= 0.90


def test_the_probe_never_cleared_the_component_it_was_looking_for(campaign: M1Result) -> None:
    """Measured 0 false exonerations out of 30 clearances.

    This is the number that would kill the design. An exoneration is labeled
    negative data, and a probe that clears the guilty component poisons every
    downstream calibration with it.
    """
    audit = campaign.exoneration
    assert audit is not None
    assert audit.cleared > 0
    assert audit.false_exonerations == 0


def test_step_level_collapses_onto_component_level_on_this_environment(
    campaign: M1Result,
) -> None:
    """Every arm localizes the span perfectly, so step accuracy equals component
    accuracy. That is a fact about the mock, not a result: its tasks are two or
    three steps long and the first unsatisfied span is always the decisive one.
    Who&When's step level gap needs long trajectories, which is what the tau2
    run is for.
    """
    for arm in ("structural", "reflective", "causal"):
        m = campaign.metrics_for(arm)
        assert m.span_accuracy == 1.0
        assert m.step_hits == m.component_hits


def test_the_probe_costs_what_it_claims_to_cost(campaign: M1Result) -> None:
    """Measured 8.5 rollout equivalents per cluster against 0 for the free arms."""
    causal = campaign.metrics_for("causal")
    assert campaign.metrics_for("structural").rollouts == 0.0
    assert campaign.metrics_for("reflective").rollouts == 0.0
    assert 1.0 <= causal.rollouts_per_cluster <= 40.0
    assert causal.llm_calls == causal.clusters


def test_the_campaign_is_deterministic() -> None:
    config = CampaignConfig(damage_seeds=(0, 1))
    first = asyncio.run(run_campaign(config))
    second = asyncio.run(run_campaign(config))
    assert first.model_dump(exclude={"seconds"}) == second.model_dump(exclude={"seconds"})


def test_a_diagnoser_that_answers_nothing_does_not_break_the_run() -> None:
    class Mute:
        async def complete(self, *, system: str, user: str) -> str:
            return '{"hypotheses": []}'

    result = asyncio.run(run_campaign(CampaignConfig(damage_seeds=(0,)), diagnoser=Mute()))
    assert result.metrics_for("reflective").component_accuracy == 0.0
    # Without a usable prior the probe is spending its budget on the structural
    # order, which on this harness puts the truth last. It still finds it because
    # top_k covers most of the candidate set, and that is a budget accident worth
    # knowing about rather than a property to rely on.
    assert result.metrics_for("causal").n_pairs > 0


@pytest.mark.parametrize(
    "component", ["tool_description:lookup_reservation", "skill:refund_policy"]
)
def test_one_named_fault_end_to_end(component: str) -> None:
    """The whole pipeline on a single fault, with nothing aggregated away."""
    harness = default_harness()
    suite = default_suite()
    env = MockEnvironment(suite)
    ref = harness.components()[component]
    mutation = TruncateDescription().mutate(ref, harness.read(component), seed=0)
    damaged = harness.with_intervention(
        Intervention(component_id=component, kind="substitute", payload=mutation.text)
    )

    episodes = []
    for task in suite.tasks:
        trace = asyncio.run(env.rollout(damaged, task, seed=0))
        verdict = asyncio.run(env.verify(task, trace))
        episodes.append((task, trace, verdict))
    failures = [(t, tr, v) for t, tr, v in episodes if not v.passed]
    assert failures, "the injected fault changed nothing, so there is nothing to attribute"

    clusters = cluster_failures(observe_all(failures))
    assert clusters
    cluster = clusters[0]
    traces = [tr for _, tr, _ in failures if tr.trace_id in cluster.trace_ids]
    verdicts = {tr.trace_id: v for _, tr, v in failures if tr.trace_id in cluster.trace_ids}

    engine = AttributionEngine(
        StructuralAttributor(),
        ranker=ReflectiveRanker(KeywordDiagnoser()),
        prober=CounterfactualProber(env, damaged, suite),
    )
    report = asyncio.run(
        engine.attribute(
            cluster,
            traces,
            verdicts=verdicts,
            universe={cid: r.kind for cid, r in damaged.components().items()},
        )
    )
    top = report.top
    assert top is not None
    assert top.component_id == component
    assert top.evidence.method == "causal"
    assert top.evidence.flip_rate == 1.0
    assert component not in report.exonerated


def test_decisive_span_names_the_first_step_the_damage_broke() -> None:
    harness = default_harness()
    suite = default_suite()
    env = MockEnvironment(suite)
    task = suite.get("airline-002")
    intact = asyncio.run(env.rollout(harness, task, seed=0))
    damaged = harness.with_intervention(
        Intervention(component_id="tool_description:change_flight", kind="ablate")
    )
    broken = asyncio.run(env.rollout(damaged, task, seed=0))
    # change_flight is step 2 of this task, so step 1 must be untouched.
    assert decisive_span(intact, broken) == "airline-002:s2:model"
