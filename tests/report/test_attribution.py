"""The M1 claim, stated as assertions.

Two kinds of test live here and they are not interchangeable.

The structural ones assert things that must hold whatever the environment does:
coverage arithmetic, that ground truth is computed once and never handed to an
arm, that a rate is never reported without the count under it. Those are the
guards against the table drifting back into arithmetic.

The banded ones were read off a run and then written down. The measured value is
in the comment on each test so a change that moves a number shows up as a diff
rather than as a guess. The bands are wide because the attribution engine is
under active work and a number moving is not by itself a failure.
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
from harnessgrad.predict.faultgen import BUILTIN_MUTATORS, TruncateDescription
from harnessgrad.report import (
    INVERSE_PROBE,
    CampaignConfig,
    KeywordDiagnoser,
    M1Result,
    decisive_span,
    localize_span,
    run_campaign,
)
from harnessgrad.report import attribution as m1
from harnessgrad.types import Intervention

ARMS = ("structural", "reflective", "causal")


# --------------------------------------------------------------------------
# Coverage: what the campaign actually damaged
# --------------------------------------------------------------------------


def test_coverage_accounts_for_every_planned_fault(campaign: M1Result) -> None:
    """Measured 480 planned, 100 declined, 380 built, 175 inert, 205 live."""
    assert campaign.faults_planned == campaign.faults_built + campaign.faults_declined
    assert campaign.faults_built == campaign.faults_live + campaign.faults_inert
    assert campaign.faults_live > 0


def test_the_per_mutator_rows_add_up_to_the_totals(campaign: M1Result) -> None:
    rows = campaign.mutator_coverage
    assert sum(r.planned for r in rows) == campaign.faults_planned
    assert sum(r.declined for r in rows) == campaign.faults_declined
    assert sum(r.built for r in rows) == campaign.faults_built
    assert sum(r.live for r in rows) == campaign.faults_live
    assert sum(r.inert for r in rows) == campaign.faults_inert


def test_the_per_kind_rows_add_up_to_the_totals(campaign: M1Result) -> None:
    rows = campaign.kind_coverage
    assert sum(r.planned for r in rows) == campaign.faults_planned
    assert sum(r.built for r in rows) == campaign.faults_built
    assert sum(r.live for r in rows) == campaign.faults_live


def test_every_shipped_mutator_gets_a_row_even_if_it_never_fired(campaign: M1Result) -> None:
    """A mutator that applies to nothing must still be visible as an all-zero row."""
    labels = {row.label for row in campaign.mutator_coverage}
    assert labels == {m.name for m in BUILTIN_MUTATORS}
    assert campaign.mutators_total == len(BUILTIN_MUTATORS)


def test_declining_and_being_ignored_are_counted_apart(campaign: M1Result) -> None:
    """Measured remove_example_block 90 declined and 0 inert, misorder 0 and 75.

    They are different failures. A mutator that declines never touched the
    component; a mutator that went inert changed the text and the runtime did not
    care. Collapsing them into one number hides which of the two the campaign has.
    """
    by_label = {row.label: row for row in campaign.mutator_coverage}
    declines = [r for r in by_label.values() if r.declined and not r.inert]
    ignored = [r for r in by_label.values() if r.inert and not r.declined]
    assert declines, "no mutator declined, so the distinction is untested here"
    assert ignored, "no mutator went inert, so the distinction is untested here"


def test_the_campaign_reaches_most_of_the_harness(campaign: M1Result) -> None:
    """Measured 15 of 15 components and 10 of 10 kinds took a live fault."""
    assert len(campaign.components_damaged) >= campaign.components_total - 2
    assert campaign.kinds_live >= campaign.kinds_total - 1
    assert campaign.mutators_live >= campaign.mutators_total - 1
    assert campaign.clusters >= 100


# --------------------------------------------------------------------------
# How many decisions are behind the denominators
# --------------------------------------------------------------------------


def test_the_pair_denominator_is_mostly_the_same_decision_repeated(
    campaign: M1Result,
) -> None:
    """Measured 394 pairs over 241 clustered failures, 23 clusters and 24 situations.

    205 live faults do not buy 205 independent tests. Faults land on 15
    components and produce 23 distinct failure signatures between them, so the
    campaign asks 24 distinct (cluster, damaged component) questions and asks
    some of them dozens of times.
    """
    assert campaign.clusters_distinct < campaign.clusters
    assert campaign.situations >= campaign.clusters_distinct
    assert campaign.situations == len(
        {m1.situation_key(r) for r in campaign.results if r.arm == "causal"}
    )
    for arm in ARMS:
        m = campaign.metrics_for(arm)
        assert m.situations == campaign.situations
        assert m.situations < m.n_pairs


def test_a_situation_scores_once_however_many_faults_produced_it(
    campaign: M1Result,
) -> None:
    """Measured causal 16/24 situations against 333/394 pairs.

    The strict count is recomputed here from the raw rows rather than read off
    the metrics, because the whole point of the column is that it disagrees with
    the pair-weighted one and a column that just restated it would be free.
    """
    for arm in ARMS:
        m = campaign.metrics_for(arm)
        groups: dict[tuple[str, str], list[bool]] = {}
        for r in campaign.results:
            if r.arm == arm:
                groups.setdefault(m1.situation_key(r), []).append(r.component_hit)
        assert m.situations == len(groups)
        assert m.situation_hits == sum(1 for hits in groups.values() if all(hits))
        assert m.situation_mixed == sum(
            1 for hits in groups.values() if any(hits) and not all(hits)
        )
        assert m.situation_accuracy == m.situation_hits / m.situations


def test_the_causal_arm_looks_worse_once_the_repeats_are_collapsed(
    campaign: M1Result,
) -> None:
    """Measured causal 66.7% of 24 situations against 84.5% of 394 pairs.

    Which way the gap runs is not fixed: it depends on whether the mutators that
    fired most often happen to land on situations the arm gets right. On this run
    they do, so the pair number flatters, and both are printed with their
    denominators for exactly that reason.
    """
    causal = campaign.metrics_for("causal")
    assert causal.situation_accuracy < causal.component_accuracy
    assert causal.situation_hits < causal.situations


def test_a_situation_answered_both_ways_is_counted_and_not_averaged_away(
    campaign: M1Result,
) -> None:
    """Measured 0 mixed situations structural, 2 reflective, 0 causal.

    Mixed is what tells a reader whether the repeats carry information. Structural
    and causal answer every recurrence identically, so their extra pairs are
    copies. The reflective arm splits two situations, and those two count as
    misses rather than as a fraction, which is the strict reading.
    """
    counts = {arm: campaign.metrics_for(arm).situation_mixed for arm in ARMS}
    assert counts["causal"] == 0
    assert sum(counts.values()) < campaign.situations
    for arm in ARMS:
        m = campaign.metrics_for(arm)
        assert m.situation_hits + m.situation_mixed <= m.situations


def test_the_repeat_structure_is_a_caveat_and_not_a_footnote(campaign: M1Result) -> None:
    row = next(c for c in campaign.caveats if c.label == "pairs are not decisions")
    assert str(campaign.situations) in row.detail
    assert str(campaign.metrics_for("causal").n_pairs) in row.detail
    assert str(campaign.clusters_distinct) in row.detail


# --------------------------------------------------------------------------
# Localization is a prediction, not a restatement of the injection
# --------------------------------------------------------------------------


def test_ground_truth_is_computed_once_and_no_arm_can_reach_it(campaign: M1Result) -> None:
    """The guard against the step column becoming arithmetic again.

    `decisive_span` needs the intact run and the damaged run, so anything that
    calls it is reading the answer rather than predicting it. It must be called
    exactly once per failing episode, before any arm runs, and never after.
    """
    config = CampaignConfig(damage_seeds=(0, 1))
    calls: list[str] = []
    inside_arm = False
    real_truth = m1.decisive_span
    real_arm = m1._run_arm

    def truth_spy(intact, damaged):  # type: ignore[no-untyped-def]
        assert not inside_arm, "an arm reached the ground truth instead of predicting it"
        calls.append(damaged.task_id)
        return real_truth(intact, damaged)

    async def arm_spy(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal inside_arm
        inside_arm = True
        try:
            return await real_arm(*args, **kwargs)
        finally:
            inside_arm = False

    m1.decisive_span = truth_spy
    m1._run_arm = arm_spy
    try:
        result = asyncio.run(run_campaign(config))
    finally:
        m1.decisive_span = real_truth
        m1._run_arm = real_arm

    episodes = {(r.fault_id, task) for r in result.results for task in r.task_ids}
    assert len(calls) == len(episodes)


def test_the_localizer_is_not_wrong_here_and_the_report_says_so(campaign: M1Result) -> None:
    """Measured 354 of 354 labeled pairs, with 40 more pairs carrying no label at all.

    The honest reading is that this suite does not test localization. The
    heuristic can miss, and on the mock airline suite it never does, so the step
    column is the component column with 40 pairs dropped. Anything that reads the
    step number as a second, harder measurement is reading it wrong, and the
    caveat row says that in the output.
    """
    for arm in ARMS:
        m = campaign.metrics_for(arm)
        assert m.span_labeled > 0
        assert m.span_hits == m.span_labeled
    spans = {campaign.metrics_for(arm).span_labeled for arm in ARMS}
    assert len(spans) == 1
    caveat = next(c for c in campaign.caveats if c.label == "localization is shared")
    assert "carries nothing of its own" in caveat.detail


def test_pairs_with_no_decisive_span_are_held_out_rather_than_failed(
    campaign: M1Result,
) -> None:
    """Measured 40 of 394 pairs, all of them invert_config_bool on middleware:redact_pii.

    Disabling that middleware fails `pii_redacted`, which is a check on the whole
    episode and is tied to no span's outcome, so there is no span for a localizer
    to name. Scoring those as misses would have read as a 10% localization error
    rate that no localizer could ever fix.
    """
    for arm in ARMS:
        m = campaign.metrics_for(arm)
        assert m.span_unlabeled > 0
        assert m.span_labeled + m.span_unlabeled == m.n_pairs
    unlabeled = {(r.mutator, r.truth_component) for r in campaign.results if r.unlabeled_tasks}
    assert unlabeled == {("invert_config_bool", "middleware:redact_pii")}


def test_step_level_never_sits_above_component_level(campaign: M1Result) -> None:
    """Measured causal 84.5% component over 394 pairs and 82.8% step over 354."""
    for arm in ARMS:
        m = campaign.metrics_for(arm)
        assert m.step_hits <= m.component_hits
        assert m.step_hits == sum(
            1
            for r in campaign.results
            if r.arm == arm and r.component_hit
            for hit in r.span_hits.values()
            if hit
        )


def test_the_localizer_does_miss_when_the_baseline_is_not_perfect() -> None:
    """The span column is only worth printing if the thing under it can be wrong.

    It cannot be wrong on the campaign's own suite, because the baseline harness
    passes every task, so the first span the damage broke is also the first
    unsatisfied span. Against a baseline that already fails, which is what a
    training loop actually attributes on, the two come apart. Here memory is
    already ablated, the further damage first bites at step 3, and the localizer
    still names step 0.
    """
    suite = default_suite()
    env = MockEnvironment(suite)
    task = suite.get("airline-005")
    base = default_harness().with_intervention(
        Intervention(component_id="memory_policy:recent_first", kind="ablate")
    )
    worse = base.with_intervention(Intervention(component_id="skill:baggage_policy", kind="ablate"))
    before = asyncio.run(env.rollout(base, task, seed=0))
    after = asyncio.run(env.rollout(worse, task, seed=0))
    verdict = asyncio.run(env.verify(task, after))
    cluster = cluster_failures(observe_all([(task, after, verdict)]))[0]

    assert decisive_span(before, after) == "airline-005:s3:model"
    assert localize_span(after, cluster) == "airline-005:s0:model"


def test_localize_span_only_ever_sees_the_failing_run() -> None:
    """One fault, one trace: the localizer's answer does not depend on the intact run."""
    harness = default_harness()
    suite = default_suite()
    env = MockEnvironment(suite)
    damaged = harness.with_intervention(
        Intervention(component_id="tool_description:change_flight", kind="ablate")
    )
    task = suite.get("airline-002")
    trace = asyncio.run(env.rollout(damaged, task, seed=0))
    verdict = asyncio.run(env.verify(task, trace))
    cluster = cluster_failures(observe_all([(task, trace, verdict)]))[0]
    assert localize_span(trace, cluster).startswith("airline-002:")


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


# --------------------------------------------------------------------------
# The three arms
# --------------------------------------------------------------------------


def test_the_free_prior_is_informative_and_is_not_a_verdict(campaign: M1Result) -> None:
    """Measured 38.8% top 1, 41.4% top 3, MRR 0.46, for zero rollouts and zero calls.

    Its top 3 is barely above its top 1, which is the tell: when mass is wrong it
    is wrong by a lot, because the damaged component is often not the biggest one
    in the room.
    """
    structural = campaign.metrics_for("structural")
    assert 0.25 <= structural.component_accuracy <= 0.55
    assert structural.rollouts == 0.0
    assert structural.llm_calls == 0
    assert structural.top3_accuracy - structural.component_accuracy < 0.15


def test_the_offline_diagnoser_ranks_better_than_it_decides(campaign: M1Result) -> None:
    """Measured 47.5% top 1 and 78.9% top 3, at one call per cluster.

    The band is wide on purpose. The stand-in is a stand-in and its exact level is
    not a finding; what matters is that it is a usable importance sampler and a
    bad verdict on its own.
    """
    reflective = campaign.metrics_for("reflective")
    assert 0.30 <= reflective.component_accuracy <= 0.65
    assert reflective.top3_accuracy - reflective.component_accuracy >= 0.20
    assert reflective.llm_calls == reflective.clusters


def test_the_causal_arm_beats_both_free_signals_without_an_oracle(campaign: M1Result) -> None:
    """Measured 84.5% causal against 38.8% structural and 47.5% reflective.

    The M1 claim, asserted as a gap rather than a level, because the gap is what
    survives an environment getting easier or harder. The oracle check is part of
    the claim and not a separate concern: a probe that needs the component's
    original text to run would produce this gap by construction, and the number
    would not be publishable.
    """
    causal = campaign.metrics_for("causal")
    structural = campaign.metrics_for("structural")
    reflective = campaign.metrics_for("reflective")
    assert not campaign.oracle_probe
    assert causal.component_accuracy - structural.component_accuracy >= 0.25
    assert causal.component_accuracy - reflective.component_accuracy >= 0.20


def test_the_causal_arm_pays_rollouts_and_the_free_arms_do_not(campaign: M1Result) -> None:
    """Measured 9.2 rollout equivalents per cluster against 0 for the free arms."""
    causal = campaign.metrics_for("causal")
    assert campaign.metrics_for("structural").rollouts == 0.0
    assert campaign.metrics_for("reflective").rollouts == 0.0
    assert 1.0 <= causal.rollouts_per_cluster <= 40.0


def test_every_causal_attribution_carries_the_trials_behind_it(campaign: M1Result) -> None:
    """A blame with no trial count under it is a guess dressed as a measurement."""
    causal = [r for r in campaign.results if r.arm == "causal"]
    measured = [r for r in causal if r.blame_trials is not None]
    assert measured, "the causal arm bought no trials at all"
    for result in measured:
        assert result.blamed in result.probed
        assert result.blame_trials is not None and result.blame_trials > 0
    for result in causal:
        if result.blame_trials is None:
            assert result.blamed not in result.probed
    metrics = campaign.metrics_for("causal")
    assert metrics.blame_measured == len(measured)
    assert metrics.trials_per_blame > 0.0
    for free in ("structural", "reflective"):
        assert campaign.metrics_for(free).trials == 0


def test_the_causal_headline_says_how_much_of_it_the_probe_decided(campaign: M1Result) -> None:
    """Measured 205 of 241 causal blames separated by the probe, 34 by a tie-break, 2 by nothing.

    A blame the probe could not separate is a guess with a trial count attached.
    The split is printed either way, so a run where the probe stops separating
    cannot pass those off as measurements.
    """
    causal = campaign.metrics_for("causal")
    rows = campaign.basis_for("causal")
    assert sum(r.pairs for r in rows) == causal.n_pairs
    assert sum(r.hits for r in rows) == causal.component_hits
    assert sum(r.clusters for r in rows) == causal.clusters

    decided = campaign.decided_by_probe("causal")
    assert decided is not None
    assert decided.pairs < causal.n_pairs
    # The mixed number is dragged down by blames the probe did not decide, which
    # is the point of splitting it.
    assert decided.accuracy > causal.component_accuracy

    # Recounted from the raw rows rather than read off the row that claims it.
    groups: dict[tuple[str, str], list[bool]] = {}
    for r in campaign.results:
        if r.arm == "causal" and r.blame_basis == decided.basis:
            groups.setdefault((r.cluster_id, r.truth_component), []).append(r.component_hit)
    assert decided.situations == len(groups)
    assert decided.situation_hits == sum(1 for hits in groups.values() if all(hits))
    # The strict unit is the lower one here, which is the reason it is printed.
    assert decided.situation_accuracy < decided.accuracy


def test_the_bases_partition_the_arms_situations_as_well_as_its_pairs(
    campaign: M1Result,
) -> None:
    """Every situation is settled exactly one way, so the rows add up in both units.

    Worth pinning because the situation counts are computed in a second pass over
    the results and nothing in the type system says that pass covered each row
    once.
    """
    for arm in ("structural", "reflective", "causal"):
        rows = campaign.basis_for(arm)
        metrics = campaign.metrics_for(arm)
        assert sum(r.situations for r in rows) == metrics.situations
        assert sum(r.situation_hits for r in rows) == metrics.situation_hits

        seen: set[tuple[str, str]] = set()
        for row in rows:
            keys = {
                (r.cluster_id, r.truth_component)
                for r in campaign.results
                if r.arm == arm and r.blame_basis == row.basis
            }
            assert not (keys & seen), f"{arm}/{row.basis} shares a situation with another basis"
            seen |= keys
        assert len(seen) == metrics.situations

    for free in ("structural", "reflective"):
        assert campaign.decided_by_probe(free) is None
        bases = campaign.basis_for(free)
        assert [r.basis for r in bases] == ["unmeasured"]
        assert bases[0].pairs == campaign.metrics_for(free).n_pairs


def test_a_tie_among_equal_flippers_is_never_counted_as_causal(campaign: M1Result) -> None:
    """The 34 clusters where two ablations both reproduced the failure at rate 1.0.

    The prior chose between them and it was wrong every time, which is a fact
    about this harness: the damaged component has lost bytes, so a byte-mass
    prior lands on its intact sibling.
    """
    ties = [r for r in campaign.results if r.blame_basis == "tie_break"]
    assert ties
    assert all(r.arm == "causal" for r in ties)
    assert all(r.blame_trials for r in ties)
    row = next(r for r in campaign.basis_for("causal") if r.basis == "tie_break")
    assert row.clusters == len(ties)
    assert row.hits == sum(len(r.task_ids) for r in ties if r.component_hit)

    # One pair of components, both directions, and the prior lands on the wrong
    # one every time: the damaged component is the one that lost bytes.
    assert {(r.truth_component, r.blamed) for r in ties} == {
        ("skill:refund_policy", "subagent:refund_desk"),
        ("subagent:refund_desk", "skill:refund_policy"),
    }
    assert not any(r.component_hit for r in ties)
    assert all(r.blamed_bytes > r.truth_bytes for r in ties)


def test_gated_and_ungated_accuracy_are_reported_apart(campaign: M1Result) -> None:
    """Measured 241 clusters scored, 37 through the gate, 148 of 394 pairs."""
    assert 0 < campaign.clusters_gated < campaign.clusters
    for arm in ARMS:
        m = campaign.metrics_for(arm)
        assert 0 < m.gated_clusters < m.clusters
        assert 0 < m.gated_pairs < m.n_pairs
        assert m.gated_component_hits <= m.gated_pairs
        assert m.gated_component_hits <= m.component_hits


# --------------------------------------------------------------------------
# The properties the spec claims, scored on their own terms
# --------------------------------------------------------------------------


def test_the_rule_out_is_scored_and_it_is_not_exact_here(campaign: M1Result) -> None:
    """Measured 10 of 241 clusters where the mask excluded the component we damaged.

    SPEC section 5 calls the zero-bytes direction exact. On this environment it is
    not, and the reason is legible: a tool implementation contributes no bytes to
    any model prompt, so a truncated tool result fails a model_call span that the
    true culprit provably was not in. Publishing the violation rate is the point
    of the row.
    """
    audit = campaign.rule_out
    assert audit is not None
    assert audit.clusters == campaign.metrics_for("structural").clusters
    assert audit.claims > 0
    assert audit.false_claims > 0
    assert 0.0 < audit.violation_rate < 0.25
    assert audit.precision == (audit.claims - audit.false_claims) / audit.claims


def test_the_rule_out_still_buys_a_smaller_working_set(campaign: M1Result) -> None:
    """Measured 12.1 candidates out of 15, a 19.5% cut. Well short of the 3-10 claim."""
    audit = campaign.rule_out
    assert audit is not None
    assert 0.0 < audit.mean_working_set < audit.mean_universe
    assert audit.reduction > 0.0


def test_the_accuracy_ceiling_is_reported(campaign: M1Result) -> None:
    """Measured 97.5% reachable: 10 clusters where the culprit never became a candidate."""
    for arm in ARMS:
        m = campaign.metrics_for(arm)
        assert m.truth_unranked > 0
        assert m.component_accuracy <= m.reachable < 1.0


def test_exoneration_precision_rests_on_a_stated_number_of_clusters(campaign: M1Result) -> None:
    """Measured 27 of 241 clusters cleared anything, 81 clearances, 214 clusters probed the culprit.

    Precision over every clearance flatters, because most clearances name a
    component that was never a suspect. The rate that can be wrong is the one
    restricted to clusters where the probe actually bought trials on the culprit,
    and both are reported with their denominators.
    """
    audit = campaign.exoneration
    assert audit is not None
    assert audit.clusters == campaign.metrics_for("causal").clusters
    assert 0 < audit.clusters_clearing < audit.clusters
    assert audit.cleared > 0
    assert audit.clusters_probing_truth > 0
    assert audit.false_exonerations <= audit.clusters_probing_truth
    assert audit.correctly_cleared + audit.false_exonerations == audit.cleared


def test_the_false_exoneration_rate_has_a_denominator_worth_dividing_by(
    campaign: M1Result,
) -> None:
    """Measured 0 false clearances over the 214 clusters that probed the culprit.

    An exoneration is labeled negative data, so a probe that clears the guilty
    component poisons every downstream calibration with it. Zero is only worth
    printing if the probe had chances to get it wrong, which is what the
    denominator here is for: this asserts the chances, not the outcome.
    """
    audit = campaign.exoneration
    assert audit is not None
    assert audit.false_exonerations == campaign.metrics_for("causal").false_exonerations
    assert audit.clusters_probing_truth >= audit.clusters // 2
    assert audit.truth_clearance_rate < 0.25
    # Precision over every clearance counts innocents nobody suspected, so it
    # cannot be lower than the rate restricted to clusters that probed the culprit.
    assert 1.0 - audit.precision <= audit.truth_clearance_rate


# --------------------------------------------------------------------------
# Caveats
# --------------------------------------------------------------------------


def test_the_probe_strategy_caveat_tracks_what_the_prober_actually_bought(
    campaign: M1Result,
) -> None:
    """Measured the damage strategy, not an oracle, so the row is a plain disclosure.

    The row is a live read of the engine's own strategy flag. If the prober went
    back to restoring components, restoring the damaged one rebuilds the intact
    harness and the arm holds an advantage it did not earn, and the row would say
    so and change its label. Nothing about that is written into a caption.
    """
    rows = [c for c in campaign.caveats if c.label in ("probe strategy", "probe is an oracle")]
    probed = [r for r in campaign.results if r.probe_strategy]
    assert bool(rows) == bool(probed)
    assert campaign.probe_strategy == probed[0].probe_strategy
    oracle = any(c.label == "probe is an oracle" for c in campaign.caveats)
    assert oracle == campaign.oracle_probe
    if any(INVERSE_PROBE in r.probe_kinds for r in probed):
        assert INVERSE_PROBE in rows[0].detail
        assert campaign.oracle_probe, "an inverse-of-injection probe is an oracle"


def test_the_stand_in_diagnoser_is_declared(campaign: M1Result) -> None:
    assert any(c.label == "diagnoser is a stand-in" for c in campaign.caveats)


def test_a_rule_out_violation_puts_itself_in_the_caveats(campaign: M1Result) -> None:
    audit = campaign.rule_out
    assert audit is not None
    stated = [c for c in campaign.caveats if c.label == "rule-out is not exact here"]
    assert bool(stated) == bool(audit.false_claims)
    assert str(audit.false_claims) in stated[0].detail


# --------------------------------------------------------------------------
# Whole-run behaviour
# --------------------------------------------------------------------------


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
    # An empty hypothesis list is not an empty ranking: the reflective arm falls
    # back to the structural order, so what this measures is the fallback, not
    # the diagnoser.
    muted = result.metrics_for("reflective")
    assert muted.component_accuracy == pytest.approx(
        result.metrics_for("structural").component_accuracy
    )
    assert result.metrics_for("causal").n_pairs > 0
    assert not any(c.label == "diagnoser is a stand-in" for c in result.caveats)


def test_capping_the_fault_count_caps_the_plan_too() -> None:
    """Coverage denominators follow the faults the run attempted, not the ones it skipped."""
    result = asyncio.run(run_campaign(CampaignConfig(damage_seeds=(0,), max_faults=12)))
    assert result.faults_planned == 12
    assert result.faults_built + result.faults_declined == 12


def test_no_arm_is_always_right(campaign: M1Result) -> None:
    """The blunt anti-tautology check, at the level a reader cares about.

    Every arm must have off-diagonal mass in its confusion matrix. An arm that
    scores 100% here is either measuring nothing or inverting the injection, and
    both have happened to this report before.
    """
    for arm in ARMS:
        rows = campaign.confusion_for(arm)
        wrong = sum(row.count for row in rows if row.truth != row.blamed)
        assert wrong > 0
        assert campaign.metrics_for(arm).component_accuracy < 1.0


@pytest.mark.parametrize("component", ["tool_description:lookup_reservation"])
def test_one_named_fault_end_to_end(component: str) -> None:
    """The whole pipeline on a single fault, with nothing aggregated away.

    One component, not a sweep of them, because the engine does not recover every
    fault and a parametrized list of ones it happens to recover today is a list
    that rots. The rate over all of them is the campaign's job.
    """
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
    assert component not in report.exonerated
