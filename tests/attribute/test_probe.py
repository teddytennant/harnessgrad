"""Counterfactuals against the mock, where the right answer is known in advance."""

from __future__ import annotations

import pytest

from harnessgrad.attribute.probe import (
    BaselineStore,
    CheckOutcome,
    CounterfactualProber,
    SpanOutcome,
    TaskOutcome,
    expected_replay_cost,
    reference_harness,
    required_baseline_pass,
)
from harnessgrad.attribute.stats import StopReason
from harnessgrad.attribute.structural import SATISFIED_METRIC
from harnessgrad.env.mock import (
    MockEnvironment,
    MockHarness,
    ground_truth_flips,
)
from harnessgrad.types import (
    ComponentKind,
    EnvCapabilities,
    Harness,
    Intervention,
    ProbeBudget,
    ReplayPlan,
    Task,
    TaskSuite,
    Trace,
    Verdict,
)
from tests.attribute.conftest import FAULT, FAULT_TASKS, Scenario


class NoReplayEnv:
    """Same rollouts, but it does not claim replay. Wraps rather than reimplements."""

    def __init__(self, inner: MockEnvironment) -> None:
        self.inner = inner

    def capabilities(self) -> EnvCapabilities:
        caps = self.inner.capabilities()
        return EnvCapabilities(
            name=caps.name,
            supports_replay=False,
            supports_span_injection=False,
            deterministic=caps.deterministic,
            emits_provenance=caps.emits_provenance,
        )

    async def rollout(
        self, harness: Harness, task: Task, *, seed: int = 0, replay: ReplayPlan | None = None
    ) -> Trace:
        return await self.inner.rollout(harness, task, seed=seed)

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


def test_polarity_follows_the_intervention_kind() -> None:
    assert required_baseline_pass("ablate") is True
    assert required_baseline_pass("substitute") is True
    assert required_baseline_pass("restore") is False
    assert required_baseline_pass("perturb") is False


def test_perturb_is_the_cheapest_probe_and_prose_is_the_dearest() -> None:
    perturb = Intervention(
        component_id="system_rules:core", kind="perturb", payload="x", at_span="s"
    )
    assert expected_replay_cost(perturb, ComponentKind.SYSTEM_RULES) == 0.2
    ablate = Intervention(component_id="system_rules:core", kind="ablate")
    assert expected_replay_cost(ablate, ComponentKind.SYSTEM_RULES) == 1.0
    tool = Intervention(component_id="tool_impl:lookup_reservation", kind="ablate")
    assert expected_replay_cost(tool, ComponentKind.TOOL_IMPL) < 1.0
    assert expected_replay_cost(tool, None) == 1.0


def test_a_deterministic_environment_collapses_the_seed_dimension(
    env: MockEnvironment, faulted: MockHarness, suite: TaskSuite
) -> None:
    budget = ProbeBudget(min_seeds=3, max_seeds_per_intervention=5)
    prober = CounterfactualProber(env, faulted, suite, budget=budget)
    assert prober.seeds == [0]
    assert prober.rule.max_looks == 1

    honest = CounterfactualProber(env, faulted, suite, budget=budget, respect_determinism=False)
    assert honest.seeds == [0, 1, 2, 3, 4]
    assert honest.rule.max_looks == 3


async def test_restoring_the_injected_fault_flips_every_task(scenario: Scenario) -> None:
    prober = CounterfactualProber(scenario.env, scenario.harness, scenario.suite)
    campaign = await prober.probe(Intervention(component_id=FAULT, kind="restore"), FAULT_TASKS)

    assert campaign.n_trials == 4
    assert campaign.flip_rate == 1.0
    assert campaign.decision is StopReason.CAUSAL
    assert campaign.significant
    assert campaign.ci_low == pytest.approx(0.510109, abs=1e-6)
    assert campaign.flipped_task_ids == sorted(FAULT_TASKS)
    assert campaign.skipped_ineligible == 0


async def test_restoring_an_undamaged_component_is_cleared(scenario: Scenario) -> None:
    prober = CounterfactualProber(scenario.env, scenario.harness, scenario.suite)
    campaign = await prober.probe(
        Intervention(component_id="system_rules:core", kind="restore"), FAULT_TASKS
    )

    assert campaign.flip_rate == 0.0
    assert campaign.decision is StopReason.CLEARED
    assert campaign.ci_high == pytest.approx(0.489891, abs=1e-6)


async def test_a_task_that_already_fails_is_never_bought_for_an_ablation(
    scenario: Scenario,
) -> None:
    prober = CounterfactualProber(scenario.env, scenario.harness, scenario.suite)
    for trace in scenario.traces:
        prober.baselines.prime(trace, scenario.verdicts[trace.trace_id])
    before = scenario.env.rollouts

    campaign = await prober.probe(
        Intervention(component_id="system_rules:core", kind="ablate"), FAULT_TASKS
    )

    assert campaign.n_trials == 0
    assert campaign.skipped_ineligible == 4
    assert scenario.env.rollouts == before


async def test_the_dual_provider_component_flips_nothing_but_two_tasks_cannot_clear_it(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    """Both system_rules:core and skill:refund_policy provide cite_policy, so
    neither one alone is to blame. Two tasks is not enough evidence to say so."""
    tasks = ["airline-003", "airline-007"]
    assert ground_truth_flips(clean, suite, "system_rules:core").isdisjoint(tasks)

    prober = CounterfactualProber(env, clean, suite)
    campaign = await prober.probe(
        Intervention(component_id="system_rules:core", kind="ablate"), tasks
    )

    assert campaign.n_trials == 2
    assert campaign.flip_rate == 0.0
    assert campaign.decision is StopReason.EXHAUSTED
    assert campaign.ci_high > 0.5


async def test_four_clean_tasks_are_enough_to_exonerate(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    tasks = ["airline-003", "airline-005", "airline-007", "airline-008"]
    prober = CounterfactualProber(env, clean, suite)
    campaign = await prober.probe(
        Intervention(component_id="system_rules:core", kind="ablate"), tasks
    )

    assert campaign.n_trials == 4
    assert campaign.decision is StopReason.CLEARED


async def test_ablation_agrees_with_the_analytic_oracle(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    component = "tool_impl:lookup_reservation"
    expected = ground_truth_flips(clean, suite, component)
    prober = CounterfactualProber(env, clean, suite)

    campaign = await prober.probe(
        Intervention(component_id=component, kind="ablate"), [t.id for t in suite.tasks]
    )

    assert set(campaign.flipped_task_ids) == expected
    assert campaign.decision is StopReason.CAUSAL


async def test_replay_reuses_the_spans_before_the_divergence(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    """A tool implementation does not touch the prompt, so both model calls
    replay and only the tool call is recomputed."""
    prober = CounterfactualProber(env, clean, suite, use_replay=True)
    campaign = await prober.probe(
        Intervention(component_id="tool_impl:lookup_reservation", kind="ablate"), ["airline-001"]
    )

    assert campaign.replayed
    result = campaign.results[0]
    assert result.replayed_fraction == pytest.approx(2 / 3)
    assert result.cost_rollouts == pytest.approx(1 / 3)
    assert result.divergence_t == 3
    assert campaign.flip_rate == 1.0


async def test_replay_on_an_environment_that_cannot_replay_is_reported_not_assumed(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    prober = CounterfactualProber(NoReplayEnv(env), clean, suite, use_replay=True)
    campaign = await prober.probe(
        Intervention(component_id="tool_impl:lookup_reservation", kind="ablate"), ["airline-001"]
    )

    assert prober.replay_requested is True
    assert prober.replay_enabled is False
    assert campaign.replayed is False
    assert campaign.results[0].cost_rollouts == 1.0


async def test_perturb_repairs_the_failing_span(scenario: Scenario) -> None:
    """The corrective observation goes in front of the span being blamed, which
    is Who&When's decisive error computed instead of judged."""
    prober = CounterfactualProber(scenario.env, scenario.harness, scenario.suite)
    intervention = Intervention(
        component_id=FAULT,
        kind="perturb",
        payload="provides: select:lookup_reservation",
        at_span="airline-001:s1:model",
    )
    campaign = await prober.probe(intervention, ["airline-001"])

    assert campaign.n_trials == 1
    assert campaign.flip_rate == 1.0
    assert campaign.results[0].baseline_passed is False
    assert campaign.results[0].probe_passed is True


async def test_perturb_needs_an_environment_that_can_inject(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    prober = CounterfactualProber(NoReplayEnv(env), clean, suite)
    intervention = Intervention(
        component_id=FAULT, kind="perturb", payload="x", at_span="airline-001:s1:model"
    )
    with pytest.raises(ValueError, match="span injection"):
        await prober.probe(intervention, ["airline-001"])


async def test_probe_many_runs_cheapest_divergence_first(scenario: Scenario) -> None:
    prober = CounterfactualProber(scenario.env, scenario.harness, scenario.suite)
    interventions = [
        Intervention(component_id="system_rules:core", kind="restore"),
        Intervention(component_id="tool_impl:lookup_reservation", kind="restore"),
        Intervention(component_id="tool_schema:lookup_reservation", kind="restore"),
    ]
    campaigns = await prober.probe_many(interventions, FAULT_TASKS)

    assert [c.intervention.component_id for c in campaigns] == [
        "tool_impl:lookup_reservation",
        "tool_schema:lookup_reservation",
        "system_rules:core",
    ]


async def test_the_budget_stops_buying_probes(scenario: Scenario) -> None:
    budget = ProbeBudget(max_probes=2, max_rollout_equivalents=8.0)
    prober = CounterfactualProber(scenario.env, scenario.harness, scenario.suite, budget=budget)
    interventions = [
        Intervention(component_id=cid, kind="restore")
        for cid in ("system_rules:core", "skill:refund_policy", "router:intent")
    ]
    campaigns = await prober.probe_many(interventions, FAULT_TASKS)

    assert len(campaigns) == 2
    assert len(prober.skipped) == 1


async def test_baselines_are_computed_once_and_primed_for_free(
    env: MockEnvironment, faulted: MockHarness, suite: TaskSuite
) -> None:
    store = BaselineStore(env, faulted)
    task = suite.get("airline-001")

    first = await store.get(task, 0)
    again = await store.get(task, 0)

    assert first is again
    assert store.rollouts_spent == 1.0

    store.prime(first.trace, first.verdict)
    assert store.rollouts_spent == 1.0


# --------------------------------------------------------------------------
# Objectives: what a flip is allowed to mean
# --------------------------------------------------------------------------


async def test_the_reference_harness_puts_every_component_back(
    clean: MockHarness, faulted: MockHarness
) -> None:
    """It is the previous version of the harness, not a hint about the damage:
    restoring an untouched component changes nothing."""
    reference = reference_harness(faulted)
    already_clean = reference_harness(clean)
    assert isinstance(reference, MockHarness)
    assert isinstance(already_clean, MockHarness)
    assert reference.texts == clean.texts
    assert already_clean.texts == clean.texts


async def test_ablating_on_the_reference_is_eligible_where_repairing_is_not(
    scenario: Scenario, clean: MockHarness
) -> None:
    """The objection restore was defended with, answered. Ablation cannot flip a
    task that already fails, so the baseline has to be the harness where it passes."""
    on_damaged = CounterfactualProber(scenario.env, scenario.harness, scenario.suite)
    stuck = await on_damaged.probe(Intervention(component_id=FAULT, kind="ablate"), FAULT_TASKS)
    assert stuck.n_trials == 0
    assert stuck.skipped_ineligible == len(FAULT_TASKS)

    on_reference = CounterfactualProber(scenario.env, clean, scenario.suite)
    live = await on_reference.probe(Intervention(component_id=FAULT, kind="ablate"), FAULT_TASKS)
    assert live.n_trials == len(FAULT_TASKS)
    assert live.flip_rate == 1.0


async def test_a_check_objective_scores_one_named_check_not_the_task(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    """Ablating the escalation rules fails airline-007 outright, but it does not
    touch the check airline-007 was clustered on, so the task objective calls it
    a flip and the check objective does not."""
    prober = CounterfactualProber(env, clean, suite)
    intervention = Intervention(component_id="system_rules:escalation", kind="ablate")

    task_level = await prober.probe(intervention, ["airline-007"], objective=TaskOutcome())
    check_level = await prober.probe(
        intervention, ["airline-007"], objective=CheckOutcome("step1:cite_policy")
    )

    assert task_level.objective == "task_outcome"
    assert task_level.flip_rate == 1.0
    assert check_level.objective == "check:step1:cite_policy"
    assert check_level.flip_rate == 0.0


async def test_a_span_objective_scores_the_span_the_failure_was_localized_to(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    prober = CounterfactualProber(env, clean, suite)
    campaign = await prober.probe(
        Intervention(component_id="tool_description:lookup_reservation", kind="ablate"),
        ["airline-001"],
        objective=SpanOutcome({"airline-001": "airline-001:s1:model"}),
    )

    assert campaign.objective == "span_outcome"
    assert campaign.flip_rate == 1.0
    assert campaign.results[0].baseline_passed is True
    assert campaign.results[0].probe_passed is False


async def test_a_span_the_run_never_reached_counts_as_unsatisfied(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    """The step did not run, so it did not succeed. Treating a missing span as
    satisfied would let an intervention that truncates the whole trajectory read
    as harmless."""
    task = suite.get("airline-001")
    trace = await env.rollout(clean, task, seed=0)
    verdict = await env.verify(task, trace)

    assert SpanOutcome({"airline-001": "airline-001:s1:model"}).satisfied(trace, verdict) is True
    assert SpanOutcome({"airline-001": "airline-001:s9:model"}).satisfied(trace, verdict) is False


async def test_a_span_objective_ignores_damage_that_lands_on_another_span(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    goal = SpanOutcome({"airline-002": "airline-002:s2:tool"})
    prober = CounterfactualProber(env, clean, suite)

    elsewhere = await prober.probe(
        Intervention(component_id="system_rules:core", kind="ablate"),
        ["airline-002"],
        objective=goal,
    )
    here = await prober.probe(
        Intervention(component_id="tool_schema:change_flight", kind="ablate"),
        ["airline-002"],
        objective=goal,
    )

    assert elsewhere.flip_rate == 0.0
    assert here.flip_rate == 1.0


async def test_a_task_with_no_span_in_the_map_falls_back_to_the_verdict(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    prober = CounterfactualProber(env, clean, suite)
    campaign = await prober.probe(
        Intervention(component_id="system_rules:escalation", kind="ablate"),
        ["airline-007"],
        objective=SpanOutcome({"airline-004": "airline-004:s0:model"}),
    )

    assert campaign.flip_rate == 1.0


async def test_against_repoints_the_budget_and_drops_the_baselines(
    scenario: Scenario, clean: MockHarness
) -> None:
    budget = ProbeBudget(max_probes=2, max_rollout_equivalents=8.0)
    original = CounterfactualProber(
        scenario.env, scenario.harness, scenario.suite, budget=budget, objective=TaskOutcome()
    )
    for trace in scenario.traces:
        original.baselines.prime(trace, scenario.verdicts[trace.trace_id])

    moved = original.against(clean, objective=CheckOutcome("step1:select:lookup_reservation"))

    assert moved.harness is clean
    assert moved.budget is budget
    assert moved.baselines is not original.baselines
    assert moved.baselines._cache == {}
    assert moved.objective.name == "check:step1:select:lookup_reservation"
    assert original.objective.name == "task_outcome"


async def test_a_campaign_records_which_objective_scored_it(scenario: Scenario) -> None:
    prober = CounterfactualProber(scenario.env, scenario.harness, scenario.suite)
    campaign = await prober.probe(Intervention(component_id=FAULT, kind="restore"), FAULT_TASKS)
    assert campaign.objective == "task_outcome"


async def test_a_single_flip_is_measured_but_not_called_causal(scenario: Scenario) -> None:
    """The trial floor, seen through the prober. One task in scope is one trial."""
    prober = CounterfactualProber(scenario.env, scenario.harness, scenario.suite)
    campaign = await prober.probe(
        Intervention(component_id=FAULT, kind="restore"), [FAULT_TASKS[0]]
    )

    assert campaign.n_trials == 1
    assert campaign.flip_rate == 1.0
    assert campaign.ci_low > 0.0
    assert campaign.decision is StopReason.EXHAUSTED
    assert not campaign.significant


async def test_a_span_with_no_opinion_about_itself_falls_back_to_the_verdict(
    env: MockEnvironment, clean: MockHarness, suite: TaskSuite
) -> None:
    """The mock's middleware span reports whether it redacted, not whether it was
    satisfied. Reading a missing metric as satisfied clears every candidate on
    that span at once, which is a false exoneration of whoever really broke it."""
    task = suite.get("airline-001")
    trace = await env.rollout(clean, task, seed=0)
    verdict = await env.verify(task, trace)
    goal = SpanOutcome({"airline-001": "airline-001:middleware"})

    assert SATISFIED_METRIC not in trace.span("airline-001:middleware").metrics
    assert goal.satisfied(trace, verdict) is True

    prober = CounterfactualProber(env, clean, suite)
    campaign = await prober.probe(
        Intervention(component_id="middleware:redact_pii", kind="ablate"),
        ["airline-001"],
        objective=goal,
    )
    assert campaign.flip_rate == 1.0
    assert campaign.decision is not StopReason.CLEARED


async def test_an_exhaustive_campaign_buys_the_seeds_the_early_stop_skipped(
    scenario: Scenario,
) -> None:
    """Same flip rate, more trials behind it, so the interval separates further.

    This is what a tie among equal flippers is allowed to spend. Two campaigns
    that both stopped at the first look on the same rate have not been shown to
    be the same size, only to have stopped at the same place.
    """
    prober = CounterfactualProber(
        scenario.env, scenario.harness, scenario.suite, respect_determinism=False
    )
    intervention = Intervention(component_id=FAULT, kind="restore")

    quick = await prober.probe(intervention, FAULT_TASKS)
    full = await prober.probe(intervention, FAULT_TASKS, exhaustive=True)

    assert quick.n_seeds == 3
    assert full.n_seeds == len(prober.seeds) == 5
    assert full.n_trials > quick.n_trials
    assert full.flip_rate == quick.flip_rate == 1.0
    assert full.ci_low > quick.ci_low
    assert full.decision is StopReason.CAUSAL
