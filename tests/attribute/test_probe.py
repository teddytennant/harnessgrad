"""Counterfactuals against the mock, where the right answer is known in advance."""

from __future__ import annotations

import pytest

from harnessgrad.attribute.probe import (
    BaselineStore,
    CounterfactualProber,
    expected_replay_cost,
    required_baseline_pass,
)
from harnessgrad.attribute.stats import StopReason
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
