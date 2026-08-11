"""The decisive signal: change one component, run it again, count the flips."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.attribute.stats import StoppingRule, StopReason
from harnessgrad.types import (
    ComponentKind,
    Environment,
    Harness,
    Intervention,
    InterventionKind,
    ProbeBudget,
    ProbeResult,
    ReplayPlan,
    SpanInjection,
    Task,
    TaskSuite,
    Trace,
    Verdict,
)

__all__ = [
    "BaselineOutcome",
    "BaselineStore",
    "CounterfactualProber",
    "ProbeCampaign",
    "expected_replay_cost",
    "required_baseline_pass",
]

# Rough prior on how much of a rollout an intervention forces us to recompute.
# It is a prior and nothing more: the measured divergence point comes back on
# every ProbeResult, and M2 replaces this table with that distribution.
_KIND_COST: dict[ComponentKind, float] = {
    ComponentKind.TOOL_IMPL: 0.4,
    ComponentKind.MIDDLEWARE: 0.4,
    ComponentKind.MEMORY_POLICY: 0.5,
    ComponentKind.TOOL_SCHEMA: 0.6,
    ComponentKind.SUBAGENT: 0.7,
}


def required_baseline_pass(kind: InterventionKind) -> bool:
    """Which baseline outcome a probe of this kind can actually move.

    Ablating a component of a task that already fails measures nothing, and
    restoring one on a task that already passes measures nothing either. Probes
    are the expensive currency, so the ineligible pairs are never bought.
    """
    return kind in ("ablate", "substitute")


def expected_replay_cost(intervention: Intervention, kind: ComponentKind | None) -> float:
    """Fraction of a fresh rollout this probe is expected to cost.

    Injecting an observation at the failing span diverges last, so it is the
    cheapest probe available. Prose rendered into every prompt diverges at the
    first model call and buys nothing back.
    """
    if intervention.kind == "perturb":
        return 0.2
    return _KIND_COST.get(kind, 1.0) if kind is not None else 1.0


class BaselineOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace: Trace
    verdict: Verdict

    @property
    def passed(self) -> bool:
        return self.verdict.passed


class BaselineStore:
    """Baselines for (task, seed), computed once and reused by every probe.

    Priming it with the rollouts that produced the cluster is the difference
    between a probe costing one rollout and costing two.
    """

    def __init__(self, env: Environment, harness: Harness) -> None:
        self.env = env
        self.harness = harness
        self.rollouts_spent = 0.0
        self._cache: dict[tuple[str, int], BaselineOutcome] = {}

    def prime(self, trace: Trace, verdict: Verdict) -> None:
        self._cache[(trace.task_id, trace.seed)] = BaselineOutcome(trace=trace, verdict=verdict)

    async def get(self, task: Task, seed: int) -> BaselineOutcome:
        key = (task.id, seed)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        trace = await self.env.rollout(self.harness, task, seed=seed)
        verdict = await self.env.verify(task, trace)
        self.rollouts_spent += 1.0
        outcome = BaselineOutcome(trace=trace, verdict=verdict)
        self._cache[key] = outcome
        return outcome


class ProbeCampaign(BaseModel):
    """Every trial bought for one intervention, and what they add up to."""

    model_config = ConfigDict(extra="forbid")

    intervention: Intervention
    results: list[ProbeResult] = Field(default_factory=list)
    flip_rate: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 1.0
    decision: StopReason = StopReason.EXHAUSTED
    n_trials: int = 0
    n_seeds: int = 0
    cost_rollouts: float = 0.0
    replayed: bool = False
    flipped_task_ids: list[str] = Field(default_factory=list)
    skipped_ineligible: int = 0

    @property
    def significant(self) -> bool:
        return self.decision == StopReason.CAUSAL


class CounterfactualProber:
    """Runs interventions against the environment and reports flip rates with intervals.

    Seeds are only bought where seeds carry information. On an environment that
    declares itself deterministic, a second seed of the same task is the same
    measurement twice, and counting it as two trials would shrink the interval
    for free. So determinism collapses the seed dimension instead.
    """

    def __init__(
        self,
        env: Environment,
        harness: Harness,
        suite: TaskSuite,
        *,
        budget: ProbeBudget | None = None,
        rule: StoppingRule | None = None,
        baselines: BaselineStore | None = None,
        use_replay: bool = False,
        respect_determinism: bool = True,
    ) -> None:
        self.env = env
        self.harness = harness
        self.suite = suite
        self.budget = budget or ProbeBudget()
        self.baselines = baselines or BaselineStore(env, harness)
        self.rollouts_spent = 0.0
        self.skipped: list[Intervention] = []

        caps = env.capabilities()
        # Declared, then honoured. Asking for replay on an environment that cannot
        # replay must degrade to a full re-run and say so, not quietly pretend.
        self.replay_enabled = use_replay and caps.supports_replay
        self.replay_requested = use_replay
        self.supports_injection = caps.supports_span_injection

        deterministic = respect_determinism and caps.deterministic
        self.seeds: list[int] = (
            [0] if deterministic else list(range(self.budget.max_seeds_per_intervention))
        )
        self.min_rounds = 1 if deterministic else self.budget.min_seeds
        self.rule = rule or StoppingRule(
            alpha=self.budget.alpha, max_looks=max(1, len(self.seeds) - self.min_rounds + 1)
        )

    async def probe_many(
        self, interventions: Sequence[Intervention], task_ids: Sequence[str]
    ) -> list[ProbeCampaign]:
        """Cheapest divergence first, so a spent budget still bought several answers."""
        ordered = sorted(
            interventions,
            key=lambda i: (expected_replay_cost(i, self._kind_of(i.component_id)), i.key),
        )
        campaigns: list[ProbeCampaign] = []
        for intervention in ordered[: self.budget.max_probes]:
            estimate = (
                len(task_ids)
                * len(self.seeds)
                * expected_replay_cost(intervention, self._kind_of(intervention.component_id))
            )
            if self.rollouts_spent + estimate > self.budget.max_rollout_equivalents:
                self.skipped.append(intervention)
                continue
            campaigns.append(await self.probe(intervention, task_ids))
        self.skipped.extend(ordered[self.budget.max_probes :])
        return campaigns

    async def probe(self, intervention: Intervention, task_ids: Sequence[str]) -> ProbeCampaign:
        if intervention.kind == "perturb" and not self.supports_injection:
            raise ValueError(
                "environment does not support span injection, so perturb is not a probe"
            )
        wanted = required_baseline_pass(intervention.kind)
        results: list[ProbeResult] = []
        flipped_tasks: list[str] = []
        ineligible = 0
        successes = 0
        trials = 0
        decision = StopReason.EXHAUSTED
        rounds = 0
        cost = 0.0

        for seed in self.seeds:
            rounds += 1
            for task_id in task_ids:
                task = self.suite.get(task_id)
                baseline = await self.baselines.get(task, seed)
                if baseline.passed is not wanted:
                    ineligible += 1
                    continue
                result = await self._run_one(intervention, task, seed, baseline)
                results.append(result)
                cost += result.cost_rollouts
                trials += 1
                if result.flipped:
                    successes += 1
                    flipped_tasks.append(task.id)

            if rounds < self.min_rounds:
                continue
            decision = self.rule.decide(successes, trials, rounds - self.min_rounds + 1)
            if decision != StopReason.CONTINUE:
                break

        low, high = self.rule.interval(successes, trials)
        self.rollouts_spent += cost
        return ProbeCampaign(
            intervention=intervention,
            results=results,
            flip_rate=successes / trials if trials else 0.0,
            ci_low=low,
            ci_high=high,
            decision=decision,
            n_trials=trials,
            n_seeds=rounds,
            cost_rollouts=cost,
            replayed=self.replay_enabled,
            flipped_task_ids=sorted(set(flipped_tasks)),
            skipped_ineligible=ineligible,
        )

    # -- internals ---------------------------------------------------------

    async def _run_one(
        self, intervention: Intervention, task: Task, seed: int, baseline: BaselineOutcome
    ) -> ProbeResult:
        harness = self.harness.with_intervention(intervention)
        plan = self._replay_plan(intervention, baseline.trace)
        trace = await self.env.rollout(harness, task, seed=seed, replay=plan)
        verdict = await self.env.verify(task, trace)

        replayable = sum(1 for s in trace.spans if s.kind in ("model_call", "tool_call"))
        replayed = trace.metrics.get("replayed_spans", 0.0)
        fraction = replayed / replayable if replayable else 0.0
        divergence = trace.metrics.get("divergence_t", -1.0)

        return ProbeResult(
            intervention=intervention,
            task_id=task.id,
            seed=seed,
            baseline_passed=baseline.passed,
            probe_passed=verdict.passed,
            baseline_reward=baseline.verdict.reward,
            probe_reward=verdict.reward,
            baseline_trace_id=baseline.trace.trace_id,
            probe_trace_id=trace.trace_id,
            divergence_t=None if divergence < 0 else int(divergence),
            replayed_fraction=fraction,
            cost_rollouts=1.0 - fraction,
        )

    def _replay_plan(self, intervention: Intervention, baseline: Trace) -> ReplayPlan | None:
        """The M2 seam. It is wired end to end here and defaults to off.

        Reusing recorded responses is only sound while the rendered prefix is
        byte-identical, so the cache key is the prefix hash and the plan carries
        no divergence override.
        """
        injections: list[SpanInjection] = []
        if intervention.kind == "perturb" and intervention.at_span and intervention.payload:
            # In front of the blamed span, because an observation delivered after it
            # cannot change what that span already did.
            injections.append(
                SpanInjection(
                    at_span=intervention.at_span,
                    observation=intervention.payload,
                    position="before",
                )
            )
        if not self.replay_enabled:
            return (
                ReplayPlan(source_trace_id=baseline.trace_id, injections=injections)
                if injections
                else None
            )
        responses = {
            s.prefix_hash: s.response
            for s in baseline.spans
            if s.prefix_hash and s.response is not None
        }
        return ReplayPlan(
            source_trace_id=baseline.trace_id, responses=responses, injections=injections
        )

    def _kind_of(self, component_id: str) -> ComponentKind | None:
        ref = self.harness.components().get(component_id)
        return ref.kind if ref is not None else None
