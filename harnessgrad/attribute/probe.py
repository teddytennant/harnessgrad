"""The decisive signal: change one component, run it again, count the flips.

Three things are separable here and keeping them apart is what stops a probe
being the inverse of whatever put the fault in. Which harness the intervention is
applied to, what the intervention does, and what counts as a flip. Damaging a
candidate on a reference harness and scoring the span the cluster failed at is a
different measurement from repairing a candidate in place and scoring pass/fail,
and only the first can come out wrong.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.attribute.stats import StoppingRule, StopReason
from harnessgrad.attribute.structural import SATISFIED_METRIC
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
    "CheckOutcome",
    "CounterfactualProber",
    "ProbeCampaign",
    "ProbeObjective",
    "SpanOutcome",
    "TaskOutcome",
    "expected_replay_cost",
    "reference_harness",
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
    """Which baseline state a probe of this kind can actually move.

    Damage can only take a satisfied outcome away and repair can only give an
    unsatisfied one back, so half the (kind, baseline) pairs carry no
    information. Probes are the expensive currency, so those pairs are never
    bought. What counts as satisfied is the objective's business, not this
    function's: against `CheckOutcome` the eligible baseline is a task where that
    one check currently passes, not a task that passes outright.
    """
    return kind in ("ablate", "substitute")


def reference_harness(harness: Harness) -> Harness:
    """The harness with every component back at whatever `restore` returns it to.

    On a git tree that is the base ref, which is the previous accepted candidate
    and a thing a training loop always has. It is not the answer to "which
    component is damaged": restoring a component nobody touched is a no-op, so
    applying it everywhere needs no knowledge of where the damage is.

    Component by component, because `restore` is the only reset the Harness
    protocol has. On a git-backed tree that is one commit per component, so this
    is worth hoisting out of a loop over clusters.
    """
    out = harness
    for cid in sorted(harness.components()):
        out = out.with_intervention(Intervention(component_id=cid, kind="restore"))
    return out


@runtime_checkable
class ProbeObjective(Protocol):
    """What a probe is measuring. A flip is a change in `satisfied`."""

    @property
    def name(self) -> str: ...

    def satisfied(self, trace: Trace, verdict: Verdict) -> bool: ...


@dataclass(frozen=True)
class TaskOutcome:
    """The whole task passed, or it did not."""

    @property
    def name(self) -> str:
        return "task_outcome"

    def satisfied(self, trace: Trace, verdict: Verdict) -> bool:
        return verdict.passed


@dataclass(frozen=True)
class CheckOutcome:
    """One named check.

    Pass/fail is too coarse to probe a cluster with: on a suite where most
    components are load-bearing somewhere, damaging almost anything fails almost
    any task, so the answer degenerates to "the biggest component". A check the
    task never emits counts as satisfied, because there is nothing there to fail.

    Use this where the verifier reports every check independently. Where it
    suppresses a check once an upstream one failed, prefer `SpanOutcome`: a
    suppressed check reads as passing under an intervention that in fact
    destroyed the whole step.
    """

    check: str

    @property
    def name(self) -> str:
        return f"check:{self.check}"

    def satisfied(self, trace: Trace, verdict: Verdict) -> bool:
        return not any(c.name == self.check and not c.passed for c in verdict.checks)


@dataclass(frozen=True)
class SpanOutcome:
    """The span the cluster's failure was localized to, satisfied or not.

    One span per task, because the span id that carries a failure is task
    specific. A span the run never reached counts as unsatisfied: the step did
    not happen, so it certainly did not succeed.

    Two cases fall back to the whole verdict rather than scoring nothing: a task
    with no entry, and a span that reports no opinion about itself. The second
    one matters. Absence of the metric means the environment did not say, and
    reading that as "fine" clears every candidate on that span at once, which
    writes a false negative into the ledger.
    """

    spans: Mapping[str, str]

    @property
    def name(self) -> str:
        return "span_outcome"

    def satisfied(self, trace: Trace, verdict: Verdict) -> bool:
        span_id = self.spans.get(trace.task_id)
        if span_id is None:
            return verdict.passed
        for span in trace.spans:
            if span.span_id == span_id:
                value = span.metrics.get(SATISFIED_METRIC)
                return verdict.passed if value is None else value > 0.0
        return False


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
    objective: str = "task_outcome"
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

    The harness it holds is the world the intervention is applied to, and the
    objective is what a flip means. Neither is fixed: `against` points the same
    budget at a different harness, which is how a probe can damage a reference
    rather than repair the harness under test.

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
        objective: ProbeObjective | None = None,
        use_replay: bool = False,
        respect_determinism: bool = True,
    ) -> None:
        self.env = env
        self.harness = harness
        self.suite = suite
        self.budget = budget or ProbeBudget()
        self.baselines = baselines or BaselineStore(env, harness)
        self.objective: ProbeObjective = objective or TaskOutcome()
        self.rollouts_spent = 0.0
        self.skipped: list[Intervention] = []
        self._rule_override = rule
        self._use_replay = use_replay
        self._respect_determinism = respect_determinism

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

    def against(
        self, harness: Harness, *, objective: ProbeObjective | None = None
    ) -> CounterfactualProber:
        """The same budget and stopping rule pointed at a different harness.

        Baselines do not come along: they were measured against the harness they
        were measured against, and reusing them here is how a probe ends up
        comparing two different worlds.
        """
        return CounterfactualProber(
            self.env,
            harness,
            self.suite,
            budget=self.budget,
            rule=self._rule_override,
            objective=objective or self.objective,
            use_replay=self._use_replay,
            respect_determinism=self._respect_determinism,
        )

    async def probe_many(
        self,
        interventions: Sequence[Intervention],
        task_ids: Sequence[str],
        *,
        objective: ProbeObjective | None = None,
        exhaustive: bool = False,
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
            campaigns.append(
                await self.probe(intervention, task_ids, objective=objective, exhaustive=exhaustive)
            )
        self.skipped.extend(ordered[self.budget.max_probes :])
        return campaigns

    async def probe(
        self,
        intervention: Intervention,
        task_ids: Sequence[str],
        *,
        objective: ProbeObjective | None = None,
        exhaustive: bool = False,
    ) -> ProbeCampaign:
        """One intervention, every seed the budget allows or as few as settle it.

        `exhaustive` turns the early stop off and buys every seed round before
        deciding. It costs more and it buys resolution: two interventions that
        both stopped at the first look on the same flip rate are not the same
        measurement, they are two measurements that stopped too early to differ.
        On a deterministic environment there is only one seed round, so this is
        the same campaign at the same price.
        """
        if intervention.kind == "perturb" and not self.supports_injection:
            raise ValueError(
                "environment does not support span injection, so perturb is not a probe"
            )
        goal = objective or self.objective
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
                if goal.satisfied(baseline.trace, baseline.verdict) is not wanted:
                    ineligible += 1
                    continue
                result = await self._run_one(intervention, task, seed, baseline, goal)
                results.append(result)
                cost += result.cost_rollouts
                trials += 1
                if result.flipped:
                    successes += 1
                    flipped_tasks.append(task.id)

            if rounds < self.min_rounds:
                continue
            if exhaustive and rounds < len(self.seeds):
                continue
            decision = self.rule.decide(successes, trials, rounds - self.min_rounds + 1)
            if decision != StopReason.CONTINUE:
                break

        low, high = self.rule.interval(successes, trials)
        self.rollouts_spent += cost
        return ProbeCampaign(
            intervention=intervention,
            objective=goal.name,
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
        self,
        intervention: Intervention,
        task: Task,
        seed: int,
        baseline: BaselineOutcome,
        goal: ProbeObjective,
    ) -> ProbeResult:
        harness = self.harness.with_intervention(intervention)
        plan = self._replay_plan(intervention, baseline.trace)
        trace = await self.env.rollout(harness, task, seed=seed, replay=plan)
        verdict = await self.env.verify(task, trace)

        replayable = sum(1 for s in trace.spans if s.kind in ("model_call", "tool_call"))
        replayed = trace.metrics.get("replayed_spans", 0.0)
        fraction = replayed / replayable if replayable else 0.0
        divergence = trace.metrics.get("divergence_t", -1.0)

        # `passed` here is the objective's outcome, which is the task verdict only
        # when the objective is TaskOutcome. ProbeCampaign.objective records which.
        return ProbeResult(
            intervention=intervention,
            task_id=task.id,
            seed=seed,
            baseline_passed=goal.satisfied(baseline.trace, baseline.verdict),
            probe_passed=goal.satisfied(trace, verdict),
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
