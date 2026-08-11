"""The M1 measurement: inject faults, attribute them, score the answers.

The question this file exists to answer is the one from SPEC section 11. Damage
one component of a known good harness, run the suite, hand the failures to the
attribution engine, and count how often each of the three signals names the
component that was actually damaged. Structural is free, reflective costs one
diagnoser call per cluster, causal costs rollouts. The table prices all three.

Two scores, following Who&When so the numbers are comparable to its 53.5% and
14.2%. Component level asks whether the blamed component is the damaged one.
Step level asks whether the blamed component is the damaged one *and* the span
it was localized to is the span where the damage first changed behaviour, which
is a strictly harder question and is where LLM attribution collapses.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.attribute.engine import AttributionEngine
from harnessgrad.attribute.probe import CounterfactualProber
from harnessgrad.attribute.reflective import LLMClient, ReflectiveRanker
from harnessgrad.attribute.structural import StructuralAttributor, focus_span_id
from harnessgrad.cluster import cluster_failures, consensus_gate, observe_all
from harnessgrad.env.mock import MockEnvironment, default_harness, default_suite
from harnessgrad.predict.faultgen import BUILTIN_MUTATORS, FaultInjector, FaultMutator, FaultOutcome
from harnessgrad.report.standin import CallCounter, KeywordDiagnoser
from harnessgrad.types import (
    ComponentKind,
    Environment,
    FailureCluster,
    Harness,
    Intervention,
    ProbeBudget,
    Task,
    TaskSuite,
    Trace,
    Verdict,
)

__all__ = [
    "ARMS",
    "ArmMetrics",
    "ArmResult",
    "CampaignConfig",
    "ConfusionRow",
    "ExonerationAudit",
    "M1Result",
    "run_campaign",
]

# Structural is the free prior, reflective is one diagnoser call, causal buys
# rollouts. The order is also the order of increasing cost.
ARMS: tuple[str, ...] = ("structural", "reflective", "causal")

SATISFIED = "satisfied"


@dataclass(frozen=True)
class CampaignConfig:
    """Everything that changes what the numbers mean, in one place."""

    damage_seeds: tuple[int, ...] = tuple(range(10))
    rollout_seed: int = 0
    top_k: int = 4
    max_faults: int | None = None
    max_probes: int = 8
    max_rollout_equivalents: float = 512.0
    alpha: float = 0.05
    arms: tuple[str, ...] = ARMS

    def budget(self) -> ProbeBudget:
        return ProbeBudget(
            max_probes=self.max_probes,
            max_rollout_equivalents=self.max_rollout_equivalents,
            alpha=self.alpha,
        )


class ArmResult(BaseModel):
    """One arm's answer for one cluster of one injected fault."""

    model_config = ConfigDict(extra="forbid")

    arm: str
    fault_id: str
    mutator: str
    truth_component: str
    cluster_id: str
    task_ids: list[str] = Field(default_factory=list)
    ranked: list[str] = Field(default_factory=list)
    blamed: str = ""
    truth_rank: int | None = None
    span_hits: dict[str, bool] = Field(default_factory=dict)
    step_hits: dict[str, bool] = Field(default_factory=dict)
    exonerated: list[str] = Field(default_factory=list)
    rollouts: float = 0.0
    llm_calls: int = 0

    @property
    def component_hit(self) -> bool:
        return self.blamed == self.truth_component

    @property
    def cleared_truth(self) -> bool:
        """The probe told us the component we damaged is innocent. The worst error."""
        return self.truth_component in self.exonerated


class ArmMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arm: str
    n_pairs: int = 0
    component_hits: int = 0
    top3_hits: int = 0
    reciprocal_rank: float = 0.0
    span_hits: int = 0
    step_hits: int = 0
    rollouts: float = 0.0
    llm_calls: int = 0
    false_exonerations: int = 0
    clusters: int = 0

    @property
    def component_accuracy(self) -> float:
        return self.component_hits / self.n_pairs if self.n_pairs else 0.0

    @property
    def top3_accuracy(self) -> float:
        return self.top3_hits / self.n_pairs if self.n_pairs else 0.0

    @property
    def span_accuracy(self) -> float:
        """Right span, whatever it blamed. Separates localizing from attributing."""
        return self.span_hits / self.n_pairs if self.n_pairs else 0.0

    @property
    def step_accuracy(self) -> float:
        return self.step_hits / self.n_pairs if self.n_pairs else 0.0

    @property
    def mrr(self) -> float:
        return self.reciprocal_rank / self.n_pairs if self.n_pairs else 0.0

    @property
    def rollouts_per_cluster(self) -> float:
        return self.rollouts / self.clusters if self.clusters else 0.0


class ConfusionRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arm: str
    truth: str
    blamed: str
    count: int


class ExonerationAudit(BaseModel):
    """Exonerations are labeled negatives, so their quality is a headline number."""

    model_config = ConfigDict(extra="forbid")

    arm: str
    cleared: int = 0
    correctly_cleared: int = 0
    false_exonerations: int = 0

    @property
    def precision(self) -> float:
        return self.correctly_cleared / self.cleared if self.cleared else 0.0


class M1Result(BaseModel):
    model_config = ConfigDict(extra="forbid")

    environment: str
    diagnoser: str
    damage_seeds: list[int] = Field(default_factory=list)
    top_k: int = 0
    faults_planned: int = 0
    faults_built: int = 0
    faults_live: int = 0
    faults_inert: int = 0
    faults_declined: int = 0
    clusters: int = 0
    clusters_gated: int = 0
    components_damaged: list[str] = Field(default_factory=list)
    metrics: list[ArmMetrics] = Field(default_factory=list)
    confusion: list[ConfusionRow] = Field(default_factory=list)
    exoneration: ExonerationAudit | None = None
    results: list[ArmResult] = Field(default_factory=list)
    seconds: float = 0.0

    def confusion_for(self, arm: str) -> list[ConfusionRow]:
        return [row for row in self.confusion if row.arm == arm]

    def metrics_for(self, arm: str) -> ArmMetrics:
        for m in self.metrics:
            if m.arm == arm:
                return m
        raise KeyError(arm)


# --------------------------------------------------------------------------
# Ground truth
# --------------------------------------------------------------------------


def _satisfied(trace: Trace) -> dict[str, float]:
    return {s.span_id: s.metrics.get(SATISFIED, 1.0) for s in trace.ordered()}


def decisive_span(intact: Trace, damaged: Trace) -> str:
    """First span whose outcome the damage actually changed.

    Falls back to the first span the damaged run failed on, which covers the case
    where damage removed the span entirely instead of failing it.
    """
    before = _satisfied(intact)
    for span in damaged.ordered():
        after = span.metrics.get(SATISFIED, 1.0)
        if after <= 0.0 and before.get(span.span_id, 1.0) > 0.0:
            return span.span_id
    for span in damaged.ordered():
        if span.metrics.get(SATISFIED, 1.0) <= 0.0:
            return span.span_id
    return ""


@dataclass(frozen=True)
class _Case:
    """One live fault, its damaged harness, and the ground truth about it."""

    outcome: FaultOutcome
    truth_steps: dict[str, str]
    traces: dict[str, Trace]
    verdicts: dict[str, Verdict]


# --------------------------------------------------------------------------
# The campaign
# --------------------------------------------------------------------------


@dataclass
class _Tally:
    metrics: ArmMetrics
    exoneration: ExonerationAudit
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)


async def run_campaign(
    config: CampaignConfig | None = None,
    *,
    env: Environment | None = None,
    harness: Harness | None = None,
    suite: TaskSuite | None = None,
    diagnoser: LLMClient | None = None,
    mutators: Sequence[FaultMutator] = BUILTIN_MUTATORS,
    diagnoser_name: str = "",
) -> M1Result:
    """Run the whole M1 measurement and return every number it produced.

    Defaults to the mock airline environment and the offline stand-in diagnoser,
    which is what makes this runnable in a test with no network.
    """
    cfg = config or CampaignConfig()
    started = time.monotonic()

    suite = suite or default_suite()
    env = env or MockEnvironment(suite)
    harness = harness or default_harness()
    client = diagnoser or KeywordDiagnoser()
    name = diagnoser_name or type(client).__name__

    intact: dict[str, Trace] = {}
    for task in suite.tasks:
        trace = await env.rollout(harness, task, seed=cfg.rollout_seed)
        intact[task.id] = trace

    injector = FaultInjector(env, suite, mutators=mutators, run_id="m1-report")
    declined: list[tuple[str, str]] = []
    planned = len(injector.plan(harness, seeds=cfg.damage_seeds))

    tallies = {arm: _Tally(ArmMetrics(arm=arm), ExonerationAudit(arm=arm)) for arm in cfg.arms}
    results: list[ArmResult] = []
    built = 0
    live = 0
    clusters_seen = 0
    clusters_gated = 0
    damaged_components: set[str] = set()

    outcomes = injector.iter_faults(
        harness,
        seeds=cfg.damage_seeds,
        rollout_seeds=(cfg.rollout_seed,),
        max_faults=cfg.max_faults,
        skipped=declined,
    )
    async for outcome in outcomes:
        built += 1
        failures = outcome.failures()
        if not failures:
            continue
        live += 1
        damaged_components.add(outcome.fault.component_id)
        case = _Case(
            outcome=outcome,
            truth_steps={
                task.id: decisive_span(intact[task.id], trace) for task, trace, _ in failures
            },
            traces={trace.trace_id: trace for _, trace, _ in failures},
            verdicts={trace.trace_id: verdict for _, trace, verdict in failures},
        )
        clusters, gated = _clusters(failures)
        clusters_seen += len(clusters)
        clusters_gated += gated
        for cluster in clusters:
            for arm in cfg.arms:
                result = await _run_arm(arm, cfg, env, suite, case, cluster, client)
                results.append(result)
                _tally(tallies[arm], result)

    metrics = [tallies[arm].metrics for arm in cfg.arms]
    causal_arm = "causal" if "causal" in cfg.arms else cfg.arms[0]
    confusion = [
        ConfusionRow(arm=arm, truth=truth, blamed=blamed, count=n)
        for arm in cfg.arms
        for (truth, blamed), n in sorted(tallies[arm].confusion.items())
    ]

    return M1Result(
        environment=env.capabilities().name,
        diagnoser=name,
        damage_seeds=list(cfg.damage_seeds),
        top_k=cfg.top_k,
        faults_planned=planned,
        faults_built=built,
        faults_live=live,
        faults_inert=built - live,
        faults_declined=len(declined),
        clusters=clusters_seen,
        clusters_gated=clusters_gated,
        components_damaged=sorted(damaged_components),
        metrics=metrics,
        confusion=confusion,
        exoneration=tallies[causal_arm].exoneration,
        results=results,
        seconds=time.monotonic() - started,
    )


def _clusters(failures: Sequence[tuple[Task, Trace, Verdict]]) -> tuple[list[FailureCluster], int]:
    """Every cluster, plus how many of them clear the consensus gate.

    Attribution is scored on all of them. The gate is a policy about which
    clusters may produce an edit, not about which failures can be attributed, and
    scoring only the gated ones would throw away most of the single-task faults
    that a fault campaign is made of. Nothing here emits a Gradient, and the
    Gradient type refuses fewer than three supporting tasks on its own.
    """
    clusters = cluster_failures(observe_all(failures))
    gated = len(consensus_gate(clusters).admitted) if clusters else 0
    return clusters, gated


async def _run_arm(
    arm: str,
    cfg: CampaignConfig,
    env: Environment,
    suite: TaskSuite,
    case: _Case,
    cluster: FailureCluster,
    client: LLMClient,
) -> ArmResult:
    damaged = case.outcome.harness
    universe: Mapping[str, ComponentKind] = {
        cid: ref.kind for cid, ref in damaged.components().items()
    }
    traces = [case.traces[tid] for tid in cluster.trace_ids if tid in case.traces]
    verdicts = {tid: case.verdicts[tid] for tid in cluster.trace_ids if tid in case.verdicts}

    counter = CallCounter(client)
    ranker = ReflectiveRanker(counter) if arm in ("reflective", "causal") else None
    prober = (
        CounterfactualProber(env, damaged, suite, budget=cfg.budget()) if arm == "causal" else None
    )
    engine = AttributionEngine(
        StructuralAttributor(), ranker=ranker, prober=prober, top_k=cfg.top_k
    )
    report = await engine.attribute(cluster, traces, verdicts=verdicts, universe=universe)

    ranked = [a.component_id for a in report.attributions]
    blamed = ranked[0] if ranked else ""
    truth = case.outcome.fault.component_id
    truth_rank = ranked.index(truth) + 1 if truth in ranked else None
    rollouts = report.rollouts_spent

    span_hits: dict[str, bool] = {}
    step_hits: dict[str, bool] = {}
    for task_id in sorted(set(cluster.task_ids)):
        truth_span = case.truth_steps.get(task_id, "")
        if arm == "causal":
            predicted, spent = await _causal_step(env, damaged, suite, task_id, blamed, case)
            rollouts += spent
        else:
            predicted = _heuristic_step(case, cluster, task_id)
        span_hits[task_id] = bool(truth_span) and predicted == truth_span
        step_hits[task_id] = span_hits[task_id] and blamed == truth

    return ArmResult(
        arm=arm,
        fault_id=case.outcome.fault.fault_id,
        mutator=case.outcome.fault.mutator.value,
        truth_component=truth,
        cluster_id=cluster.id,
        task_ids=sorted(set(cluster.task_ids)),
        ranked=ranked,
        blamed=blamed,
        truth_rank=truth_rank,
        span_hits=span_hits,
        step_hits=step_hits,
        exonerated=list(report.exonerated),
        rollouts=rollouts,
        llm_calls=counter.calls,
    )


def _heuristic_step(case: _Case, cluster: FailureCluster, task_id: str) -> str:
    """What a free method can say about which step broke: the first unsatisfied one."""
    for tid in cluster.trace_ids:
        trace = case.traces.get(tid)
        if trace is not None and trace.task_id == task_id:
            return focus_span_id(trace, cluster.signature.terminal_span_kind)
    return ""


async def _causal_step(
    env: Environment,
    damaged: Harness,
    suite: TaskSuite,
    task_id: str,
    blamed: str,
    case: _Case,
) -> tuple[str, float]:
    """Measure the step instead of guessing it: repair the suspect and diff the spans.

    Wrong suspect means no span changes and no step is named, which is the right
    answer to give: the localization is only as good as the attribution under it.
    """
    if not blamed:
        return "", 0.0
    task = suite.get(task_id)
    before = next((tr for tr in case.traces.values() if tr.task_id == task_id), None)
    if before is None:
        return "", 0.0
    repaired = damaged.with_intervention(Intervention(component_id=blamed, kind="restore"))
    after = await env.rollout(repaired, task, seed=before.seed)
    return decisive_span(after, before), 1.0


def _tally(tally: _Tally, result: ArmResult) -> None:
    m = tally.metrics
    pairs = len(result.task_ids)
    m.n_pairs += pairs
    m.clusters += 1
    m.rollouts += result.rollouts
    m.llm_calls += result.llm_calls
    if result.component_hit:
        m.component_hits += pairs
    if result.truth_rank is not None:
        if result.truth_rank <= 3:
            m.top3_hits += pairs
        m.reciprocal_rank += pairs / result.truth_rank
    m.span_hits += sum(1 for hit in result.span_hits.values() if hit)
    m.step_hits += sum(1 for hit in result.step_hits.values() if hit)

    key = (result.truth_component, result.blamed or "<none>")
    tally.confusion[key] = tally.confusion.get(key, 0) + 1

    audit = tally.exoneration
    audit.cleared += len(result.exonerated)
    audit.correctly_cleared += sum(1 for c in result.exonerated if c != result.truth_component)
    if result.cleared_truth:
        audit.false_exonerations += 1
        m.false_exonerations += 1
