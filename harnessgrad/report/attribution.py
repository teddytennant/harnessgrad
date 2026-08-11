"""The M1 measurement: inject faults, attribute them, score the answers.

SPEC section 11 asks one question. Damage one component of a known good harness,
run the suite, hand the failures to the attribution engine, and count how often
each of the three signals names the component that was actually damaged.
Structural is free, reflective costs one diagnoser call per cluster, causal buys
rollouts, and the table prices all three.

Five rules this file follows, because breaking them produced numbers that could
not come out wrong.

The causal number is the blames the probe separated. Two candidates that flipped
at the identical top rate are one measurement, and whatever ordered them was not
the probe, so those blames are scored on their own row instead of averaging into
the causal column. Same for the clusters where nothing flipped at all.

Localization is never measured by repairing the blamed component. Restoring the
damaged component rebuilds the intact harness byte for byte, so diffing that run
against the damaged one recomputes the ground truth instead of predicting it.
Every arm localizes with the same free heuristic instead, the first unsatisfied
span of the cluster's terminal kind, which can miss and on the mock suite does
not. That is a result about the suite and the report says so in a caveat rather
than letting a perfect column pass for a hard one.

Coverage is reported next to accuracy. A campaign where most mutators decline and
most faults change nothing is a campaign whose accuracy describes a handful of
mutators, and the reader sees that before the percentages.

A cluster-task pair is not a decision. The campaign hands an arm the same
(cluster, damaged component) once per fault that produced it, so the pair
denominator is fault multiplicity and the number of distinct decisions behind it
is much smaller. Both scores are computed, the per-decision one leads, and the
count of decisions an arm answered both ways is printed so a reader can check
whether the repeats carried anything at all.

The structural arm is scored on the property the spec claims for it. Section 5
claims an exact one-directional rule-out and a working set of 3-10, not ranking
quality, so both get measured and the rule-out gets to fail.

Every accuracy carries the count it was computed over, and any advantage an arm
holds by construction rather than by measurement is emitted as a caveat.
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
from harnessgrad.predict.faultgen import (
    BUILTIN_MUTATORS,
    FaultInjector,
    FaultMutator,
    FaultOutcome,
    FaultPlan,
)
from harnessgrad.report.standin import CallCounter, KeywordDiagnoser
from harnessgrad.types import (
    BlameBasis,
    ComponentKind,
    Environment,
    FailureCluster,
    Harness,
    ProbeBudget,
    Task,
    TaskSuite,
    Trace,
    Verdict,
)

__all__ = [
    "ARMS",
    "BASIS_LABEL",
    "BASIS_ORDER",
    "INJECTION_KIND",
    "INVERSE_PROBE",
    "LOCALIZER",
    "ArmMetrics",
    "ArmResult",
    "BasisRow",
    "CampaignConfig",
    "Caveat",
    "ConfusionRow",
    "CoverageRow",
    "ExonerationAudit",
    "M1Result",
    "RuleOutAudit",
    "decisive_span",
    "localize_span",
    "run_campaign",
    "situation_key",
]

# Structural is the free prior, reflective is one diagnoser call, causal buys
# rollouts. The order is also the order of increasing cost.
ARMS: tuple[str, ...] = ("structural", "reflective", "causal")

SATISFIED = "satisfied"

# How FaultInjector damages a component, and the probe that exactly undoes it.
# Named here so the caveat about the two matching is emitted by a live check on
# what the prober bought rather than written into a caption by hand.
INJECTION_KIND = "substitute"
INVERSE_PROBE = "restore"

LOCALIZER = "first unsatisfied span of the cluster's terminal kind"

# Every blame the campaign scores is reached one of these four ways, and only the
# first is a blame the probe decided. Order is worst-evidence-last, which is also
# the order the tables print.
BASIS_ORDER: tuple[BlameBasis, ...] = (
    BlameBasis.PROBE,
    BlameBasis.TIE_BREAK,
    BlameBasis.NO_FLIP,
    BlameBasis.UNMEASURED,
)

BASIS_LABEL: dict[str, str] = {
    BlameBasis.PROBE.value: "probe decided",
    BlameBasis.TIE_BREAK.value: "prior broke a tie among equal flippers",
    BlameBasis.NO_FLIP.value: "nothing flipped",
    BlameBasis.UNMEASURED.value: "no trial bought",
    "": "no suspect at all",
}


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
    gated: bool = False
    task_ids: list[str] = Field(default_factory=list)
    universe: int = 0
    ranked: list[str] = Field(default_factory=list)
    blamed: str = ""
    blame_basis: str = ""
    blamed_bytes: int = 0
    truth_bytes: int = 0
    truth_rank: int | None = None
    span_hits: dict[str, bool] = Field(default_factory=dict)
    step_hits: dict[str, bool] = Field(default_factory=dict)
    unlabeled_tasks: list[str] = Field(default_factory=list)
    ruled_out: list[str] = Field(default_factory=list)
    probed: list[str] = Field(default_factory=list)
    probe_kinds: list[str] = Field(default_factory=list)
    probe_strategy: str = ""
    oracle_probe: bool = False
    trials: int = 0
    blame_trials: int | None = None
    exonerated: list[str] = Field(default_factory=list)
    rollouts: float = 0.0
    llm_calls: int = 0

    @property
    def component_hit(self) -> bool:
        return self.blamed == self.truth_component

    @property
    def truth_ruled_out(self) -> bool:
        """The free mask said the component we damaged provably was not in the room."""
        return self.truth_component in self.ruled_out

    @property
    def cleared_truth(self) -> bool:
        """The probe told us the component we damaged is innocent. The worst error."""
        return self.truth_component in self.exonerated

    @property
    def working_set(self) -> int:
        return self.universe - len(self.ruled_out)


class ArmMetrics(BaseModel):
    """Totals for one arm. Every rate below divides by a count that is also here."""

    model_config = ConfigDict(extra="forbid")

    arm: str
    n_pairs: int = 0
    situations: int = 0
    situation_hits: int = 0
    situation_mixed: int = 0
    component_hits: int = 0
    top3_hits: int = 0
    reciprocal_rank: float = 0.0
    truth_unranked: int = 0
    span_labeled: int = 0
    span_hits: int = 0
    step_hits: int = 0
    gated_pairs: int = 0
    gated_component_hits: int = 0
    gated_clusters: int = 0
    rollouts: float = 0.0
    llm_calls: int = 0
    trials: int = 0
    blame_trials: int = 0
    blame_measured: int = 0
    false_exonerations: int = 0
    clusters: int = 0

    @property
    def component_accuracy(self) -> float:
        """Right component, over cluster-task pairs.

        Every pair counts, so a situation the campaign produced forty faults for
        weighs forty times one the campaign produced once. That is a weighting by
        fault multiplicity, not by decisions made, and it is why
        `situation_accuracy` sits next to it.
        """
        return self.component_hits / self.n_pairs if self.n_pairs else 0.0

    @property
    def situation_accuracy(self) -> float:
        """Right component, scoring each distinct decision once.

        A situation counts as a hit only if the arm named the damaged component
        every time that situation came round, so a situation it answered both ways
        is a miss here and is also counted on its own in `situation_mixed`.
        """
        return self.situation_hits / self.situations if self.situations else 0.0

    @property
    def gated_component_accuracy(self) -> float:
        """The same score over clusters with three or more distinct tasks behind them."""
        return self.gated_component_hits / self.gated_pairs if self.gated_pairs else 0.0

    @property
    def top3_accuracy(self) -> float:
        return self.top3_hits / self.n_pairs if self.n_pairs else 0.0

    @property
    def reachable(self) -> float:
        """Share of pairs where the damaged component was on the candidate list at all.

        The ceiling on this arm's accuracy. Everything below it is a ranking
        problem; everything above it is unreachable without widening candidates.
        """
        if not self.n_pairs:
            return 0.0
        return (self.n_pairs - self.truth_unranked) / self.n_pairs

    @property
    def span_unlabeled(self) -> int:
        """Pairs where no span carried the outcome the damage changed.

        Nothing to predict against, so they are held out of the span and step
        denominators rather than scored as misses.
        """
        return self.n_pairs - self.span_labeled

    @property
    def span_accuracy(self) -> float:
        """How often the shared localizer named the span the damage first broke."""
        return self.span_hits / self.span_labeled if self.span_labeled else 0.0

    @property
    def step_accuracy(self) -> float:
        """Right component and right span, over the pairs that have a span to get right."""
        return self.step_hits / self.span_labeled if self.span_labeled else 0.0

    @property
    def mrr(self) -> float:
        return self.reciprocal_rank / self.n_pairs if self.n_pairs else 0.0

    @property
    def rollouts_per_cluster(self) -> float:
        return self.rollouts / self.clusters if self.clusters else 0.0

    @property
    def trials_per_blame(self) -> float:
        """Trials bought on the component this arm ended up blaming."""
        return self.blame_trials / self.blame_measured if self.blame_measured else 0.0


class BasisRow(BaseModel):
    """One arm's score over the blames that were settled the same way.

    The causal arm's headline used to average all four of these together, which
    let a blame the prior chose among equal flippers count as causal. Splitting
    them is what makes the probe's own number readable.
    """

    model_config = ConfigDict(extra="forbid")

    arm: str
    basis: str
    clusters: int = 0
    pairs: int = 0
    hits: int = 0
    # Same two units as ArmMetrics, for the same reason: `pairs` counts how often
    # a decision came round, `situations` counts the decisions. Filled by
    # `_score_situations`, which needs every occurrence before it can score one.
    situations: int = 0
    situation_hits: int = 0

    @property
    def accuracy(self) -> float:
        return self.hits / self.pairs if self.pairs else 0.0

    @property
    def situation_accuracy(self) -> float:
        return self.situation_hits / self.situations if self.situations else 0.0


class CoverageRow(BaseModel):
    """What one mutator, or one component kind, contributed to the campaign."""

    model_config = ConfigDict(extra="forbid")

    label: str
    planned: int = 0
    declined: int = 0
    built: int = 0
    inert: int = 0
    live: int = 0
    components: int = 0
    components_live: int = 0

    @property
    def live_rate(self) -> float:
        """Live faults over built ones. Declines are not counted against a mutator."""
        return self.live / self.built if self.built else 0.0


class ConfusionRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arm: str
    truth: str
    blamed: str
    count: int


class RuleOutAudit(BaseModel):
    """The one property SPEC section 5 calls exact, measured instead of assumed.

    A rule-out claim is one component the mask says provably could not have caused
    the spans on the causal path. Exactly one component per cluster is guilty, so a
    cluster contributes at most one false claim, and the cluster level violation
    count is the number that matters more than the claim level precision.
    """

    model_config = ConfigDict(extra="forbid")

    arm: str
    clusters: int = 0
    universe_total: int = 0
    claims: int = 0
    false_claims: int = 0
    working_set_total: int = 0
    truth_unranked: int = 0

    @property
    def precision(self) -> float:
        return (self.claims - self.false_claims) / self.claims if self.claims else 0.0

    @property
    def violation_rate(self) -> float:
        """Clusters whose mask excluded the component that was actually damaged."""
        return self.false_claims / self.clusters if self.clusters else 0.0

    @property
    def mean_universe(self) -> float:
        return self.universe_total / self.clusters if self.clusters else 0.0

    @property
    def mean_working_set(self) -> float:
        return self.working_set_total / self.clusters if self.clusters else 0.0

    @property
    def reduction(self) -> float:
        return 1.0 - self.mean_working_set / self.mean_universe if self.universe_total else 0.0


class ExonerationAudit(BaseModel):
    """Exonerations are labeled negatives, so their quality is a headline number.

    `clusters_probing_truth` is the denominator that can be wrong. A probe cannot
    falsely clear a component it never bought a trial on, so precision measured
    over every clearance mostly measures how many innocent components were in the
    room. The rate over clusters that did probe the culprit is the real one.
    """

    model_config = ConfigDict(extra="forbid")

    arm: str
    clusters: int = 0
    clusters_probing_truth: int = 0
    clusters_clearing: int = 0
    cleared: int = 0
    correctly_cleared: int = 0
    false_exonerations: int = 0

    @property
    def precision(self) -> float:
        return self.correctly_cleared / self.cleared if self.cleared else 0.0

    @property
    def truth_clearance_rate(self) -> float:
        if not self.clusters_probing_truth:
            return 0.0
        return self.false_exonerations / self.clusters_probing_truth


class Caveat(BaseModel):
    """Something in the table that a reader should discount, with its size."""

    model_config = ConfigDict(extra="forbid")

    arm: str
    label: str
    detail: str


class M1Result(BaseModel):
    model_config = ConfigDict(extra="forbid")

    environment: str
    diagnoser: str
    localizer: str = LOCALIZER
    probe_strategy: str = ""
    oracle_probe: bool = False
    damage_seeds: list[int] = Field(default_factory=list)
    top_k: int = 0
    faults_planned: int = 0
    faults_built: int = 0
    faults_live: int = 0
    faults_inert: int = 0
    faults_declined: int = 0
    mutators_total: int = 0
    mutators_live: int = 0
    components_total: int = 0
    components_damaged: list[str] = Field(default_factory=list)
    kinds_total: int = 0
    kinds_live: int = 0
    taxonomy_kinds: int = len(ComponentKind)
    mutator_coverage: list[CoverageRow] = Field(default_factory=list)
    kind_coverage: list[CoverageRow] = Field(default_factory=list)
    # Three different units, all of them printed, because they are three
    # different denominators. `clusters` counts clustered failures, one per fault
    # per cluster, so a cluster that eleven faults reproduce is counted eleven
    # times. `clusters_distinct` counts the cluster ids behind them.
    # `situations` counts distinct (cluster, damaged component) pairs, which is
    # how many separate questions the campaign actually asked.
    clusters: int = 0
    clusters_distinct: int = 0
    situations: int = 0
    clusters_gated: int = 0
    metrics: list[ArmMetrics] = Field(default_factory=list)
    blame_basis: list[BasisRow] = Field(default_factory=list)
    confusion: list[ConfusionRow] = Field(default_factory=list)
    rule_out: RuleOutAudit | None = None
    exoneration: ExonerationAudit | None = None
    caveats: list[Caveat] = Field(default_factory=list)
    results: list[ArmResult] = Field(default_factory=list)
    seconds: float = 0.0

    def confusion_for(self, arm: str) -> list[ConfusionRow]:
        return [row for row in self.confusion if row.arm == arm]

    def basis_for(self, arm: str) -> list[BasisRow]:
        return [row for row in self.blame_basis if row.arm == arm]

    def decided_by_probe(self, arm: str) -> BasisRow | None:
        """The arm's blames that its own probe separated, and nothing else."""
        for row in self.basis_for(arm):
            if row.basis == BlameBasis.PROBE.value:
                return row
        return None

    def metrics_for(self, arm: str) -> ArmMetrics:
        for m in self.metrics:
            if m.arm == arm:
                return m
        raise KeyError(arm)


# --------------------------------------------------------------------------
# Ground truth and prediction
# --------------------------------------------------------------------------


def _satisfied(trace: Trace) -> dict[str, float]:
    return {s.span_id: s.metrics.get(SATISFIED, 1.0) for s in trace.ordered()}


def decisive_span(intact: Trace, damaged: Trace) -> str:
    """First span whose outcome the damage actually changed.

    Ground truth only. It needs both runs, so nothing that scores itself against
    it is allowed to compute it, and the arms below do not.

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


def situation_key(result: ArmResult) -> tuple[str, str]:
    """The question an arm was asked, stripped of how many faults asked it.

    One cluster plus one damaged component. Every fault that lands on the same
    component and produces the same failure signature re-presents this exact
    question, and an arm that reads the same inputs gives the same answer, so the
    repeats are one decision no matter how many pairs they contribute.
    """
    return (result.cluster_id, result.truth_component)


def _score_situations(
    results: Sequence[ArmResult],
    metrics: Sequence[ArmMetrics],
    basis_rows: Sequence[BasisRow] = (),
) -> None:
    """Fill in each arm's per-situation score alongside its per-pair one.

    Written as a pass over the finished results rather than folded into `_tally`
    because it needs every occurrence of a situation before it can say whether the
    arm was consistent about it, and consistency is the whole evidence for whether
    the repeats are redundant.

    The basis rows get the same treatment, because the probe-decided row carries
    the largest number the report prints and a per-pair number on its own is the
    one thing this report is not willing to hand anybody.
    """
    for m in metrics:
        groups: dict[tuple[str, str], list[bool]] = {}
        for result in results:
            if result.arm == m.arm:
                groups.setdefault(situation_key(result), []).append(result.component_hit)
        m.situations = len(groups)
        m.situation_hits = sum(1 for hits in groups.values() if all(hits))
        m.situation_mixed = sum(1 for hits in groups.values() if any(hits) and not all(hits))

    for row in basis_rows:
        by_basis: dict[tuple[str, str], list[bool]] = {}
        for result in results:
            if result.arm == row.arm and result.blame_basis == row.basis:
                by_basis.setdefault(situation_key(result), []).append(result.component_hit)
        row.situations = len(by_basis)
        row.situation_hits = sum(1 for hits in by_basis.values() if all(hits))


def localize_span(trace: Trace, cluster: FailureCluster) -> str:
    """Where an arm says the failure happened, from the failing run alone.

    This is the span the engine sliced on, so it is the arm's own answer and not a
    separate estimator bolted on for scoring. It is also shared by all three arms,
    because none of the three produces a span of its own. Consequence: step level
    separates the arms only through which component they blamed.
    """
    return focus_span_id(trace, cluster.signature.terminal_span_kind)


@dataclass(frozen=True)
class _Case:
    """One live fault, its damaged harness, and the ground truth about it.

    `mutator` is the mutator's name rather than its MutatorKind, so a row in the
    coverage table and a row in the confusion matrix mean the same thing.
    """

    outcome: FaultOutcome
    mutator: str
    truth_steps: dict[str, str]
    traces: dict[str, Trace]
    verdicts: dict[str, Verdict]


# --------------------------------------------------------------------------
# Coverage
# --------------------------------------------------------------------------


@dataclass
class _Cover:
    """Mutable twin of CoverageRow, kept separate so the emitted model stays frozen."""

    planned: int = 0
    declined: int = 0
    built: int = 0
    live: int = 0
    components: set[str] = field(default_factory=set)
    components_live: set[str] = field(default_factory=set)

    def row(self, label: str) -> CoverageRow:
        return CoverageRow(
            label=label,
            planned=self.planned,
            declined=self.declined,
            built=self.built,
            inert=self.built - self.live,
            live=self.live,
            components=len(self.components),
            components_live=len(self.components_live),
        )


class _Coverage:
    """Per mutator and per kind counts, so accuracy is never read without them.

    Three states a planned fault can end in. Declined means the mutator looked at
    the text and said it had nothing to change. Inert means it changed the text
    and no task noticed. Live means at least one task failed under it.

    Rows are keyed on the mutator's own name and not on its MutatorKind, because
    several mutators share a kind and they do not share a live rate. Two variants
    of degrade_tool_output filed under one label would hide that one of them never
    fires on this suite.
    """

    def __init__(
        self,
        plans: Sequence[FaultPlan],
        kinds: Mapping[str, ComponentKind],
        mutators: Sequence[str] = (),
    ) -> None:
        self.kinds = kinds
        self.by_mutator: dict[str, _Cover] = {}
        self.by_kind: dict[str, _Cover] = {}
        self.plan_of = {p.fault_id: p for p in plans}
        # A mutator that applies to nothing in this harness still gets a row. An
        # all-zero row is the point: it says the campaign never tried.
        for name in mutators:
            self._mutator(name)
        for plan in plans:
            kind = kinds[plan.component_id]
            for cover in (self._mutator(plan.mutator), self._kind(kind)):
                cover.planned += 1
                cover.components.add(plan.component_id)

    def _mutator(self, name: str) -> _Cover:
        return self.by_mutator.setdefault(name, _Cover())

    def _kind(self, kind: ComponentKind) -> _Cover:
        return self.by_kind.setdefault(kind.value, _Cover())

    def mutator_of(self, fault_id: str, fallback: str) -> str:
        plan = self.plan_of.get(fault_id)
        return plan.mutator if plan is not None else fallback

    def declined(self, fault_id: str) -> None:
        plan = self.plan_of.get(fault_id)
        if plan is None:
            return
        self._mutator(plan.mutator).declined += 1
        self._kind(self.kinds[plan.component_id]).declined += 1

    def built(self, mutator: str, component_id: str, *, live: bool) -> None:
        kind = self.kinds[component_id]
        for cover in (self._mutator(mutator), self._kind(kind)):
            cover.built += 1
            if live:
                cover.live += 1
                cover.components_live.add(component_id)

    def mutator_rows(self) -> list[CoverageRow]:
        return [self.by_mutator[name].row(name) for name in sorted(self.by_mutator)]

    def kind_rows(self) -> list[CoverageRow]:
        return [self.by_kind[name].row(name) for name in sorted(self.by_kind)]


# --------------------------------------------------------------------------
# The campaign
# --------------------------------------------------------------------------


@dataclass
class _Tally:
    metrics: ArmMetrics
    rule_out: RuleOutAudit
    exoneration: ExonerationAudit
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)
    basis: dict[str, BasisRow] = field(default_factory=dict)

    def basis_rows(self) -> list[BasisRow]:
        """Fixed order, and only the bases this arm actually produced."""
        known = [b.value for b in BASIS_ORDER]
        ordered = sorted(self.basis, key=lambda b: known.index(b) if b in known else len(known))
        return [self.basis[b] for b in ordered]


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

    refs = harness.components()
    kinds: dict[str, ComponentKind] = {cid: ref.kind for cid, ref in refs.items()}

    injector = FaultInjector(env, suite, mutators=mutators, run_id="m1-report")
    plans = injector.plan(harness, seeds=cfg.damage_seeds)
    if cfg.max_faults is not None:
        plans = plans[: cfg.max_faults]
    coverage = _Coverage(plans, kinds, [m.name for m in injector.mutators])
    declined: list[tuple[str, str]] = []

    tallies = {
        arm: _Tally(ArmMetrics(arm=arm), RuleOutAudit(arm=arm), ExonerationAudit(arm=arm))
        for arm in cfg.arms
    }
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
        mutator = coverage.mutator_of(outcome.fault.fault_id, outcome.fault.mutator.value)
        coverage.built(mutator, outcome.fault.component_id, live=bool(failures))
        if not failures:
            continue
        live += 1
        damaged_components.add(outcome.fault.component_id)
        case = _Case(
            outcome=outcome,
            mutator=mutator,
            truth_steps={
                task.id: decisive_span(intact[task.id], trace) for task, trace, _ in failures
            },
            traces={trace.trace_id: trace for _, trace, _ in failures},
            verdicts={trace.trace_id: verdict for _, trace, verdict in failures},
        )
        clusters, gated_ids = _clusters(failures)
        clusters_seen += len(clusters)
        clusters_gated += len(gated_ids)
        for cluster in clusters:
            gated = cluster.id in gated_ids
            for arm in cfg.arms:
                result = await _run_arm(
                    arm, cfg, env, suite, case, cluster, client, kinds, gated=gated
                )
                results.append(result)
                _tally(tallies[arm], result)

    for fault_id, _ in declined:
        coverage.declined(fault_id)

    mutator_rows = coverage.mutator_rows()
    kind_rows = coverage.kind_rows()
    metrics = [tallies[arm].metrics for arm in cfg.arms]
    basis_rows = [row for arm in cfg.arms for row in tallies[arm].basis_rows()]
    _score_situations(results, metrics, basis_rows)
    causal_arm = "causal" if "causal" in cfg.arms else cfg.arms[0]
    free_arm = "structural" if "structural" in cfg.arms else cfg.arms[0]
    confusion = [
        ConfusionRow(arm=arm, truth=truth, blamed=blamed, count=n)
        for arm in cfg.arms
        for (truth, blamed), n in sorted(tallies[arm].confusion.items())
    ]

    probed = next((r for r in results if r.probe_strategy), None)
    return M1Result(
        environment=env.capabilities().name,
        diagnoser=name,
        probe_strategy=probed.probe_strategy if probed else "",
        oracle_probe=bool(probed and probed.oracle_probe),
        damage_seeds=list(cfg.damage_seeds),
        top_k=cfg.top_k,
        faults_planned=len(plans),
        faults_built=built,
        faults_live=live,
        faults_inert=built - live,
        faults_declined=len(declined),
        mutators_total=len(mutator_rows),
        mutators_live=sum(1 for row in mutator_rows if row.live),
        components_total=len(refs),
        components_damaged=sorted(damaged_components),
        kinds_total=len(kind_rows),
        kinds_live=sum(1 for row in kind_rows if row.live),
        mutator_coverage=mutator_rows,
        kind_coverage=kind_rows,
        clusters=clusters_seen,
        clusters_distinct=len({r.cluster_id for r in results}),
        situations=len({situation_key(r) for r in results}),
        clusters_gated=clusters_gated,
        metrics=metrics,
        blame_basis=basis_rows,
        confusion=confusion,
        rule_out=tallies[free_arm].rule_out,
        exoneration=tallies[causal_arm].exoneration,
        caveats=_caveats(cfg, client, results, tallies[free_arm].rule_out),
        results=results,
        seconds=time.monotonic() - started,
    )


def _clusters(
    failures: Sequence[tuple[Task, Trace, Verdict]],
) -> tuple[list[FailureCluster], set[str]]:
    """Every cluster, plus the ids of those that clear the consensus gate.

    Attribution is scored on all of them and reported both ways. The gate is a
    policy about which clusters may produce an edit, not about which failures can
    be attributed, and scoring only the gated ones would throw away most of the
    single-task faults that a fault campaign is made of. Nothing here emits a
    Gradient, and the Gradient type refuses fewer than three supporting tasks on
    its own.
    """
    clusters = cluster_failures(observe_all(failures))
    if not clusters:
        return clusters, set()
    return clusters, set(consensus_gate(clusters).admitted_ids)


async def _run_arm(
    arm: str,
    cfg: CampaignConfig,
    env: Environment,
    suite: TaskSuite,
    case: _Case,
    cluster: FailureCluster,
    client: LLMClient,
    universe: Mapping[str, ComponentKind],
    *,
    gated: bool,
) -> ArmResult:
    damaged = case.outcome.harness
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
    # Kept so a tie-break can be read as what it is. The prior that broke it is
    # mostly byte mass, and the damaged component is the one that lost bytes.
    provenance = {a.component_id: a.evidence.provenance_bytes for a in report.attributions}

    trials = {c.intervention.component_id: c.n_trials for c in report.campaigns}
    span_hits: dict[str, bool] = {}
    step_hits: dict[str, bool] = {}
    unlabeled: list[str] = []
    for task_id in sorted(set(cluster.task_ids)):
        truth_span = case.truth_steps.get(task_id, "")
        if not truth_span:
            # No span carries the outcome the damage changed, so there is nothing
            # to score a localization against. Counted, never scored as a miss.
            unlabeled.append(task_id)
            continue
        span_hits[task_id] = _localize(case, cluster, task_id) == truth_span
        step_hits[task_id] = span_hits[task_id] and blamed == truth

    return ArmResult(
        arm=arm,
        fault_id=case.outcome.fault.fault_id,
        mutator=case.mutator,
        truth_component=truth,
        cluster_id=cluster.id,
        gated=gated,
        task_ids=sorted(set(cluster.task_ids)),
        universe=len(universe),
        ranked=ranked,
        blamed=blamed,
        blame_basis=report.blame_basis.value if report.blame_basis is not None else "",
        blamed_bytes=provenance.get(blamed, 0),
        truth_bytes=provenance.get(truth, 0),
        truth_rank=truth_rank,
        span_hits=span_hits,
        step_hits=step_hits,
        unlabeled_tasks=unlabeled,
        ruled_out=list(report.ruled_out),
        probed=sorted(trials),
        probe_kinds=sorted({c.intervention.kind for c in report.campaigns}),
        probe_strategy=report.probe_strategy if report.campaigns else "",
        oracle_probe=report.oracle_probe and bool(report.campaigns),
        trials=sum(trials.values()),
        blame_trials=trials.get(blamed),
        exonerated=list(report.exonerated),
        rollouts=report.rollouts_spent,
        llm_calls=counter.calls,
    )


def _localize(case: _Case, cluster: FailureCluster, task_id: str) -> str:
    for tid in cluster.trace_ids:
        trace = case.traces.get(tid)
        if trace is not None and trace.task_id == task_id:
            return localize_span(trace, cluster)
    return ""


def _tally(tally: _Tally, result: ArmResult) -> None:
    m = tally.metrics
    pairs = len(result.task_ids)
    m.n_pairs += pairs
    m.clusters += 1
    m.rollouts += result.rollouts
    m.llm_calls += result.llm_calls
    m.trials += result.trials
    if result.blame_trials is not None:
        m.blame_trials += result.blame_trials
        m.blame_measured += 1
    row = tally.basis.setdefault(
        result.blame_basis, BasisRow(arm=result.arm, basis=result.blame_basis)
    )
    row.clusters += 1
    row.pairs += pairs
    row.hits += pairs if result.component_hit else 0
    if result.component_hit:
        m.component_hits += pairs
    if result.truth_rank is None:
        m.truth_unranked += pairs
    else:
        if result.truth_rank <= 3:
            m.top3_hits += pairs
        m.reciprocal_rank += pairs / result.truth_rank
    if result.gated:
        m.gated_clusters += 1
        m.gated_pairs += pairs
        if result.component_hit:
            m.gated_component_hits += pairs
    m.span_labeled += len(result.span_hits)
    m.span_hits += sum(1 for hit in result.span_hits.values() if hit)
    m.step_hits += sum(1 for hit in result.step_hits.values() if hit)

    key = (result.truth_component, result.blamed or "<none>")
    tally.confusion[key] = tally.confusion.get(key, 0) + 1

    ruling = tally.rule_out
    ruling.clusters += 1
    ruling.universe_total += result.universe
    ruling.claims += len(result.ruled_out)
    ruling.working_set_total += result.working_set
    if result.truth_ruled_out:
        ruling.false_claims += 1
    if result.truth_rank is None:
        ruling.truth_unranked += 1

    audit = tally.exoneration
    audit.clusters += 1
    if result.truth_component in result.probed:
        audit.clusters_probing_truth += 1
    if result.exonerated:
        audit.clusters_clearing += 1
    audit.cleared += len(result.exonerated)
    audit.correctly_cleared += sum(1 for c in result.exonerated if c != result.truth_component)
    if result.cleared_truth:
        audit.false_exonerations += 1
        m.false_exonerations += 1


def _caveats(
    cfg: CampaignConfig,
    client: LLMClient,
    results: Sequence[ArmResult],
    rule_out: RuleOutAudit,
) -> list[Caveat]:
    """Every advantage or defect the run can detect about itself.

    All of these are read off the run rather than written down, so an arm that
    stops holding an advantage stops claiming one.
    """
    out: list[Caveat] = []

    probed = [r for r in results if r.probe_strategy]
    if probed:
        probed_truth = sum(1 for r in probed if r.truth_component in r.probed)
        name = probed[0].probe_strategy
        parts = [
            f"the {name} strategy bought every trial behind this arm, and it probed the "
            f"damaged component in {probed_truth} of {len(probed)} clusters"
        ]
        if probed[0].oracle_probe:
            parts.append(
                "the engine reports it as an oracle: it needs the component's original text "
                "to run, so the arm's numbers are a ceiling on what it could do and not a "
                "result it earned"
            )
        if INVERSE_PROBE in probed[0].probe_kinds:
            parts.append(
                f"the intervention is {INVERSE_PROBE}, the exact inverse of the "
                f"{INJECTION_KIND} that injected the fault, so probing the damaged component "
                f"rebuilds the intact harness byte for byte"
            )
        out.append(
            Caveat(
                arm=probed[0].arm,
                label="probe is an oracle" if probed[0].oracle_probe else "probe strategy",
                detail="; ".join(parts),
            )
        )

    first = cfg.arms[0] if cfg.arms else ""
    own = [r for r in results if r.arm == first]

    pairs = sum(len(r.task_ids) for r in own)
    situations: dict[tuple[str, str], int] = {}
    per_mutator: dict[str, int] = {}
    for r in own:
        key = situation_key(r)
        situations[key] = situations.get(key, 0) + len(r.task_ids)
        per_mutator[r.mutator] = per_mutator.get(r.mutator, 0) + len(r.task_ids)
    if situations and len(situations) < pairs:
        busiest = sorted(per_mutator.items(), key=lambda kv: (-kv[1], kv[0]))[:2]
        out.append(
            Caveat(
                arm="all",
                label="pairs are not decisions",
                detail=(
                    f"the {pairs} cluster-task pairs under every accuracy above are "
                    f"{len(situations)} distinct (cluster, damaged component) situations "
                    f"recurring, over {len({k[0] for k in situations})} distinct clusters; the "
                    f"largest single situation contributes {max(situations.values())} pairs, and "
                    + " and ".join(f"{name} contributes {n}" for name, n in busiest)
                    + "; a per-pair score therefore weights each decision by how many faults "
                    "landed on it, so the per-situation column is the one to quote"
                ),
            )
        )

    labeled = sum(len(r.span_hits) for r in own)
    span_hits = sum(1 for r in own for hit in r.span_hits.values() if hit)
    unlabeled = sum(len(r.unlabeled_tasks) for r in own)
    if own:
        parts = [
            f"no arm produces a span of its own, so all of them localize with the {LOCALIZER} "
            f"and the span column is identical across arms"
        ]
        if span_hits == labeled:
            parts.append(
                f"it named the decisive span on all {labeled} labeled pairs, so on this "
                f"environment the step column is the component column restricted to those "
                f"pairs and carries nothing of its own"
            )
        else:
            parts.append(
                f"it missed {labeled - span_hits} of {labeled} labeled pairs, and those "
                f"misses are the only thing separating step level from component level"
            )
        if unlabeled:
            parts.append(
                f"a further {unlabeled} pairs have no decisive span in the ground truth, "
                f"because the check they failed is not tied to any span outcome, and they are "
                f"held out of both denominators rather than scored"
            )
        out.append(Caveat(arm="all", label="localization is shared", detail="; ".join(parts)))

    undecided = [r for r in results if r.probe_strategy and r.blame_basis != BlameBasis.PROBE.value]
    if undecided:
        arm = undecided[0].arm
        own = [r for r in results if r.arm == arm]
        counts = {
            basis.value: [r for r in undecided if r.blame_basis == basis.value]
            for basis in BASIS_ORDER[1:]
        }
        said = [
            f"{BASIS_LABEL[basis]} in {len(rows)} ({sum(1 for r in rows if r.component_hit)} right)"
            for basis, rows in counts.items()
            if rows
        ]
        out.append(
            Caveat(
                arm=arm,
                label="the probe did not decide every blame",
                detail=(
                    f"of {len(own)} clusters this arm blamed something in, "
                    + ", ".join(said)
                    + "; those blames carry a trial count and were still settled by the free "
                    "prior, so they belong outside the causal number"
                ),
            )
        )

    if isinstance(client, KeywordDiagnoser):
        out.append(
            Caveat(
                arm="reflective",
                label="diagnoser is a stand-in",
                detail=(
                    "the reflective arm ran against the offline keyword diagnoser, not a "
                    "language model, so its level is a floor and not a measurement of any model"
                ),
            )
        )

    if rule_out.false_claims:
        out.append(
            Caveat(
                arm="structural",
                label="rule-out is not exact here",
                detail=(
                    f"the zero-bytes rule-out excluded the damaged component in "
                    f"{rule_out.false_claims} of {rule_out.clusters} clusters, so the direction "
                    f"SPEC section 5 calls exact does not hold on this environment"
                ),
            )
        )

    return out
