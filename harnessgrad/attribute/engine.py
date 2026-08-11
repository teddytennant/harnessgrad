"""Fuses the three signals and emits what the loop is allowed to act on.

Two probe strategies ship. `DamageProbe` is the default and it is the one the M1
number is allowed to rest on: it ablates a candidate on the reference harness and
asks whether that alone reproduces the failure, which is answerable without
knowing the answer. `RestoreProbe` puts the candidate's previous text back, which
is a real thing to try in a training loop and an oracle in a fault campaign,
because the campaign built the fault by replacing that same text.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.attribute.probe import (
    CounterfactualProber,
    ProbeCampaign,
    ProbeObjective,
    SpanOutcome,
    TaskOutcome,
    reference_harness,
)
from harnessgrad.attribute.reflective import ReflectiveRanker
from harnessgrad.attribute.stats import StopReason
from harnessgrad.attribute.structural import StructuralAttributor
from harnessgrad.cluster.consensus import consensus_gate, emit_gradient
from harnessgrad.types import (
    Attribution,
    AttributionEvidence,
    AttributionMethod,
    BlameBasis,
    ComponentKind,
    FailureCluster,
    Gradient,
    Intervention,
    Trace,
    TraceSlice,
    Verdict,
)

__all__ = [
    "AttributionEngine",
    "AttributionReport",
    "DamageProbe",
    "EngineWeights",
    "ProbeStrategy",
    "RestoreProbe",
    "blame_bases",
]

_BASIS_PHRASE = {
    BlameBasis.PROBE: "the only campaign at that rate",
    BlameBasis.TIE_BREAK: "one of several campaigns at that rate, ordered by the free prior",
    BlameBasis.NO_FLIP: "nothing flipped, so the ordering here is the free prior's",
    BlameBasis.UNMEASURED: "no trial was bought",
}

# Flip rates are ratios of small integers, so equal rates land on the same float.
# Rounding is cheap insurance against a rate that arrives from somewhere else.
_RATE_PLACES = 12


def blame_bases(campaigns: Mapping[str, ProbeCampaign]) -> dict[str, BlameBasis]:
    """What each campaign settled, which is less than what it measured.

    A campaign that flipped alone at its rate is the reason its component sits
    where it does. A campaign that shares its rate with another is not: the two
    are one measurement, and whatever orders them is not the probe. Zero flips is
    kept apart from a tie at a positive rate because the two mean opposite
    things, one that nothing reproduced the failure and one that several things
    did.
    """
    rates = [round(c.flip_rate, _RATE_PLACES) for c in campaigns.values()]
    out: dict[str, BlameBasis] = {}
    for cid, camp in campaigns.items():
        rate = round(camp.flip_rate, _RATE_PLACES)
        if rate <= 0.0:
            out[cid] = BlameBasis.NO_FLIP
        elif rates.count(rate) > 1:
            out[cid] = BlameBasis.TIE_BREAK
        else:
            out[cid] = BlameBasis.PROBE
    return out


@dataclass(frozen=True)
class EngineWeights:
    """How much each free signal counts while deciding what to measure.

    `unmeasured_ceiling` splits the score scale into two bands that do not
    overlap. A guess lands in [0, ceiling] and a measurement lands in
    [ceiling, 1], so no prior outranks any flip rate, including a flip rate of
    zero: the probe looked and found nothing, and that is worth more than a
    signal that never looked. The ordering inside each band is preserved.

    The bands meet at `ceiling` itself, where a prior of exactly 1.0 sits level
    with a flip rate of exactly 0.0. `_fuse` sorts measured before unmeasured
    ahead of the score, so that one point goes to the measurement.

    It used to be a multiplier on the guesses alone, which held only against flip
    rates above the ceiling: with the defaults below, a prior of 0.95 scored 0.475
    and a measured 1/3 scored 0.333, and the guess won.
    """

    structural: float = 0.4
    reflective: float = 0.6
    absent: float = 0.5
    unmeasured_ceiling: float = 0.5

    def __post_init__(self) -> None:
        if self.structural <= 0.0 or self.reflective <= 0.0:
            raise ValueError("weights must be positive")
        if not 0.0 < self.unmeasured_ceiling < 1.0:
            raise ValueError("unmeasured_ceiling must be in (0, 1)")

    def measured_score(self, flip_rate: float) -> float:
        return self.unmeasured_ceiling + flip_rate * (1.0 - self.unmeasured_ceiling)

    def guessed_score(self, prior: float) -> float:
        return prior * self.unmeasured_ceiling


class AttributionReport(BaseModel):
    """One cluster's answer, including what it cost and which probe produced it.

    `cleared` and `exonerated` are not the same list. Cleared is every component
    whose campaign ended in a clearance. Exonerated is the spec's narrower one,
    the components the diagnoser blamed and the probe then took back, which is
    the pair that labels a negative for the ranker. Exonerated is always a subset
    of cleared, and with no diagnoser in the loop it is empty.

    What a clearance means depends on the strategy, and under `DamageProbe` it is
    weaker than innocence: ablating a component did not reproduce this failure,
    which does not rule out that some subtler damage to it did.
    """

    model_config = ConfigDict(extra="forbid")

    cluster_id: str
    method: AttributionMethod
    probe_strategy: str = ""
    oracle_probe: bool = False
    attributions: list[Attribution] = Field(default_factory=list)
    exonerated: list[str] = Field(default_factory=list)
    cleared: list[str] = Field(default_factory=list)
    gradients: list[Gradient] = Field(default_factory=list)
    ruled_out: list[str] = Field(default_factory=list)
    absent: list[str] = Field(default_factory=list)
    campaigns: list[ProbeCampaign] = Field(default_factory=list)
    rollouts_spent: float = 0.0

    @property
    def top(self) -> Attribution | None:
        return self.attributions[0] if self.attributions else None

    @property
    def blame_basis(self) -> BlameBasis | None:
        """What put the top suspect on top. `None` when there is no suspect at all."""
        top = self.top
        return top.evidence.basis if top is not None else None


@runtime_checkable
class ProbeStrategy(Protocol):
    """Which world a probe damages, what it does to it, and what a flip means.

    `oracle` is the honesty flag. A strategy that needs a component's pristine
    text to run is measuring against the answer key, so it is an upper bound on
    what the engine could do and not a result the engine earned. It is carried on
    every report so a caller cannot lose track of which one produced a number.
    """

    @property
    def name(self) -> str: ...

    @property
    def oracle(self) -> bool: ...

    @property
    def primes_baselines(self) -> bool: ...

    def prober_for(self, prober: CounterfactualProber) -> CounterfactualProber: ...

    def intervention(self, component_id: str) -> Intervention: ...

    def objective(self, slices: Sequence[TraceSlice]) -> ProbeObjective: ...


@dataclass(frozen=True)
class DamageProbe:
    """Ablate the candidate on the reference harness and see whether that alone
    reproduces the step this cluster failed at.

    Ablating a candidate in the harness as given cannot flip a task that already
    fails, so the baseline has to be the harness where the task still passes. And
    pass/fail is too coarse there, because damaging almost any component fails
    almost any task; the span the failure was localized to is the question
    actually being asked.

    Where it is wrong, and it is: deleting a component is coarser than the damage
    that was injected, so a component whose subtle fault ablation cannot
    reproduce loses to whichever component's ablation can. That is a real answer
    to a real question and it is sometimes the wrong component.
    """

    @property
    def name(self) -> str:
        return "damage"

    @property
    def oracle(self) -> bool:
        return False

    @property
    def primes_baselines(self) -> bool:
        return False

    def prober_for(self, prober: CounterfactualProber) -> CounterfactualProber:
        return prober.against(reference_harness(prober.harness))

    def intervention(self, component_id: str) -> Intervention:
        return Intervention(component_id=component_id, kind="ablate")

    def objective(self, slices: Sequence[TraceSlice]) -> ProbeObjective:
        return SpanOutcome({sl.task_id: sl.focus_span_id for sl in slices})


@dataclass(frozen=True)
class RestoreProbe:
    """Repair the candidate in the harness as given and see whether the task passes.

    Legitimate in a training loop, where the previous version of the component
    genuinely exists and "put it back" is a real thing to try. It is still an
    oracle for a fault campaign, because the campaign built the damage by
    replacing that same text, so restoring the damaged component reconstructs the
    harness that was known to work. Report it as a ceiling, never as the result.
    """

    @property
    def name(self) -> str:
        return "restore"

    @property
    def oracle(self) -> bool:
        return True

    @property
    def primes_baselines(self) -> bool:
        return True

    def prober_for(self, prober: CounterfactualProber) -> CounterfactualProber:
        return prober

    def intervention(self, component_id: str) -> Intervention:
        return Intervention(component_id=component_id, kind="restore")

    def objective(self, slices: Sequence[TraceSlice]) -> ProbeObjective:
        return TaskOutcome()


class AttributionEngine:
    """Structural prior, then one diagnoser call, then probes, in that order."""

    def __init__(
        self,
        structural: StructuralAttributor | None = None,
        ranker: ReflectiveRanker | None = None,
        prober: CounterfactualProber | None = None,
        *,
        top_k: int = 4,
        weights: EngineWeights | None = None,
        strategy: ProbeStrategy | None = None,
        max_waves: int = 3,
    ) -> None:
        self.structural = structural or StructuralAttributor()
        self.ranker = ranker
        self.prober = prober
        self.top_k = top_k
        self.weights = weights or EngineWeights()
        self.strategy: ProbeStrategy = strategy or DamageProbe()
        self.max_waves = max(1, max_waves)

    async def attribute(
        self,
        cluster: FailureCluster,
        traces: Sequence[Trace],
        *,
        verdicts: Mapping[str, Verdict] | None = None,
        universe: Mapping[str, ComponentKind] | None = None,
    ) -> AttributionReport:
        slices = self._slices(cluster, traces, verdicts)
        structural_attrs = self.structural.rank(cluster.id, slices)
        struct_score = {a.component_id: a.score for a in structural_attrs}
        struct_bytes = {a.component_id: a.evidence.provenance_bytes for a in structural_attrs}
        siblings = self.structural.sibling_components(slices)
        absent = self.structural.absent(slices, universe) if universe else []
        ruled_out = self.structural.ruled_out(slices, universe or {})

        candidates = sorted(set(struct_score) | set(absent))
        reflective_attrs: list[Attribution] = []
        if self.ranker is not None and candidates:
            reflective_attrs = await self.ranker.rank(
                cluster, slices, candidates, absent=absent, sibling_components=siblings
            )
        confidence = {a.component_id: a.score for a in reflective_attrs}
        rationale = {a.component_id: a.evidence.rationale for a in reflective_attrs}

        prior = self._priors(candidates, struct_score, confidence, absent)
        prober = self.strategy.prober_for(self.prober) if self.prober is not None else None
        if prober is not None and self.strategy.primes_baselines:
            await self._prime(prober, traces, verdicts)
        campaigns = await self._probe(prober, cluster, slices, prior)
        campaigns = await self._settle_ties(prober, cluster, slices, campaigns)
        measured = {c.intervention.component_id: c for c in campaigns}

        attributions = self._fuse(
            cluster, candidates, prior, struct_bytes, confidence, rationale, siblings, measured
        )
        cleared = sorted(
            cid for cid, camp in measured.items() if camp.decision == StopReason.CLEARED
        )
        # The spec's exonerated list is the diagnoser's blame that the probe took
        # back, because that is the pair that labels a negative for the ranker.
        # Everything the probe cleared is on `cleared`, whoever named it.
        exonerated = [cid for cid in cleared if cid in confidence]
        gradients = self._gradients(cluster, attributions, measured, exonerated)

        method = AttributionMethod.STRUCTURAL
        if self.ranker is not None:
            method = AttributionMethod.REFLECTIVE
        if campaigns:
            method = AttributionMethod.CAUSAL

        spent = 0.0
        if prober is not None:
            spent = prober.rollouts_spent + prober.baselines.rollouts_spent

        return AttributionReport(
            cluster_id=cluster.id,
            method=method,
            probe_strategy=self.strategy.name if prober is not None else "",
            oracle_probe=self.strategy.oracle if prober is not None else False,
            attributions=attributions,
            exonerated=exonerated,
            cleared=cleared,
            gradients=gradients,
            ruled_out=ruled_out,
            absent=absent,
            campaigns=campaigns,
            rollouts_spent=spent,
        )

    # -- stages ------------------------------------------------------------

    def _slices(
        self,
        cluster: FailureCluster,
        traces: Sequence[Trace],
        verdicts: Mapping[str, Verdict] | None,
    ) -> list[TraceSlice]:
        out: list[TraceSlice] = []
        for trace in traces:
            verdict = (verdicts or {}).get(trace.trace_id)
            failing = (
                [c.name for c in verdict.failing_checks()]
                if verdict is not None
                else [cluster.signature.failing_check]
            )
            out.append(
                self.structural.slice_trace(
                    trace,
                    terminal_kind=cluster.signature.terminal_span_kind,
                    failing_checks=failing,
                )
            )
        return out

    async def _prime(
        self,
        prober: CounterfactualProber,
        traces: Sequence[Trace],
        verdicts: Mapping[str, Verdict] | None,
    ) -> None:
        """The rollouts that produced the cluster are already paid for. Reuse them.

        Only sound when the strategy probes the harness those traces came from,
        which is why the strategy decides and this method does not. A strategy
        that damages a reference harness has to pay for its own baselines.
        """
        store = prober.baselines
        for trace in traces:
            verdict = (verdicts or {}).get(trace.trace_id)
            if verdict is None:
                task = prober.suite.get(trace.task_id)
                verdict = await prober.env.verify(task, trace)
            store.prime(trace, verdict)

    def _priors(
        self,
        candidates: Sequence[str],
        struct_score: Mapping[str, float],
        confidence: Mapping[str, float],
        absent: Sequence[str],
    ) -> dict[str, float]:
        w = self.weights
        absent_set = set(absent)
        denom = w.structural + (w.reflective if self.ranker is not None else 0.0)
        prior: dict[str, float] = {}
        for cid in candidates:
            base = w.absent if cid in absent_set else struct_score.get(cid, 0.0)
            score = w.structural * base + w.reflective * confidence.get(cid, 0.0)
            prior[cid] = score / denom
        return prior

    async def _probe(
        self,
        prober: CounterfactualProber | None,
        cluster: FailureCluster,
        slices: Sequence[TraceSlice],
        prior: Mapping[str, float],
    ) -> list[ProbeCampaign]:
        """Probe down the prior in waves of top_k, stopping as soon as one wave lands.

        The prior says where to spend first, not who the suspects are. A wave that
        reproduces nothing has ruled its candidates out and left the question open,
        and continuing down the list is a better use of the next rollout than
        handing the prior's own ordering back as if it were a measurement. The
        budget is what actually stops this, which is the point of having one.
        """
        if prober is None or not prior:
            return []
        ordered = sorted(prior.items(), key=lambda kv: (-kv[1], kv[0]))
        task_ids = sorted(set(cluster.task_ids))
        objective = self.strategy.objective(slices)
        campaigns: list[ProbeCampaign] = []
        for wave in range(self.max_waves):
            batch = ordered[wave * self.top_k : (wave + 1) * self.top_k]
            if not batch:
                break
            bought = await prober.probe_many(
                [self.strategy.intervention(cid) for cid, _ in batch],
                task_ids,
                objective=objective,
            )
            campaigns.extend(bought)
            if len(bought) < len(batch) or any(c.flip_rate > 0.0 for c in bought):
                break
        return campaigns

    async def _settle_ties(
        self,
        prober: CounterfactualProber | None,
        cluster: FailureCluster,
        slices: Sequence[TraceSlice],
        campaigns: Sequence[ProbeCampaign],
    ) -> list[ProbeCampaign]:
        """Buy the seed rounds the early stop skipped, when the top rate is a tie.

        A campaign that reaches CAUSAL stops looking, so two candidates can end on
        the same flip rate because both stopped at the same round rather than
        because they are the same size. Those are the ties worth spending on, and
        they are the only ones this can do anything about: where every tied
        campaign already ran every seed the environment offers, there is no more
        evidence to buy and the tie is recorded as a tie.

        Re-running is from scratch rather than from where the campaign stopped,
        because a ProbeCampaign carries its results and not its stopping state.
        The extra rollouts are charged to the prober like any others.
        """
        if prober is None or len(campaigns) < 2:
            return list(campaigns)
        top = max(c.flip_rate for c in campaigns)
        tied = [c for c in campaigns if c.flip_rate == top]
        if top <= 0.0 or len(tied) < 2:
            return list(campaigns)
        stale = [c for c in tied if c.n_seeds < len(prober.seeds)]
        if not stale:
            return list(campaigns)
        rebought = await prober.probe_many(
            [c.intervention for c in stale],
            sorted(set(cluster.task_ids)),
            objective=self.strategy.objective(slices),
            exhaustive=True,
        )
        replaced = {c.intervention.component_id: c for c in rebought}
        return [replaced.get(c.intervention.component_id, c) for c in campaigns]

    def _fuse(
        self,
        cluster: FailureCluster,
        candidates: Sequence[str],
        prior: Mapping[str, float],
        struct_bytes: Mapping[str, int],
        confidence: Mapping[str, float],
        rationale: Mapping[str, str],
        siblings: Sequence[str],
        measured: Mapping[str, ProbeCampaign],
    ) -> list[Attribution]:
        bases = blame_bases(measured)
        rows: list[tuple[int, float, float, str, AttributionEvidence]] = []
        for cid in set(candidates) | set(measured):
            camp = measured.get(cid)
            if camp is not None:
                # Components that flipped at the same rate are the same measurement,
                # and the free signals still order them, because something has to.
                # The difference from before is that the row says so: its basis is
                # TIE_BREAK, so a caller can score the blames the probe decided
                # separately from the blames the prior decided.
                basis = bases[cid]
                evidence = AttributionEvidence(
                    method=AttributionMethod.CAUSAL,
                    basis=basis,
                    provenance_bytes=struct_bytes.get(cid, 0),
                    sibling_components=list(siblings),
                    rationale=(
                        f"{camp.decision.value} at flip rate {camp.flip_rate:.2f} over "
                        f"{camp.n_trials} trials of {camp.intervention.kind} "
                        f"scored on {camp.objective}, {_BASIS_PHRASE[basis]}"
                    ),
                    confidence=confidence.get(cid),
                    flip_rate=camp.flip_rate,
                    ci_low=camp.ci_low,
                    ci_high=camp.ci_high,
                    n_probes=camp.n_trials,
                    n_seeds=camp.n_seeds,
                )
                score = self.weights.measured_score(camp.flip_rate)
                rows.append((0, score, prior.get(cid, 0.0), cid, evidence))
                continue
            method = (
                AttributionMethod.REFLECTIVE if cid in confidence else AttributionMethod.STRUCTURAL
            )
            evidence = AttributionEvidence(
                method=method,
                basis=BlameBasis.UNMEASURED,
                provenance_bytes=struct_bytes.get(cid, 0),
                sibling_components=list(siblings),
                rationale=rationale.get(cid, ""),
                confidence=confidence.get(cid),
            )
            score = self.weights.guessed_score(prior.get(cid, 0.0))
            rows.append((1, score, prior.get(cid, 0.0), cid, evidence))

        # Measured before unmeasured ahead of the score, so the one point where the
        # two bands touch resolves to the measurement rather than to the guess.
        rows.sort(key=lambda r: (r[0], -r[1], -r[2], r[3]))
        return [
            Attribution(
                cluster_id=cluster.id, component_id=cid, score=score, rank=i, evidence=evidence
            )
            for i, (_, score, _, cid, evidence) in enumerate(rows, start=1)
        ]

    def _gradients(
        self,
        cluster: FailureCluster,
        attributions: Sequence[Attribution],
        measured: Mapping[str, ProbeCampaign],
        exonerated: Sequence[str],
    ) -> list[Gradient]:
        """Only measured components, only where the campaign returned a causal verdict.

        The support that has to clear the gate is the tasks that actually flipped,
        not the tasks the cluster happens to contain, so the cluster is narrowed to
        those before it is gated. Construction goes through `emit_gradient`, which
        reads the support off the gated cluster and gives the caller no way to
        supply its own.
        """
        out: list[Gradient] = []
        by_id = {a.component_id: a for a in attributions}
        for cid, camp in sorted(measured.items()):
            if camp.decision != StopReason.CAUSAL:
                continue
            flipped = sorted(set(camp.flipped_task_ids))
            narrowed = cluster.model_copy(update={"task_ids": flipped})
            admitted = consensus_gate([narrowed]).admitted
            if not admitted:
                continue
            out.append(
                emit_gradient(
                    admitted[0],
                    component_id=cid,
                    credit=camp.flip_rate,
                    ci_low=camp.ci_low,
                    ci_high=camp.ci_high,
                    evidence=by_id[cid].evidence,
                    exonerated=exonerated,
                )
            )
        out.sort(key=lambda g: (-g.credit, g.component_id))
        return out
