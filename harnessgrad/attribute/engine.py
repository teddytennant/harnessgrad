"""Fuses the three signals and emits what the loop is allowed to act on."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.attribute.probe import CounterfactualProber, ProbeCampaign
from harnessgrad.attribute.reflective import ReflectiveRanker
from harnessgrad.attribute.stats import StopReason
from harnessgrad.attribute.structural import StructuralAttributor
from harnessgrad.types import (
    MIN_CLUSTER_SUPPORT,
    Attribution,
    AttributionEvidence,
    AttributionMethod,
    ComponentKind,
    FailureCluster,
    Gradient,
    Intervention,
    Trace,
    TraceSlice,
    Verdict,
)

__all__ = ["AttributionEngine", "AttributionReport", "EngineWeights"]


@dataclass(frozen=True)
class EngineWeights:
    """How much each free signal counts while deciding what to measure.

    `unmeasured_ceiling` is the one that matters. Scores from the free signals are
    scaled into the bottom of the scale, so a guess cannot outrank a measured flip
    rate however confident the diagnoser was, and the ordering among the guesses
    still survives.
    """

    structural: float = 0.4
    reflective: float = 0.6
    absent: float = 0.5
    unmeasured_ceiling: float = 0.5

    def __post_init__(self) -> None:
        if self.structural <= 0.0 or self.reflective <= 0.0:
            raise ValueError("weights must be positive")
        if not 0.0 < self.unmeasured_ceiling <= 1.0:
            raise ValueError("unmeasured_ceiling must be in (0, 1]")


class AttributionReport(BaseModel):
    """One cluster's answer, including what it cost and which method produced it."""

    model_config = ConfigDict(extra="forbid")

    cluster_id: str
    method: AttributionMethod
    attributions: list[Attribution] = Field(default_factory=list)
    exonerated: list[str] = Field(default_factory=list)
    gradients: list[Gradient] = Field(default_factory=list)
    ruled_out: list[str] = Field(default_factory=list)
    absent: list[str] = Field(default_factory=list)
    campaigns: list[ProbeCampaign] = Field(default_factory=list)
    rollouts_spent: float = 0.0

    @property
    def top(self) -> Attribution | None:
        return self.attributions[0] if self.attributions else None


def _restore(component_id: str) -> Intervention:
    return Intervention(component_id=component_id, kind="restore")


class AttributionEngine:
    """Structural prior, then one diagnoser call, then probes, in that order.

    The default intervention is restore rather than ablate, because a cluster is
    a set of failures: ablating a component of a task that already fails cannot
    flip anything, and repair is the direction that carries signal. Pass
    `intervention_for` to probe by damage instead.
    """

    def __init__(
        self,
        structural: StructuralAttributor | None = None,
        ranker: ReflectiveRanker | None = None,
        prober: CounterfactualProber | None = None,
        *,
        top_k: int = 4,
        weights: EngineWeights | None = None,
        intervention_for: Callable[[str], Intervention] = _restore,
        prime_baselines: bool = True,
    ) -> None:
        self.structural = structural or StructuralAttributor()
        self.ranker = ranker
        self.prober = prober
        self.top_k = top_k
        self.weights = weights or EngineWeights()
        self.intervention_for = intervention_for
        self.prime_baselines = prime_baselines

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
        await self._prime(traces, verdicts)
        campaigns = await self._probe(cluster, prior)
        measured = {c.intervention.component_id: c for c in campaigns}

        attributions = self._fuse(
            cluster, candidates, prior, struct_bytes, confidence, rationale, siblings, measured
        )
        exonerated = sorted(
            cid for cid, camp in measured.items() if camp.decision == StopReason.CLEARED
        )
        gradients = self._gradients(cluster, attributions, measured, exonerated)

        method = AttributionMethod.STRUCTURAL
        if self.ranker is not None:
            method = AttributionMethod.REFLECTIVE
        if campaigns:
            method = AttributionMethod.CAUSAL

        spent = 0.0
        if self.prober is not None:
            spent = self.prober.rollouts_spent + self.prober.baselines.rollouts_spent

        return AttributionReport(
            cluster_id=cluster.id,
            method=method,
            attributions=attributions,
            exonerated=exonerated,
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

    async def _prime(self, traces: Sequence[Trace], verdicts: Mapping[str, Verdict] | None) -> None:
        """The rollouts that produced the cluster are already paid for. Reuse them.

        This assumes the traces came from the harness the prober holds, which is
        true of the round that produced the cluster and is the only case where
        priming is sound.
        """
        if self.prober is None or not self.prime_baselines:
            return
        store = self.prober.baselines
        for trace in traces:
            verdict = (verdicts or {}).get(trace.trace_id)
            if verdict is None:
                task = self.prober.suite.get(trace.task_id)
                verdict = await self.prober.env.verify(task, trace)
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
        self, cluster: FailureCluster, prior: Mapping[str, float]
    ) -> list[ProbeCampaign]:
        """Pick by prior, then run cheapest divergence first so a cut budget still answers."""
        if self.prober is None or not prior:
            return []
        selected = sorted(prior.items(), key=lambda kv: (-kv[1], kv[0]))[: self.top_k]
        interventions = [self.intervention_for(cid) for cid, _ in selected]
        task_ids = sorted(set(cluster.task_ids))
        return await self.prober.probe_many(interventions, task_ids)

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
        rows: list[tuple[float, int, str, AttributionEvidence]] = []
        for cid in set(candidates) | set(measured):
            camp = measured.get(cid)
            if camp is not None:
                score = camp.flip_rate
                evidence = AttributionEvidence(
                    method=AttributionMethod.CAUSAL,
                    provenance_bytes=struct_bytes.get(cid, 0),
                    sibling_components=list(siblings),
                    rationale=(
                        f"{camp.decision.value} after {camp.n_trials} trials on "
                        f"{camp.intervention.kind}"
                    ),
                    confidence=confidence.get(cid),
                    flip_rate=camp.flip_rate,
                    ci_low=camp.ci_low,
                    ci_high=camp.ci_high,
                    n_probes=len(camp.results),
                    n_seeds=camp.n_seeds,
                )
                rows.append((score, 0, cid, evidence))
                continue
            method = (
                AttributionMethod.REFLECTIVE if cid in confidence else AttributionMethod.STRUCTURAL
            )
            evidence = AttributionEvidence(
                method=method,
                provenance_bytes=struct_bytes.get(cid, 0),
                sibling_components=list(siblings),
                rationale=rationale.get(cid, ""),
                confidence=confidence.get(cid),
            )
            scaled = prior.get(cid, 0.0) * self.weights.unmeasured_ceiling
            rows.append((scaled, 1, cid, evidence))

        rows.sort(key=lambda r: (-r[0], r[1], r[2]))
        return [
            Attribution(
                cluster_id=cluster.id, component_id=cid, score=score, rank=i, evidence=evidence
            )
            for i, (score, _, cid, evidence) in enumerate(rows, start=1)
        ]

    def _gradients(
        self,
        cluster: FailureCluster,
        attributions: Sequence[Attribution],
        measured: Mapping[str, ProbeCampaign],
        exonerated: Sequence[str],
    ) -> list[Gradient]:
        """Only measured components, only where the interval clears zero and support holds."""
        out: list[Gradient] = []
        by_id = {a.component_id: a for a in attributions}
        for cid, camp in sorted(measured.items()):
            if camp.decision != StopReason.CAUSAL:
                continue
            support = sorted(set(camp.flipped_task_ids))
            if len(support) < MIN_CLUSTER_SUPPORT:
                continue
            out.append(
                Gradient(
                    cluster_id=cluster.id,
                    code=cluster.code,
                    component_id=cid,
                    credit=camp.flip_rate,
                    ci_low=camp.ci_low,
                    ci_high=camp.ci_high,
                    support=support,
                    evidence=by_id[cid].evidence,
                    exonerated=list(exonerated),
                )
            )
        out.sort(key=lambda g: (-g.credit, g.component_id))
        return out
