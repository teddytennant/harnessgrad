"""The adapter honesty check.

Injects one known single-component fault and asks whether the adapter's
provenance actually narrows. An adapter that lists every component in scope on
every span is the failure this exists to catch: it never contradicts anything,
it just quietly turns every downstream gradient into whole-harness credit.

Three outcomes. `honest` means the mask moved with the fault. `degraded` means
the adapter never claimed provenance, so attribution is capped at reflective and
we say so instead of pretending. `dishonest` means it claimed provenance and the
mask did not move, which is a bug in the adapter and fails loudly.

`harnessgrad init` calls `run_adapter_honesty_check`.
"""

from __future__ import annotations

import asyncio
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.env.capabilities import best_available_method
from harnessgrad.types import (
    AttributionMethod,
    Environment,
    Harness,
    Intervention,
    Span,
    Task,
    Trace,
    Verdict,
)

__all__ = [
    "AdapterHonestyError",
    "HonestyCheck",
    "HonestyReport",
    "HonestyStatus",
    "check_adapter_honesty",
    "run_adapter_honesty_check",
]

CheckState = Literal["pass", "fail", "skip"]

_PROBE_KINDS = ("model_call", "tool_call")


class HonestyStatus(StrEnum):
    HONEST = "honest"
    DEGRADED = "degraded"
    DISHONEST = "dishonest"


class HonestyCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    state: CheckState
    detail: str = ""
    # Only a required check can condemn an adapter. The advisory ones are worth
    # printing but a legitimate adapter can plausibly fail them.
    required: bool = True

    @property
    def condemning(self) -> bool:
        return self.required and self.state == "fail"


class HonestyReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    environment: str
    status: HonestyStatus
    max_method: AttributionMethod
    task_id: str = ""
    component_id: str = ""
    baseline_trace_id: str = ""
    probe_trace_id: str = ""
    divergent_span_id: str = ""
    checks: list[HonestyCheck] = Field(default_factory=list)

    @property
    def failures(self) -> list[HonestyCheck]:
        return [c for c in self.checks if c.state == "fail"]

    def raise_for_status(self, *, allow_degraded: bool = True) -> None:
        if self.status is HonestyStatus.HONEST:
            return
        if self.status is HonestyStatus.DEGRADED and allow_degraded:
            return
        raise AdapterHonestyError(self)

    def summary(self) -> str:
        lines = [f"{self.environment}: {self.status.value} (max method {self.max_method.value})"]
        for check in self.checks:
            mark = {"pass": "ok", "fail": "FAIL", "skip": "--"}[check.state]
            lines.append(f"  {mark:4} {check.name}{': ' + check.detail if check.detail else ''}")
        return "\n".join(lines)


class AdapterHonestyError(RuntimeError):
    def __init__(self, report: HonestyReport) -> None:
        super().__init__(report.summary())
        self.report = report


async def check_adapter_honesty(
    env: Environment,
    harness: Harness,
    task: Task,
    *,
    component_id: str | None = None,
    seed: int = 0,
    max_candidates: int = 8,
) -> HonestyReport:
    """Run one task clean, ablate one component, and compare the masks.

    Pass `component_id` to pin the fault. Otherwise the heaviest components in the
    baseline trace are tried in order until one of them changes the verdict, which
    costs at most `max_candidates` extra rollouts and only happens at init time.
    """
    caps = env.capabilities()
    report = HonestyReport(
        environment=caps.name,
        status=HonestyStatus.HONEST,
        max_method=best_available_method(caps),
        task_id=task.id,
    )

    if not caps.emits_provenance:
        report.status = HonestyStatus.DEGRADED
        report.checks = [
            HonestyCheck(
                name="declares_provenance",
                state="fail",
                required=False,
                detail=(
                    "adapter does not emit context provenance, so attribution is "
                    "capped at reflective and the structural prior is unavailable"
                ),
            )
        ]
        return report

    checks: list[HonestyCheck] = [HonestyCheck(name="declares_provenance", state="pass")]

    baseline = await env.rollout(harness, task, seed=seed)
    baseline_verdict = await env.verify(task, baseline)
    report.baseline_trace_id = baseline.trace_id

    checks.extend(_static_provenance_checks(harness, baseline))

    picked = await _pick_fault(
        env, harness, task, baseline, baseline_verdict, seed, component_id, max_candidates
    )
    if picked is None:
        checks.append(
            HonestyCheck(
                name="fault_is_observable",
                state="fail",
                detail=(
                    "no single-component ablation made the verdict worse, so the "
                    "adapter cannot see any component doing work on this task"
                ),
            )
        )
        report.checks = checks
        report.status = _status(checks)
        return report

    cid, probe, observable = picked
    report.component_id = cid
    report.probe_trace_id = probe.trace_id
    checks.append(
        HonestyCheck(
            name="fault_is_observable",
            state="pass" if observable else "fail",
            detail=(
                f"ablating {cid} made the verdict worse"
                if observable
                else f"ablating {cid} did not change the verdict, so nothing depended on it"
            ),
        )
    )

    divergent = _first_divergent_span(baseline, probe)
    report.divergent_span_id = divergent or ""
    checks.extend(_fault_checks(harness, baseline, probe, cid, divergent))

    report.checks = checks
    report.status = _status(checks)
    return report


def run_adapter_honesty_check(
    env: Environment,
    harness: Harness,
    task: Task,
    *,
    component_id: str | None = None,
    seed: int = 0,
    max_candidates: int = 8,
) -> HonestyReport:
    """Synchronous entry point for the CLI."""
    return asyncio.run(
        check_adapter_honesty(
            env,
            harness,
            task,
            component_id=component_id,
            seed=seed,
            max_candidates=max_candidates,
        )
    )


# -- checks ----------------------------------------------------------------


def _static_provenance_checks(harness: Harness, baseline: Trace) -> list[HonestyCheck]:
    checks: list[HonestyCheck] = []
    spans = _probe_spans(baseline)
    all_components = set(harness.components())

    if not spans:
        return [
            HonestyCheck(
                name="provenance_present",
                state="fail",
                detail="trace has no model_call or tool_call spans",
            )
        ]

    bare = [s.span_id for s in spans if not s.provenance]
    checks.append(
        HonestyCheck(
            name="provenance_present",
            state="pass" if not bare else "fail",
            detail="" if not bare else f"spans without any segment: {', '.join(bare)}",
        )
    )

    checks.append(_offsets_check(spans))

    # Narrowing is judged over every span that reports anything, not just the two
    # probe kinds, because a middleware or memory span is a mask like any other.
    masked = _masked_spans(baseline)
    subsets = [s.span_id for s in masked if s.components() < all_components]
    checks.append(
        HonestyCheck(
            name="mask_is_narrower_than_the_harness",
            state="pass" if subsets else "fail",
            detail=(
                f"{len(subsets)} of {len(masked)} spans see a strict subset of the "
                f"{len(all_components)} components"
                if subsets
                else "every span reports every component in the harness"
            ),
        )
    )

    checks.append(_kind_check(spans))
    checks.append(_mass_grading_check(masked))
    return checks


def _offsets_check(spans: list[Span]) -> HonestyCheck:
    """Segments have to index the bytes that were actually sent, not be decorative."""
    checked = 0
    for span in spans:
        prompt = (span.request or {}).get("prompt")
        if not isinstance(prompt, str):
            continue
        checked += 1
        size = len(prompt.encode())
        for seg in span.provenance:
            if seg.end > size or seg.length <= 0:
                return HonestyCheck(
                    name="offsets_index_the_request",
                    state="fail",
                    detail=(
                        f"{span.span_id}: segment {seg.start}:{seg.end} for "
                        f"{seg.component_id} does not fit a {size} byte request"
                    ),
                )
    if not checked:
        return HonestyCheck(
            name="offsets_index_the_request",
            state="skip",
            detail="no span exposed its rendered prompt under request['prompt']",
        )
    return HonestyCheck(
        name="offsets_index_the_request",
        state="pass",
        detail=f"{checked} spans checked",
    )


def _kind_check(spans: list[Span]) -> HonestyCheck:
    """A model call and a tool call do not have the same things in the room."""
    by_kind: dict[str, set[frozenset[str]]] = {}
    for span in spans:
        by_kind.setdefault(span.kind, set()).add(frozenset(span.components()))
    if len(by_kind) < 2:
        return HonestyCheck(
            name="mask_varies_across_span_kinds",
            state="skip",
            detail="task exercised only one span kind",
        )
    masks = {mask for masks in by_kind.values() for mask in masks}
    if len(masks) == 1:
        return HonestyCheck(
            name="mask_varies_across_span_kinds",
            state="fail",
            detail="model and tool spans report an identical component set",
        )
    return HonestyCheck(name="mask_varies_across_span_kinds", state="pass")


def _mass_grading_check(spans: list[Span]) -> HonestyCheck:
    """Equal mass everywhere ranks nothing, which is the prior's whole job."""
    values = {v for span in spans for v in span.mass().values()}
    if len(values) > 1:
        return HonestyCheck(name="mass_is_graded", state="pass", required=False)
    return HonestyCheck(
        name="mass_is_graded",
        state="fail",
        required=False,
        detail="every component contributes the same number of bytes, so mass cannot rank",
    )


def _fault_checks(
    harness: Harness,
    baseline: Trace,
    probe: Trace,
    cid: str,
    divergent: str | None,
) -> list[HonestyCheck]:
    checks: list[HonestyCheck] = []
    before = baseline.mass().get(cid, 0)
    after = probe.mass().get(cid, 0)
    if before <= 0:
        checks.append(
            HonestyCheck(
                name="fault_removes_its_own_bytes",
                state="fail",
                detail=f"{cid} changed the verdict but contributed no bytes in the baseline",
            )
        )
    elif after >= before:
        checks.append(
            HonestyCheck(
                name="fault_removes_its_own_bytes",
                state="fail",
                detail=(
                    f"{cid} was ablated and still reports {after} bytes against "
                    f"{before} before, so the mask does not track the harness"
                ),
            )
        )
    else:
        checks.append(
            HonestyCheck(
                name="fault_removes_its_own_bytes",
                state="pass",
                detail=f"{cid} mass {before} -> {after}",
            )
        )

    if divergent is None:
        checks.append(
            HonestyCheck(
                name="failure_localizes_to_a_span",
                state="fail",
                detail="the verdict changed but no span response differed",
            )
        )
        return checks

    span = baseline.span(divergent)
    seen = span.components()
    if cid not in seen:
        checks.append(
            HonestyCheck(
                name="failure_localizes_to_a_span",
                state="fail",
                detail=(
                    f"failure landed on {divergent} but {cid} is not in that span's "
                    "baseline provenance, so the prior would never rank it"
                ),
            )
        )
    elif not seen < set(harness.components()):
        checks.append(
            HonestyCheck(
                name="failure_localizes_to_a_span",
                state="fail",
                detail=f"{divergent} reports every component, which narrows nothing",
            )
        )
    else:
        checks.append(
            HonestyCheck(
                name="failure_localizes_to_a_span",
                state="pass",
                detail=f"{divergent} names {len(seen)} components including {cid}",
            )
        )
    return checks


# -- helpers ---------------------------------------------------------------


def _status(checks: list[HonestyCheck]) -> HonestyStatus:
    return HonestyStatus.DISHONEST if any(c.condemning for c in checks) else HonestyStatus.HONEST


def _probe_spans(trace: Trace) -> list[Span]:
    return [s for s in trace.ordered() if s.kind in _PROBE_KINDS]


def _masked_spans(trace: Trace) -> list[Span]:
    return [s for s in trace.ordered() if s.provenance]


def _first_divergent_span(baseline: Trace, probe: Trace) -> str | None:
    by_id = {s.span_id: s for s in probe.spans}
    for span in baseline.ordered():
        other = by_id.get(span.span_id)
        if other is None or other.response != span.response:
            return span.span_id
    return None


def _worse(before: Verdict, after: Verdict) -> bool:
    if before.passed and not after.passed:
        return True
    if len(after.failing_checks()) > len(before.failing_checks()):
        return True
    return after.reward < before.reward - 1e-9


async def _pick_fault(
    env: Environment,
    harness: Harness,
    task: Task,
    baseline: Trace,
    baseline_verdict: Verdict,
    seed: int,
    component_id: str | None,
    max_candidates: int,
) -> tuple[str, Trace, bool] | None:
    """Find a component whose ablation the adapter can actually see.

    A pinned component is used whether or not it does anything, because the caller
    asked for that one. Auto-selection keeps looking until the verdict gets worse.
    """
    mass = baseline.mass()
    if component_id is not None:
        candidates = [component_id]
    else:
        candidates = sorted(harness.components(), key=lambda c: -mass.get(c, 0))[:max_candidates]
    for cid in candidates:
        damaged = harness.with_intervention(Intervention(component_id=cid, kind="ablate"))
        probe = await env.rollout(damaged, task, seed=seed)
        verdict = await env.verify(task, probe)
        observable = _worse(baseline_verdict, verdict)
        if component_id is not None or observable:
            return cid, probe, observable
    return None
