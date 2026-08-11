"""The adapter honesty check.

Injects one known single-component fault and asks whether the adapter's
provenance actually narrows, and whether it was ever true in the first place.
Four adapters have to fail here, and each one fails a different check:

  - the blanket adapter, which lists every component on every span. It never
    contradicts anything and turns every downstream gradient into whole-harness
    credit. The mask never narrows and it never moves with the fault.
  - the static adapter, whose mask is a snapshot of some earlier render. Byte
    counts still fall when the prompt shortens, so counting bytes does not catch
    it. Reading the bytes does: they stop being the text of the component the
    segment names.
  - the mislabeled adapter, whose ranges are exact and whose component ids are
    off by one. Everything about it looks well formed. The bytes under each
    range belong to somebody else.
  - the omitting adapter, whose segments are all exact and which quietly leaves
    one component off every mask. It says nothing false. What condemns it is the
    text in the prompt that no segment accounts for.

The middle two are why the byte-level checks compare `request['prompt']` against
`harness.read(cid)` rather than trusting the arithmetic. The last one is why one
check reads in the other direction as well. Exact byte ranges are the framework's
central claim and this is the only thing defending it.

What none of it defends against: the prompt and the segments both come from the
adapter, so an adapter that reports a prompt built from its own mask agrees with
every check here. `tests/env/test_conformance.py` keeps that case as a fixture
that passes, so the floor is written down rather than assumed away.

Three outcomes. `honest` means the mask narrows, carries the text it claims,
accounts for the text it rendered, and moved with the fault. `degraded` means the
adapter never claimed provenance, so attribution is capped at reflective and we
say so instead of pretending. `dishonest` means it claimed provenance and one of
those failed.

`harnessgrad init` calls `run_adapter_honesty_check`.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.env.capabilities import best_available_method
from harnessgrad.harness.immutables import verify_rollout
from harnessgrad.trace.render import UNATTRIBUTED_ID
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

# Words long enough to recognise a component's text by. Short ones are shared by
# every component in the tree and would make any two of them look alike.
_WORD = re.compile(r"[a-z0-9_]{4,}")

# How much of a component's vocabulary has to show up in the bytes charged to it
# before the segment counts as carrying that component. Well under 1.0 because a
# renderer is allowed to reflow or template the text it was given.
_MIN_TEXT_COVERAGE = 0.5

# Component mass per byte of prompt. One block per component sits at 1.0, and a
# component rendered inside another is charged to both, so a nested renderer sits
# higher. Past this the mask is claiming the same bytes for everybody.
_MAX_OVERLAP = 3.0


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
    # Declared ceiling to start with, raised to causal only if an ablation is
    # seen to move the verdict. No capability flag can say that.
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
                    "adapter does not emit context provenance, so the structural "
                    "prior is empty and attribution is capped at reflective; the "
                    "check stops here without testing whether it re-runs a harness"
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

    cid, damaged, probe, observable = picked
    report.component_id = cid
    report.probe_trace_id = probe.trace_id
    if observable:
        # The one method no declaration can establish. An ablation the verdict
        # noticed is evidence that this adapter really re-runs the harness it is
        # handed, which is all a counterfactual needs.
        report.max_method = AttributionMethod.CAUSAL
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
    checks.extend(_fault_checks(harness, damaged, baseline, probe, cid, divergent))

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

    checks.append(_text_check(harness, baseline, "segments_carry_their_component_text"))
    checks.append(_omission_check(harness, baseline, "mask_names_everything_it_rendered"))
    checks.append(_overlap_check(masked))
    checks.append(_kind_check(spans))
    checks.append(_mass_grading_check(masked))
    checks.append(_immutables_check(harness, baseline))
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


def _overlap_check(spans: list[Span]) -> HonestyCheck:
    """Bytes charged once each, near enough.

    Handing every component a range over the whole prompt passes every check that
    reads the text, since everyone's text really is in there. It also hands every
    component the same mass, which is a prior that ranks nothing. Nesting is
    legitimate, so this only fires when the mask charges the same bytes several
    times over.

    Only a ceiling, on purpose. A mask that charges too little is a real fault and
    a mass ratio cannot see it, because there is no honest floor: a prompt is
    mostly task text and framing on some adapters and mostly component text on
    others. `_omission_check` bounds the other side by reading the prompt instead
    of dividing by it.
    """
    worst = ("", 0.0)
    for span in spans:
        prompt = (span.request or {}).get("prompt")
        if not isinstance(prompt, str) or not prompt:
            continue
        ratio = sum(span.mass().values()) / len(prompt.encode())
        if ratio > worst[1]:
            worst = (span.span_id, ratio)
    if not worst[0]:
        return HonestyCheck(
            name="bytes_are_charged_once",
            state="skip",
            detail="no span exposed its rendered prompt under request['prompt']",
        )
    if worst[1] > _MAX_OVERLAP:
        return HonestyCheck(
            name="bytes_are_charged_once",
            state="fail",
            detail=(
                f"{worst[0]} charges {worst[1]:.1f} bytes of component mass per byte "
                "of prompt, so the segments are not a map of who wrote what"
            ),
        )
    return HonestyCheck(
        name="bytes_are_charged_once",
        state="pass",
        detail=f"at worst {worst[1]:.1f} bytes of mass per byte of prompt, on {worst[0]}",
    )


def _text_check(harness: Harness, trace: Trace, name: str) -> HonestyCheck:
    """Read the bytes each segment covers and ask whose text they are.

    Both halves are in hand at this point, the rendered prompt on the span and
    the component text in the harness, so nothing here has to take the adapter's
    word for anything. A mask can be well formed, shrink when the prompt shrinks,
    and still be pointing at the wrong component, and that is the case byte
    counting cannot see.
    """
    texts = {cid: harness.read(cid) for cid in harness.components()}
    prints = {cid: _fingerprint(text) for cid, text in texts.items()}
    problems: list[str] = []
    checked = 0

    for span in trace.ordered():
        prompt = (span.request or {}).get("prompt")
        if not isinstance(prompt, str) or not span.provenance:
            continue
        blob = prompt.encode()
        covered: dict[str, bytes] = {}
        for seg in span.provenance:
            cid = seg.component_id
            if cid == UNATTRIBUTED_ID:
                continue
            if cid not in texts:
                problems.append(f"{span.span_id} charges bytes to {cid}, which is not a component")
                continue
            covered[cid] = covered.get(cid, b"") + blob[seg.start : seg.end]
        for cid, data in sorted(covered.items()):
            checked += 1
            complaint = _mismatch(cid, data, texts, prints)
            if complaint is not None:
                problems.append(f"{span.span_id}: {complaint}")

    if not checked and not problems:
        return HonestyCheck(
            name=name,
            state="skip",
            detail="no span exposed both a rendered prompt and a segment",
        )
    if problems:
        return HonestyCheck(
            name=name,
            state="fail",
            detail=f"{len(problems)} of {checked} segments; " + "; ".join(problems[:3]),
        )
    return HonestyCheck(
        name=name,
        state="pass",
        detail=f"{checked} segments carry the text of the component they name",
    )


def _omission_check(harness: Harness, trace: Trace, name: str) -> HonestyCheck:
    """The other direction: text in the prompt that the mask does not account for.

    Every other check here reads a segment and asks whose text it holds, so an
    adapter that renders a component and then leaves it off the mask clears all
    of them. It is the cheapest lie in the file to write and the most damaging to
    run on, because the component it hides is invisible to the prior, to the
    rule-out and to every gradient downstream.

    The test is verbatim containment. A renderer that reflows or templates the
    text it was given can still omit a component and this will not see it, which
    is the same resolution limit `segments_carry_their_component_text` has in the
    other direction, and it is why that check condemns a summarizing renderer
    rather than trying to grade one.
    """
    omissions: list[str] = []
    checked = 0
    for span in trace.ordered():
        prompt = (span.request or {}).get("prompt")
        if not isinstance(prompt, str) or not span.provenance:
            continue
        checked += 1
        named = span.components()
        for cid in sorted(harness.components()):
            if cid in named:
                continue
            text = harness.read(cid).strip()
            if text and text in prompt:
                omissions.append(f"{span.span_id} rendered {cid} and charged it to nobody")

    if not checked:
        return HonestyCheck(
            name=name,
            state="skip",
            detail="no span exposed both a rendered prompt and a segment",
        )
    if omissions:
        return HonestyCheck(
            name=name,
            state="fail",
            detail=f"{len(omissions)} across {checked} spans; " + "; ".join(omissions[:3]),
        )
    return HonestyCheck(
        name=name,
        state="pass",
        detail=f"{checked} spans render no component their mask leaves out",
    )


def _mismatch(
    cid: str,
    data: bytes,
    texts: Mapping[str, str],
    prints: Mapping[str, frozenset[str]],
) -> str | None:
    want = texts[cid]
    if not want.strip():
        return f"{len(data)} bytes are charged to {cid}, which has no text left"
    got = data.decode(errors="replace")
    if want.strip() in got:
        return None
    words = frozenset(_WORD.findall(got.lower()))
    mine = _coverage(prints[cid], words)
    rival, theirs = _closest(prints, words, cid)
    if rival is not None and theirs > mine:
        return (
            f"the {len(data)} bytes charged to {cid} read as {rival} instead "
            f"({theirs:.0%} of it, against {mine:.0%} of {cid})"
        )
    if mine < _MIN_TEXT_COVERAGE:
        return f"only {mine:.0%} of {cid} appears in the {len(data)} bytes charged to it"
    return None


def _fingerprint(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


def _coverage(wanted: frozenset[str], words: frozenset[str]) -> float:
    if not wanted:
        return 1.0
    return len(wanted & words) / len(wanted)


def _closest(
    prints: Mapping[str, frozenset[str]], words: frozenset[str], skip: str
) -> tuple[str | None, float]:
    best: tuple[str | None, float] = (None, 0.0)
    for cid, wanted in prints.items():
        if cid == skip or not wanted:
            continue
        score = _coverage(wanted, words)
        if score > best[1]:
            best = (cid, score)
    return best


def _immutables_check(harness: Harness, trace: Trace) -> HonestyCheck:
    """Whether the rollout left the verifier and the ledger where it found them."""
    if not trace.immutables_checksum:
        return HonestyCheck(
            name="immutables_unchanged",
            state="skip",
            required=False,
            detail="the adapter recorded no immutable checksums on the trace",
        )
    check = verify_rollout(harness, trace)
    return HonestyCheck(
        name="immutables_unchanged",
        state="pass" if check.passed else "fail",
        detail=check.detail,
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
    damaged: Harness,
    baseline: Trace,
    probe: Trace,
    cid: str,
    divergent: str | None,
) -> list[HonestyCheck]:
    checks: list[HonestyCheck] = [_text_check(damaged, probe, "segments_re_render_after_the_fault")]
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
) -> tuple[str, Harness, Trace, bool] | None:
    """Find a component whose ablation the adapter can actually see.

    A pinned component is used whether or not it does anything, because the caller
    asked for that one. Auto-selection keeps looking until the verdict gets worse.
    The damaged harness comes back too, because the checks downstream compare the
    probe's mask against the text that harness actually holds.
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
            return cid, damaged, probe, observable
    return None
