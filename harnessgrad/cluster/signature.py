"""Turning one failed episode into a clusterable observation.

The signature is `(failing_check, terminal_span_kind, mask_signature)`. The
first two come from the verdict and the span the failure landed on, the third
from the components actually rendered into that span, so two failures only share
a signature if the same check broke at the same kind of step with the same set
of components in the room.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from harnessgrad.types import (
    Check,
    ClusterSignature,
    Span,
    SpanKind,
    Task,
    Trace,
    Verdict,
    mask_signature,
)

__all__ = [
    "FailureObservation",
    "TerminalSpanResolver",
    "default_terminal_span",
    "identity_check_name",
    "observe",
    "observe_all",
    "primary_failing_check",
    "signature_of",
    "strip_step_prefix",
]

# (trace, verdict) -> the span the failure landed on, or None if it cannot be told.
TerminalSpanResolver = Callable[[Trace, Verdict], "Span | None"]

_STEP_PREFIX = re.compile(r"^step\d+:")


def identity_check_name(name: str) -> str:
    return name


def strip_step_prefix(name: str) -> str:
    """Drop a leading `stepN:` from a check name.

    A verifier that numbers its checks by position emits a different name for
    the same failure at a different point in the plan, which splits one cluster
    into several and starves the consensus gate. Pass this as
    `check_name` when that is how the verifier behaves.
    """
    return _STEP_PREFIX.sub("", name)


def primary_failing_check(verdict: Verdict) -> Check | None:
    """The check the cluster is named after: the first failure in verdict order.

    Soft checks are ignored, they never define a failure. Order is the
    verifier's, on the assumption it emits checks in the order the episode ran.
    """
    for check in verdict.checks:
        if not check.passed and check.severity in ("invariant", "task"):
            return check
    return None


def _unsatisfied(span: Span) -> bool:
    if span.metrics.get("satisfied", 1.0) == 0.0:
        return True
    response = span.response or {}
    return bool(response.get("unmet"))


def default_terminal_span(trace: Trace, verdict: Verdict) -> Span | None:
    """Earliest span that reported an unmet requirement, else the last span.

    The fallback matters: an episode can complete every step and still fail an
    invariant at the boundary, and that failure belongs to the last span rather
    than to nothing.
    """
    ordered = trace.ordered()
    for span in ordered:
        if _unsatisfied(span):
            return span
    return ordered[-1] if ordered else None


def signature_of(
    trace: Trace,
    verdict: Verdict,
    *,
    terminal: TerminalSpanResolver = default_terminal_span,
    check_name: Callable[[str], str] = identity_check_name,
) -> ClusterSignature:
    """Signature for a failed episode. Passing a passing verdict is a ValueError."""
    check = primary_failing_check(verdict)
    if check is None:
        raise ValueError("a passing verdict has no failure signature")
    span = terminal(trace, verdict)
    kind: SpanKind = span.kind if span is not None else "env"
    components = span.components() if span is not None else set()
    return ClusterSignature(
        failing_check=check_name(check.name),
        terminal_span_kind=kind,
        mask_signature=mask_signature(components),
    )


@dataclass(frozen=True)
class FailureObservation:
    """One failed episode, reduced to what clustering and attribution need."""

    task_id: str
    trace_id: str
    domain: str
    signature: ClusterSignature
    feedback: str
    failing_checks: tuple[str, ...] = ()
    mass: Mapping[str, int] = field(default_factory=dict)
    terminal_span_id: str = ""


def observe(
    task: Task,
    trace: Trace,
    verdict: Verdict,
    *,
    terminal: TerminalSpanResolver = default_terminal_span,
    check_name: Callable[[str], str] = identity_check_name,
) -> FailureObservation | None:
    """None when the episode passed. Only failures cluster."""
    if verdict.passed:
        return None
    span = terminal(trace, verdict)
    signature = signature_of(trace, verdict, terminal=terminal, check_name=check_name)
    return FailureObservation(
        task_id=task.id,
        trace_id=trace.trace_id,
        domain=task.domain,
        signature=signature,
        feedback=verdict.feedback,
        failing_checks=tuple(c.name for c in verdict.failing_checks()),
        # Whole-trace mass, not just the terminal span: the structural prior
        # ranks components that were anywhere on the way in, not only at the end.
        mass=trace.mass(),
        terminal_span_id=span.span_id if span is not None else "",
    )


def observe_all(
    episodes: Iterable[tuple[Task, Trace, Verdict]],
    *,
    terminal: TerminalSpanResolver = default_terminal_span,
    check_name: Callable[[str], str] = identity_check_name,
) -> list[FailureObservation]:
    out: list[FailureObservation] = []
    for task, trace, verdict in episodes:
        seen = observe(task, trace, verdict, terminal=terminal, check_name=check_name)
        if seen is not None:
            out.append(seen)
    return out
