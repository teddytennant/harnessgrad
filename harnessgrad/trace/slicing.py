"""Cutting a trace down to what the diagnoser is allowed to see.

Sibling conditioning is the whole point of `include_siblings`. TextGrad-style
backprop passes only the downstream error back up the chain, and its effective
update rate collapses from 36% to 5% as chains deepen; semantic backprop's fix is
to also show the predecessors that were pinned at their current values while the
failing span was produced, so blame lands on the component that differed rather
than on whatever sat closest to the error.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from harnessgrad.trace.mass import rank_trace_by_mass
from harnessgrad.trace.render import UNATTRIBUTED_ID
from harnessgrad.types import Check, Span, Trace, TraceSlice, Verdict

__all__ = [
    "SpanLocator",
    "default_locator",
    "slice_to",
    "slice_to_span",
    "slice_to_verdict",
    "unattributed_bytes",
]

# Given a trace and a failing check, which span was the check about.
SpanLocator = Callable[[Trace, Check], str | None]


def default_locator(trace: Trace, check: Check) -> str | None:
    """Best effort, in three documented steps, and overridable for a reason.

    1. A span id quoted verbatim in the check name or detail wins. Environments
       that can name the span should do this. The match has to be delimited, or a
       short span id matches inside an unrelated word and points at the wrong span.
    2. Otherwise the earliest span reporting `metrics["satisfied"] == 0`, which is
       the decisive error in Who&When's sense rather than the last thing to break.
    3. Otherwise the last span, so a check with no positional information still
       yields a slice instead of an exception.
    """
    haystack = f"{check.name}\n{check.detail}"
    quoted = [s for s in trace.ordered() if s.span_id and _quoted(s.span_id, haystack)]
    if quoted:
        return quoted[-1].span_id
    for span in trace.ordered():
        if span.metrics.get("satisfied", 1.0) == 0.0:
            return span.span_id
    ordered = trace.ordered()
    return ordered[-1].span_id if ordered else None


def slice_to_span(
    trace: Trace,
    focus_span_id: str,
    *,
    failing_checks: Sequence[str] = (),
    include_siblings: bool = True,
) -> TraceSlice:
    """Causal path root to focus, plus the siblings that preceded each step on it.

    A sibling comes in with its subtree. In an agent trace the child tool call is
    what actually put bytes into the shared context, so a sibling cut off at its
    own span is a predecessor with its evidence removed.

    Only spans earlier than the step they hang off are included. A span that ran
    after the failing call did not co-produce it, and putting it in front of the
    diagnoser invites blame to flow backwards in time.

    `mass` counts unattributed bytes so the totals stay honest, `components` does
    not, because the framing is not something an editor can be asked to fix.
    """
    path = trace.causal_path(focus_span_id)
    included: dict[str, Span] = {s.span_id: s for s in path}
    if include_siblings:
        for span in path:
            for sib in trace.siblings(span.span_id):
                if sib.t >= span.t:
                    continue
                for descendant in _subtree(trace, sib.span_id):
                    if descendant.t < span.t:
                        included[descendant.span_id] = descendant

    spans = sorted(included.values(), key=lambda s: s.t)
    mass = _summed_mass(spans)
    ranked = rank_trace_by_mass(trace, included.keys())
    return TraceSlice(
        trace_id=trace.trace_id,
        task_id=trace.task_id,
        focus_span_id=focus_span_id,
        spans=spans,
        components=[r.component_id for r in ranked],
        mass=mass,
        failing_checks=list(failing_checks),
    )


def slice_to(
    trace: Trace,
    check: Check,
    *,
    include_siblings: bool = True,
    locate: SpanLocator = default_locator,
) -> TraceSlice:
    """Slice around whichever span the check was about. Raises if nothing locates."""
    focus = locate(trace, check)
    if focus is None:
        raise KeyError(f"could not locate a span for check {check.name!r}")
    return slice_to_span(
        trace,
        focus,
        failing_checks=[check.name],
        include_siblings=include_siblings,
    )


def slice_to_verdict(
    trace: Trace,
    verdict: Verdict,
    *,
    include_siblings: bool = True,
    locate: SpanLocator = default_locator,
) -> TraceSlice:
    """Slice a whole verdict, focused on its first failing check.

    Invariant violations are considered before task checks, since a safety failure
    is the one worth explaining even when a later step also broke. Every failing
    check name rides along, because the cluster signature is built from all of them.
    """
    failures = verdict.invariant_violations() + [
        c for c in verdict.failing_checks() if c.severity != "invariant"
    ]
    if not failures:
        raise ValueError("verdict has no failing checks to slice to")
    focus = None
    for check in failures:
        focus = locate(trace, check)
        if focus is not None:
            break
    if focus is None:
        raise KeyError("could not locate a span for any failing check")
    return slice_to_span(
        trace,
        focus,
        failing_checks=[c.name for c in failures],
        include_siblings=include_siblings,
    )


def _subtree(trace: Trace, root_id: str) -> list[Span]:
    out: list[Span] = [trace.span(root_id)]
    queue = [root_id]
    seen = {root_id}
    while queue:
        for child in trace.children(queue.pop()):
            if child.span_id in seen:
                continue
            seen.add(child.span_id)
            out.append(child)
            queue.append(child.span_id)
    return out


def _idchar(ch: str) -> bool:
    return ch.isalnum() or ch in "_-:."


def _quoted(needle: str, haystack: str) -> bool:
    """Substring match with identifier boundaries on both sides."""
    idx = haystack.find(needle)
    while idx != -1:
        before = haystack[idx - 1] if idx else " "
        tail = idx + len(needle)
        after = haystack[tail] if tail < len(haystack) else " "
        if not _idchar(before) and not _idchar(after):
            return True
        idx = haystack.find(needle, idx + 1)
    return False


def _summed_mass(spans: Sequence[Span]) -> dict[str, int]:
    total: dict[str, int] = {}
    for span in spans:
        for cid, n in span.mass().items():
            total[cid] = total.get(cid, 0) + n
    return total


def unattributed_bytes(slice_: TraceSlice) -> int:
    """How much of the sliced context nobody owns. A large number means a bad renderer."""
    return slice_.mass.get(UNATTRIBUTED_ID, 0)
