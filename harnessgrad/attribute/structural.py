"""Step 1 of the gradient: free, and exact in exactly one direction."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from harnessgrad.trace.render import UNATTRIBUTED_ID
from harnessgrad.trace.slicing import slice_to_span
from harnessgrad.types import (
    Attribution,
    AttributionEvidence,
    AttributionMethod,
    ComponentKind,
    SpanKind,
    Trace,
    TraceSlice,
)

__all__ = ["StructuralAttributor", "focus_span_id"]

# Convention a provenance-emitting environment uses to mark a span that did not
# do its job. Absence of the key is treated as "no opinion", never as failure.
SATISFIED_METRIC = "satisfied"


def focus_span_id(trace: Trace, kind: SpanKind | None = None) -> str:
    """The span a failing check should be blamed on.

    Earliest unsatisfied span of the wanted kind, because the first thing that
    went wrong is the thing to probe; later spans are usually its consequences.
    Falls back to the last span of that kind when no span reports a metric.
    """
    pool = [s for s in trace.ordered() if kind is None or s.kind == kind]
    if not pool:
        pool = trace.ordered()
    if not pool:
        raise ValueError(f"trace {trace.trace_id} has no spans")
    for span in pool:
        if span.metrics.get(SATISFIED_METRIC, 1.0) <= 0.0:
            return span.span_id
    return pool[-1].span_id


@dataclass(frozen=True)
class StructuralAttributor:
    """Ranks components by the bytes they put into the spans that led to a failure.

    The guarantee runs one way only, and it is narrower than one way. A component
    that contributed zero bytes to every span on the causal path did not write any
    of what those spans read. The converse is not true: bytes are eligibility, not
    guilt, and the biggest block of text is usually the system prompt.

    Three caveats that matter in practice. The rule-out is only as good as the
    renderer, so it holds only where EnvCapabilities.emits_provenance is set. It
    says nothing about faults of omission: a deleted component contributes no
    bytes either, which is why `absent` exists and why mass alone is a prior and
    not an answer.

    The third is not hypothetical and it is measured. A component can change what
    a span does without writing any of that span's prompt bytes, and a tool
    implementation is the plain case: it runs, its result lands in a later span,
    and it renders nothing. `report attribution` scores exactly this, and on the
    mock the zero-bytes rule-out excluded the damaged component in 10 of 241
    clusters, all 10 of them `tool_impl`. So the direction SPEC section 5 calls
    exact is exact only over components whose whole effect is the text they
    contribute. Everywhere else it is an assumption, and `ruled_out` reports it
    as one.
    """

    include_siblings: bool = True

    def slice_trace(
        self,
        trace: Trace,
        *,
        terminal_kind: SpanKind | None = None,
        failing_checks: Sequence[str] = (),
    ) -> TraceSlice:
        return self.slice_for(
            trace,
            focus_span_id(trace, terminal_kind),
            failing_checks=failing_checks,
        )

    def slice_for(
        self,
        trace: Trace,
        focus: str,
        *,
        failing_checks: Sequence[str] = (),
    ) -> TraceSlice:
        """The trace package's slice, with mass narrowed to the causal path.

        Span selection is `slice_to_span` and nothing here reimplements it, so
        the time ordering rule (a sibling that ran after the failing call did not
        co-produce it) holds for attribution too.

        Mass is the one thing that differs. Siblings are carried for the
        diagnoser, not for scoring: semantic backprop's correction is to show the
        co-producers pinned at their current values, and letting them accumulate
        mass would just blame whatever ran next.
        """
        sliced = slice_to_span(
            trace,
            focus,
            failing_checks=failing_checks,
            include_siblings=self.include_siblings,
        )
        mass: dict[str, int] = {}
        for span in trace.causal_path(focus):
            for cid, n in span.mass().items():
                mass[cid] = mass.get(cid, 0) + n
        return sliced.model_copy(update={"mass": mass})

    def mass(self, slices: Sequence[TraceSlice]) -> dict[str, int]:
        """Bytes per component on the causal path, framing excluded.

        The renderer's own scaffolding is real bytes and it belongs in the trace,
        but it is not a component: nothing owns it, no probe can intervene on it,
        and a harness asked to ablate it raises. Dropping it here rather than at
        each caller is what keeps it out of every ranking downstream.
        """
        total: dict[str, int] = {}
        for sl in slices:
            for cid, n in sl.mass.items():
                if cid == UNATTRIBUTED_ID:
                    continue
                total[cid] = total.get(cid, 0) + n
        return total

    def sibling_components(self, slices: Sequence[TraceSlice]) -> list[str]:
        """Components that only ever showed up on a sibling span, never on the path."""
        on_path = set(self.mass(slices))
        seen: set[str] = set()
        for sl in slices:
            seen.update(sl.components)
        seen.discard(UNATTRIBUTED_ID)
        return sorted(seen - on_path)

    def ruled_out(self, slices: Sequence[TraceSlice], universe: Iterable[str]) -> list[str]:
        """Components that wrote none of the bytes these spans read.

        Not the same as innocent, and the gap is measurable. A component that was
        deleted also contributes zero bytes, and so does one whose effect reaches
        the failure through a later span rather than through the prompt. On the
        mock that second case puts the damaged component on this list in 10 of 241
        clusters, every one of them a `tool_impl`. The report counts those as
        rule-out violations rather than assuming they cannot happen.
        """
        on_path = set(self.mass(slices))
        return sorted(cid for cid in universe if cid not in on_path)

    def absent(
        self, slices: Sequence[TraceSlice], universe: Mapping[str, ComponentKind]
    ) -> list[str]:
        """Components whose kind was in the room but which contributed nothing.

        Free hint for the one fault mass cannot see. If eight of nine tool
        descriptions rendered into the prompt and the ninth did not, the ninth is
        worth a probe even though it has no bytes to rank.
        """
        on_path = set(self.mass(slices))
        kinds_present = {universe[cid] for cid in on_path if cid in universe}
        return sorted(
            cid for cid, kind in universe.items() if kind in kinds_present and cid not in on_path
        )

    def rank(self, cluster_id: str, slices: Sequence[TraceSlice]) -> list[Attribution]:
        """Candidates ordered by provenance mass, scored against the heaviest one."""
        mass = self.mass(slices)
        if not mass:
            return []
        heaviest = max(mass.values())
        siblings = self.sibling_components(slices)
        n_spans = sum(len(sl.spans) for sl in slices)

        ordered = sorted(mass.items(), key=lambda kv: (-kv[1], kv[0]))
        out: list[Attribution] = []
        for i, (cid, n) in enumerate(ordered, start=1):
            out.append(
                Attribution(
                    cluster_id=cluster_id,
                    component_id=cid,
                    score=n / heaviest if heaviest else 0.0,
                    rank=i,
                    evidence=AttributionEvidence(
                        method=AttributionMethod.STRUCTURAL,
                        provenance_bytes=n,
                        sibling_components=siblings,
                        rationale=(
                            f"{n} bytes on the causal path across {n_spans} spans "
                            f"in {len(slices)} traces"
                        ),
                    ),
                )
            )
        return out
