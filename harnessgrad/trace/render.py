"""The provenance-emitting renderer.

The mask is only worth having if it is exact. A renderer that concatenates
component text and works out the offsets afterwards gets the one direction the
prior actually claims wrong: "this component contributed zero bytes" has to mean
it could not have caused this span. So offsets are recorded as the bytes are
appended, and `build` refuses to hand back a prompt whose segments do not tile
it. Bytes nobody claims are labeled `unattributed:render` rather than dropped,
because a silent gap reads downstream as a component with less mass than it had.

Offsets are byte offsets into the UTF-8 encoding, not character indices. Those
differ the moment a prompt contains a name with an accent in it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from harnessgrad.types import ContextSegment, Harness, Span, SpanKind

__all__ = [
    "UNATTRIBUTED_ID",
    "PromptBuilder",
    "ProvenanceError",
    "RenderedPrompt",
    "default_header",
    "render_components",
    "span_from_prompt",
]

# Owner of record for framing bytes: separators, chat scaffolding, anything the
# harness tree did not author. Not a ComponentKind, so it can never collide with
# a real component id.
UNATTRIBUTED_ID = "unattributed:render"


class ProvenanceError(RuntimeError):
    """The segments do not tile the prompt. Always a renderer bug, never data."""


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    nbytes: int
    segments: tuple[ContextSegment, ...]

    def verify(self) -> None:
        """Every byte owned by at least one segment, and no segment past the end."""
        end = 0
        for seg in sorted(self.segments, key=lambda s: (s.start, s.end)):
            if seg.start > end:
                raise ProvenanceError(f"bytes [{end}, {seg.start}) of the prompt have no owner")
            end = max(end, seg.end)
        if end != self.nbytes:
            raise ProvenanceError(f"segments cover {end} bytes, prompt is {self.nbytes}")

    def attributed(self) -> tuple[ContextSegment, ...]:
        return tuple(s for s in self.segments if s.component_id != UNATTRIBUTED_ID)

    def unattributed(self) -> tuple[ContextSegment, ...]:
        return tuple(s for s in self.segments if s.component_id == UNATTRIBUTED_ID)

    def provenance(self, *, include_unattributed: bool = True) -> list[ContextSegment]:
        """What goes on the span. Keep the unattributed runs unless you have a reason."""
        segs = self.segments if include_unattributed else self.attributed()
        return list(segs)

    def component_ids(self) -> tuple[str, ...]:
        return tuple(sorted({s.component_id for s in self.attributed()}))

    def mass(self, *, include_unattributed: bool = False) -> dict[str, int]:
        by_component: dict[str, list[tuple[int, int]]] = {}
        for seg in self.segments:
            if not include_unattributed and seg.component_id == UNATTRIBUTED_ID:
                continue
            by_component.setdefault(seg.component_id, []).append((seg.start, seg.end))
        return {cid: _union_length(r) for cid, r in by_component.items()}

    def bytes_of(self, segment: ContextSegment) -> bytes:
        return self.text.encode()[segment.start : segment.end]

    def text_of(self, segment: ContextSegment) -> str:
        """Decodes strictly. A segment that splits a character is a renderer bug."""
        return self.bytes_of(segment).decode()


def _union_length(ranges: Sequence[tuple[int, int]]) -> int:
    total = 0
    cur_start, cur_end = -1, -1
    for start, end in sorted(ranges):
        if start > cur_end:
            total += max(0, cur_end - cur_start)
            cur_start, cur_end = start, end
        elif end > cur_end:
            cur_end = end
    return total + max(0, cur_end - cur_start)


class PromptBuilder:
    """Append text, get back the prompt and the byte ranges each component owns.

    Adjacent writes by the same component coalesce into one segment, so the
    segment count tracks the structure of the prompt rather than the number of
    calls made against the builder.
    """

    def __init__(self) -> None:
        self._parts: list[tuple[bytes, tuple[str, ...]]] = []
        self._stack: list[str] = []

    def add(self, component_id: str, text: str) -> PromptBuilder:
        return self._append(text, (component_id,))

    def literal(self, text: str) -> PromptBuilder:
        """Framing the harness did not author. Lands in an unattributed run."""
        return self._append(text, ())

    @contextmanager
    def component(self, component_id: str) -> Iterator[PromptBuilder]:
        """Open a block. Bytes written inside are charged to every open component.

        A skill rendered inside a system-rules section really was contributed by
        both, and the probe has to be able to consider either one.
        """
        self._stack.append(component_id)
        try:
            yield self
        finally:
            self._stack.pop()

    @property
    def nbytes(self) -> int:
        return sum(len(data) for data, _ in self._parts)

    @property
    def open_components(self) -> tuple[str, ...]:
        return tuple(self._stack)

    def _append(self, text: str, extra: tuple[str, ...]) -> PromptBuilder:
        if not text:
            return self
        owners = tuple(dict.fromkeys((*self._stack, *extra)))
        self._parts.append((text.encode(), owners))
        return self

    def build(self) -> RenderedPrompt:
        open_runs: dict[str, int] = {}
        segments: list[ContextSegment] = []
        chunks: list[bytes] = []
        offset = 0
        gap_start: int | None = None

        for data, owners in self._parts:
            owner_set = set(owners)
            for cid in [c for c in open_runs if c not in owner_set]:
                segments.append(ContextSegment(open_runs.pop(cid), offset, cid))
            for cid in owners:
                open_runs.setdefault(cid, offset)
            if owners and gap_start is not None:
                segments.append(ContextSegment(gap_start, offset, UNATTRIBUTED_ID))
                gap_start = None
            elif not owners and gap_start is None:
                gap_start = offset
            chunks.append(data)
            offset += len(data)

        for cid, start in open_runs.items():
            segments.append(ContextSegment(start, offset, cid))
        if gap_start is not None:
            segments.append(ContextSegment(gap_start, offset, UNATTRIBUTED_ID))

        data = b"".join(chunks)
        prompt = RenderedPrompt(
            text=data.decode(),
            nbytes=len(data),
            segments=tuple(sorted(segments, key=lambda s: (s.start, s.end, s.component_id))),
        )
        prompt.verify()
        return prompt


def default_header(component_id: str) -> str:
    return f"### {component_id}\n"


def render_components(
    source: Harness | Mapping[str, str],
    component_ids: Sequence[str],
    *,
    header: Callable[[str], str] | None = default_header,
    separator: str = "",
    prologue: str = "",
    epilogue: str = "",
    skip_empty: bool = True,
) -> RenderedPrompt:
    """Render components in the given order, in one block each.

    The header is charged to the component it names, since it only exists because
    that component does. The separator, prologue, and epilogue are not, so they
    show up as unattributed runs. `skip_empty` drops components that render to
    nothing: an ablated component should hold no bytes at all, not a bare header.
    """
    builder = PromptBuilder()
    builder.literal(prologue)
    first = True
    for cid in component_ids:
        text = _read(source, cid)
        if skip_empty and not text.strip():
            continue
        if not first:
            builder.literal(separator)
        first = False
        with builder.component(cid):
            if header is not None:
                builder.literal(header(cid))
            builder.literal(text)
            if not text.endswith("\n"):
                builder.literal("\n")
    builder.literal(epilogue)
    return builder.build()


def _read(source: Harness | Mapping[str, str], cid: str) -> str:
    if isinstance(source, Mapping):
        return source[cid]
    return source.read(cid)


def span_from_prompt(
    prompt: RenderedPrompt,
    *,
    span_id: str,
    t: int,
    kind: SpanKind,
    parent_id: str | None = None,
    prefix_hash: str = "",
    response: dict[str, Any] | None = None,
    request_extra: Mapping[str, Any] | None = None,
    metrics: Mapping[str, float] | None = None,
    include_unattributed: bool = True,
) -> Span:
    """Bridge from a rendered prompt to a span, provenance already attached.

    The exact rendered text goes into the request, because replay needs the bytes
    that produced the response and not a reconstruction of them.
    """
    request: dict[str, Any] = {"prompt": prompt.text}
    if request_extra:
        request.update(request_extra)
    span_metrics: dict[str, float] = {"bytes": float(prompt.nbytes)}
    if metrics:
        span_metrics.update(metrics)
    return Span(
        span_id=span_id,
        parent_id=parent_id,
        t=t,
        kind=kind,
        provenance=prompt.provenance(include_unattributed=include_unattributed),
        request=request,
        response=response,
        prefix_hash=prefix_hash,
        metrics=span_metrics,
    )
