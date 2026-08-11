"""Ranking components by provenance mass, which is step 1 of the gradient.

Free, and exact in one direction: a component holding zero bytes of a span
provably did not cause it. Nonzero mass is only a prior, and the ordering below
is a prior too. It is written down because an undocumented tie-break turns into
an accidental policy about which component gets probed first.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from harnessgrad.trace.render import UNATTRIBUTED_ID
from harnessgrad.types import Span, Trace

__all__ = [
    "MassRank",
    "never_in_scope",
    "rank_by_mass",
    "rank_trace_by_mass",
]


@dataclass(frozen=True)
class MassRank:
    component_id: str
    mass_bytes: int
    share: float
    rank: int


# Recency key: (span t, last byte offset). Bigger is later.
_Entry = tuple[int, tuple[int, int]]


def rank_by_mass(
    span: Span,
    *,
    include_unattributed: bool = False,
    min_bytes: int = 1,
) -> list[MassRank]:
    """Rank the components in scope on one span.

    Order is: most bytes first; ties to whichever component's last byte sits
    later in the prompt, since context nearer the completion is nearer the
    failure; remaining ties to the lower component id so the order is total.

    `share` is over the components actually ranked, so it sums to 1 whether or
    not unattributed bytes are included.
    """
    return _rank(_span_entries(span, include_unattributed), min_bytes)


def rank_trace_by_mass(
    trace: Trace,
    span_ids: Iterable[str] | None = None,
    *,
    include_unattributed: bool = False,
    min_bytes: int = 1,
) -> list[MassRank]:
    """Same ordering, summed over a set of spans. Defaults to the whole trace."""
    wanted = None if span_ids is None else set(span_ids)
    entries: dict[str, _Entry] = {}
    for span in trace.ordered():
        if wanted is not None and span.span_id not in wanted:
            continue
        for cid, (mass, recency) in _span_entries(span, include_unattributed).items():
            prev_mass, prev_recency = entries.get(cid, (0, (0, 0)))
            entries[cid] = (prev_mass + mass, max(prev_recency, recency))
    return _rank(entries, min_bytes)


def never_in_scope(mass: Mapping[str, int], candidates: Iterable[str]) -> list[str]:
    """Candidates holding no bytes. The only part of the structural prior that is proof."""
    return sorted(cid for cid in set(candidates) if mass.get(cid, 0) == 0)


def _span_entries(span: Span, include_unattributed: bool) -> dict[str, _Entry]:
    last_byte: dict[str, int] = {}
    for seg in span.provenance:
        last_byte[seg.component_id] = max(last_byte.get(seg.component_id, 0), seg.end)
    return {
        cid: (mass, (span.t, last_byte.get(cid, 0)))
        for cid, mass in span.mass().items()
        if include_unattributed or cid != UNATTRIBUTED_ID
    }


def _rank(entries: Mapping[str, _Entry], min_bytes: int) -> list[MassRank]:
    kept = {cid: entry for cid, entry in entries.items() if entry[0] >= min_bytes}
    total = sum(entry[0] for entry in kept.values())
    ordered = sorted(
        kept.items(),
        key=lambda kv: (-kv[1][0], -kv[1][1][0], -kv[1][1][1], kv[0]),
    )
    return [
        MassRank(
            component_id=cid,
            mass_bytes=mass,
            share=mass / total if total else 0.0,
            rank=i + 1,
        )
        for i, (cid, (mass, _)) in enumerate(ordered)
    ]
