"""The replay cache key.

What the hash covers, exactly:

  - the task id and the seed, once, at the head of the chain
  - the exact rendered context of every model-visible span so far, in t order,
    every byte of it, folded in one span at a time

What it deliberately does not cover:

  - the harness git ref. This is the load-bearing exclusion. A probe edits one
    component; the spans whose rendered context did not change keep their keys
    and stay replayable, so the run only pays for the suffix after divergence.
    Key the cache on the candidate and every probe costs a full rollout.
  - span ids, parent ids, wall clock, and provenance. All of them can change
    while the model sees identical bytes, and a cache that misses on those is a
    cache that never hits.
  - responses, metrics, and the verdict, which are what the cache stores rather
    than what it is keyed by.

The chain is a running hash rather than a hash of the concatenation so that a
prefix key can be computed before the rest of the trajectory exists, which is
what lets a prober find the divergence point instead of guessing it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

from harnessgrad.types import ReplayPlan, Span, SpanInjection, SpanKind, Trace

__all__ = [
    "CHAINED_KINDS",
    "PrefixChain",
    "chained_spans",
    "divergence_point",
    "extend_prefix",
    "replay_plan_from_trace",
    "seed_prefix",
    "verify_prefix_chain",
]

# Span kinds whose request is model-visible context and therefore part of the chain.
CHAINED_KINDS: tuple[SpanKind, ...] = ("model_call", "tool_call")


def seed_prefix(task_id: str, seed: int) -> str:
    return hashlib.sha256(f"{task_id}|{seed}".encode()).hexdigest()


def extend_prefix(prefix: str, rendered: str) -> str:
    return hashlib.sha256(f"{prefix}|{rendered}".encode()).hexdigest()


class PrefixChain:
    """Running prefix hash for one trajectory. Advance it once per chained span."""

    def __init__(self, task_id: str, seed: int = 0) -> None:
        self._current = seed_prefix(task_id, seed)
        self._steps = 0

    @property
    def current(self) -> str:
        return self._current

    @property
    def steps(self) -> int:
        return self._steps

    def extend(self, rendered: str) -> str:
        self._current = extend_prefix(self._current, rendered)
        self._steps += 1
        return self._current


def chained_spans(trace: Trace, kinds: Sequence[SpanKind] = CHAINED_KINDS) -> list[Span]:
    """The spans the chain runs over, in order. Root and middleware are not in it."""
    wanted = set(kinds)
    return [s for s in trace.ordered() if s.kind in wanted]


def verify_prefix_chain(
    trace: Trace,
    *,
    kinds: Sequence[SpanKind] = CHAINED_KINDS,
) -> bool:
    """Recompute the chain from the recorded requests and compare.

    A false here means the recorded prompts are not the prompts that produced the
    keys, which makes every replay hit against this trace a lie.
    """
    chain = PrefixChain(trace.task_id, trace.seed)
    for span in chained_spans(trace, kinds):
        rendered = str((span.request or {}).get("prompt", ""))
        if chain.extend(rendered) != span.prefix_hash:
            return False
    return True


def replay_plan_from_trace(
    trace: Trace,
    *,
    diverge_after_t: int | None = None,
    injections: Iterable[SpanInjection] = (),
    kinds: Sequence[SpanKind] = CHAINED_KINDS,
) -> ReplayPlan:
    """Recorded responses keyed the way the next run will ask for them.

    Spans with no recorded response are left out rather than stored empty, so a
    lookup miss stays distinguishable from a recorded no-op.
    """
    responses = {
        span.prefix_hash: dict(span.response)
        for span in chained_spans(trace, kinds)
        if span.prefix_hash and span.response is not None
    }
    return ReplayPlan(
        source_trace_id=trace.trace_id,
        responses=responses,
        diverge_after_t=diverge_after_t,
        injections=list(injections),
    )


def divergence_point(
    plan: ReplayPlan,
    trace: Trace,
    *,
    kinds: Sequence[SpanKind] = CHAINED_KINDS,
) -> int | None:
    """First t in `trace` the plan has no answer for. None means it replayed whole.

    This is the number M2 is a measurement milestone about, computed against a
    plan rather than reported by the environment.
    """
    for span in chained_spans(trace, kinds):
        if plan.response_for(span.prefix_hash, span.t) is None:
            return span.t
    return None
