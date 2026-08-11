from __future__ import annotations

import pytest

from harnessgrad.env.mock import MockEnvironment, default_harness, default_suite
from harnessgrad.trace.mass import never_in_scope, rank_by_mass, rank_trace_by_mass
from harnessgrad.trace.render import UNATTRIBUTED_ID, PromptBuilder, span_from_prompt
from harnessgrad.types import ContextSegment, Span, Trace


def _span(*segments: tuple[int, int, str], t: int = 1, span_id: str = "s") -> Span:
    return Span(
        span_id=span_id,
        t=t,
        kind="model_call",
        provenance=[ContextSegment(a, b, c) for a, b, c in segments],
    )


def test_ranks_by_bytes_descending() -> None:
    span = _span((0, 10, "a:one"), (10, 40, "b:two"), (40, 45, "c:three"))
    ranked = rank_by_mass(span)
    assert [r.component_id for r in ranked] == ["b:two", "a:one", "c:three"]
    assert [r.rank for r in ranked] == [1, 2, 3]
    assert ranked[0].mass_bytes == 30
    assert ranked[0].share == pytest.approx(30 / 45)
    assert sum(r.share for r in ranked) == pytest.approx(1.0)


def test_equal_mass_breaks_toward_the_later_bytes() -> None:
    # Same size, so the one sitting nearer the completion goes first.
    span = _span((0, 10, "a:early"), (10, 20, "z:late"))
    assert [r.component_id for r in rank_by_mass(span)] == ["z:late", "a:early"]


def test_equal_mass_and_equal_position_breaks_on_component_id() -> None:
    span = _span((0, 10, "z:same"), (0, 10, "a:same"))
    assert [r.component_id for r in rank_by_mass(span)] == ["a:same", "z:same"]


def test_unattributed_is_excluded_unless_asked_for() -> None:
    span = _span((0, 100, UNATTRIBUTED_ID), (100, 110, "a:one"))
    assert [r.component_id for r in rank_by_mass(span)] == ["a:one"]
    assert [r.component_id for r in rank_by_mass(span, include_unattributed=True)] == [
        UNATTRIBUTED_ID,
        "a:one",
    ]


def test_min_bytes_drops_the_tail() -> None:
    span = _span((0, 10, "a:one"), (10, 12, "b:two"))
    assert [r.component_id for r in rank_by_mass(span, min_bytes=3)] == ["a:one"]


def test_overlapping_segments_of_one_component_count_once() -> None:
    span = _span((0, 10, "a:one"), (5, 20, "a:one"))
    assert rank_by_mass(span)[0].mass_bytes == 20


def test_empty_span_ranks_to_nothing() -> None:
    assert rank_by_mass(_span()) == []


def test_trace_ranking_sums_across_spans() -> None:
    trace = Trace(
        trace_id="t",
        task_id="task",
        harness_ref="ref",
        spans=[
            _span((0, 10, "a:one"), span_id="s1", t=1),
            _span((0, 30, "b:two"), (30, 40, "a:one"), span_id="s2", t=2),
        ],
    )
    ranked = rank_trace_by_mass(trace)
    assert [(r.component_id, r.mass_bytes) for r in ranked] == [("b:two", 30), ("a:one", 20)]

    only_first = rank_trace_by_mass(trace, ["s1"])
    assert [(r.component_id, r.mass_bytes) for r in only_first] == [("a:one", 10)]


def test_trace_ranking_ties_prefer_the_later_span() -> None:
    trace = Trace(
        trace_id="t",
        task_id="task",
        harness_ref="ref",
        spans=[
            _span((0, 10, "a:early"), span_id="s1", t=1),
            _span((0, 10, "b:late"), span_id="s2", t=9),
        ],
    )
    assert [r.component_id for r in rank_trace_by_mass(trace)] == ["b:late", "a:early"]


def test_never_in_scope_is_the_exact_half_of_the_prior() -> None:
    span = _span((0, 10, "a:one"))
    assert never_in_scope(span.mass(), ["a:one", "b:two", "c:three"]) == ["b:two", "c:three"]


def test_rendered_prompt_mass_and_span_ranking_agree() -> None:
    builder = PromptBuilder()
    builder.literal("frame\n").add("system_rules:core", "a long block of rules text\n")
    builder.add("router:intent", "short\n")
    prompt = builder.build()
    span = span_from_prompt(prompt, span_id="s", t=1, kind="model_call")
    ranked = rank_by_mass(span)
    assert [r.component_id for r in ranked] == ["system_rules:core", "router:intent"]
    assert {r.component_id: r.mass_bytes for r in ranked} == prompt.mass()


async def test_ranking_a_real_mock_trace_puts_prose_components_on_top() -> None:
    env = MockEnvironment()
    suite = default_suite()
    trace = await env.rollout(default_harness(), suite.get("airline-001"), seed=0)
    model_span = trace.span("airline-001:s0:model")

    ranked = rank_by_mass(model_span)
    assert ranked, "a model call with no provenance would make the prior useless"
    assert [r.rank for r in ranked] == list(range(1, len(ranked) + 1))
    # tool_impl is never rendered into a prompt, so it is provably not to blame here.
    assert never_in_scope(model_span.mass(), ["tool_impl:lookup_reservation"]) == [
        "tool_impl:lookup_reservation"
    ]
