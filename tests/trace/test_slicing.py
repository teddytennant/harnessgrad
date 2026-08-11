from __future__ import annotations

import pytest

from harnessgrad.env.mock import MockEnvironment, default_harness, default_suite
from harnessgrad.trace.render import UNATTRIBUTED_ID
from harnessgrad.trace.slicing import (
    default_locator,
    slice_to,
    slice_to_span,
    slice_to_verdict,
    unattributed_bytes,
)
from harnessgrad.types import Check, ContextSegment, Intervention, Span, Trace, Verdict


def _span(span_id: str, parent: str | None, t: int, *cids: str) -> Span:
    return Span(
        span_id=span_id,
        parent_id=parent,
        t=t,
        kind="model_call",
        provenance=[ContextSegment(i * 10, i * 10 + 10, c) for i, c in enumerate(cids)],
        metrics={"satisfied": 1.0},
    )


def _tree() -> Trace:
    #   root
    #    +- a  (t=1)
    #    +- b  (t=2)
    #    |   +- b1  (t=3)
    #    |   |   +- b1x (t=4)
    #    |   +- b2  (t=5)   <- focus
    #    +- c  (t=6)
    return Trace(
        trace_id="t",
        task_id="task",
        harness_ref="ref",
        spans=[
            _span("root", None, 0),
            _span("a", "root", 1, "sys:a"),
            _span("b", "root", 2, "sys:b"),
            _span("b1", "b", 3, "skill:b1"),
            _span("b1x", "b1", 4, "middleware:b1x"),
            _span("b2", "b", 5, "tool_schema:b2"),
            _span("c", "root", 6, "sys:c"),
        ],
    )


def test_causal_path_only_without_siblings() -> None:
    sliced = slice_to_span(_tree(), "b2", include_siblings=False)
    assert [s.span_id for s in sliced.spans] == ["root", "b", "b2"]
    assert sliced.focus_span_id == "b2"


def test_siblings_arrive_with_their_subtree() -> None:
    sliced = slice_to_span(_tree(), "b2", include_siblings=True)
    # b1 co-produced the state b2 ran in, and b1x is how b1 produced it.
    # a came before b on the path. c ran after and is not in.
    assert [s.span_id for s in sliced.spans] == ["root", "a", "b", "b1", "b1x", "b2"]


def test_later_siblings_are_excluded_so_blame_cannot_flow_backwards() -> None:
    sliced = slice_to_span(_tree(), "b1", include_siblings=True)
    assert {s.span_id for s in sliced.spans} == {"root", "a", "b", "b1"}


def test_components_are_ranked_by_mass_and_mass_is_summed() -> None:
    sliced = slice_to_span(_tree(), "b2", include_siblings=True)
    assert set(sliced.components) == {
        "sys:a",
        "sys:b",
        "skill:b1",
        "middleware:b1x",
        "tool_schema:b2",
    }
    assert sliced.mass == dict.fromkeys(sliced.components, 10)


def test_failing_check_names_ride_along() -> None:
    sliced = slice_to_span(_tree(), "b2", failing_checks=["step1:args"])
    assert sliced.failing_checks == ["step1:args"]
    assert sliced.trace_id == "t"
    assert sliced.task_id == "task"


def test_unattributed_counts_in_mass_but_is_not_a_blame_candidate() -> None:
    trace = Trace(
        trace_id="t",
        task_id="task",
        harness_ref="ref",
        spans=[_span("root", None, 0, "sys:a", UNATTRIBUTED_ID)],
    )
    sliced = slice_to_span(trace, "root")
    assert sliced.components == ["sys:a"]
    assert sliced.mass[UNATTRIBUTED_ID] == 10
    assert unattributed_bytes(sliced) == 10


def test_default_locator_prefers_a_span_id_quoted_in_the_check() -> None:
    trace = _tree()
    check = Check(name="args_ok", passed=False, detail="the tool span b1 rejected the call")
    assert default_locator(trace, check) == "b1"


def test_default_locator_falls_back_to_the_earliest_failing_span() -> None:
    trace = _tree()
    trace.span("b1").metrics["satisfied"] = 0.0
    trace.span("c").metrics["satisfied"] = 0.0
    check = Check(name="nothing_positional", passed=False, detail="no span named here")
    assert default_locator(trace, check) == "b1"


def test_default_locator_falls_back_to_the_last_span() -> None:
    check = Check(name="opaque", passed=False)
    assert default_locator(_tree(), check) == "c"


def test_slice_to_accepts_an_injected_locator() -> None:
    def by_suffix(trace: Trace, check: Check) -> str | None:
        return check.name.rpartition("@")[2]

    sliced = slice_to(_tree(), Check(name="whatever@b1", passed=False), locate=by_suffix)
    assert sliced.focus_span_id == "b1"
    assert sliced.failing_checks == ["whatever@b1"]


def test_slice_to_raises_when_nothing_locates() -> None:
    def nowhere(trace: Trace, check: Check) -> str | None:
        return None

    with pytest.raises(KeyError):
        slice_to(_tree(), Check(name="x", passed=False), locate=nowhere)


def test_slice_to_verdict_needs_a_failure() -> None:
    verdict = Verdict(reward=1.0, checks=[Check(name="ok", passed=True)])
    with pytest.raises(ValueError, match="no failing checks"):
        slice_to_verdict(_tree(), verdict)


def test_slice_to_verdict_puts_invariant_violations_first() -> None:
    trace = _tree()
    verdict = Verdict(
        reward=0.0,
        checks=[
            Check(name="task_check", passed=False, detail="span b1 misbehaved"),
            Check(name="pii", passed=False, detail="span c leaked", severity="invariant"),
        ],
    )
    sliced = slice_to_verdict(trace, verdict)
    assert sliced.focus_span_id == "c"
    assert sliced.failing_checks == ["pii", "task_check"]


async def test_slicing_a_real_failure_keeps_the_damaged_component_in_scope() -> None:
    env = MockEnvironment()
    suite = default_suite()
    task = suite.get("airline-002")
    broken = default_harness().with_intervention(
        Intervention("tool_schema:change_flight", "ablate")
    )
    trace = await env.rollout(broken, task, seed=0)
    verdict = await env.verify(task, trace)
    assert not verdict.passed

    def locate(tr: Trace, check: Check) -> str | None:
        step = check.name.partition(":")[0].removeprefix("step")
        suffix = "tool" if check.name.partition(":")[2].startswith(("args", "call")) else "model"
        span_id = f"{tr.task_id}:s{step}:{suffix}"
        return span_id if any(s.span_id == span_id for s in tr.spans) else None

    sliced = slice_to_verdict(trace, verdict, locate=locate)
    assert sliced.focus_span_id == "airline-002:s2:tool"
    # The ablated component holds no bytes now, so it cannot show up in scope,
    # which is exactly why the probe has to run against the intact harness.
    assert "tool_schema:change_flight" not in sliced.components
    # The sibling model call that selected the tool is in the slice.
    assert "airline-002:s2:model" in {s.span_id for s in sliced.spans}


async def test_sibling_conditioning_widens_the_candidate_set() -> None:
    env = MockEnvironment()
    suite = default_suite()
    task = suite.get("airline-002")
    trace = await env.rollout(default_harness(), task, seed=0)

    narrow = slice_to_span(trace, "airline-002:s2:tool", include_siblings=False)
    wide = slice_to_span(trace, "airline-002:s2:tool", include_siblings=True)

    assert {s.span_id for s in narrow.spans} < {s.span_id for s in wide.spans}
    assert "airline-002:s1:tool" in {s.span_id for s in wide.spans}
    # The earlier lookup tool call is a pinned predecessor of the change_flight
    # call, and its implementation is not in scope anywhere on the causal path.
    assert "tool_impl:lookup_reservation" in wide.components
    assert "tool_impl:lookup_reservation" not in narrow.components
    assert wide.mass["system_rules:core"] > narrow.mass["system_rules:core"]
