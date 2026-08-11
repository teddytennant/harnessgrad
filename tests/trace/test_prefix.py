from __future__ import annotations

from harnessgrad.env.mock import MockEnvironment, default_harness, default_suite
from harnessgrad.trace.prefix import (
    PrefixChain,
    chained_spans,
    divergence_point,
    extend_prefix,
    replay_plan_from_trace,
    seed_prefix,
    verify_prefix_chain,
)
from harnessgrad.types import Intervention, Span, Trace


def test_chain_is_deterministic_and_order_sensitive() -> None:
    a = PrefixChain("task", 0)
    b = PrefixChain("task", 0)
    assert a.current == b.current == seed_prefix("task", 0)
    a.extend("one")
    a.extend("two")
    b.extend("two")
    b.extend("one")
    assert a.current != b.current
    assert a.steps == b.steps == 2


def test_seed_is_in_the_hash() -> None:
    assert PrefixChain("task", 0).current != PrefixChain("task", 1).current


def test_task_id_is_in_the_hash() -> None:
    assert PrefixChain("task-a").current != PrefixChain("task-b").current


def test_identical_rendered_context_gives_the_same_key() -> None:
    # The whole point: the harness ref is nowhere in this computation, so two
    # candidates that render the same bytes share a cache entry.
    assert extend_prefix(seed_prefix("t", 0), "same") == extend_prefix(seed_prefix("t", 0), "same")


async def test_chain_reproduces_the_environment_keys_from_the_recorded_prompts() -> None:
    env = MockEnvironment()
    suite = default_suite()
    trace = await env.rollout(default_harness(), suite.get("airline-002"), seed=3)

    chain = PrefixChain(trace.task_id, trace.seed)
    for span in chained_spans(trace):
        assert span.request is not None
        assert chain.extend(str(span.request["prompt"])) == span.prefix_hash
    assert verify_prefix_chain(trace)


def test_verify_catches_a_prompt_that_does_not_match_its_key() -> None:
    chain = PrefixChain("task", 0)
    good = Span(
        span_id="s1",
        t=1,
        kind="model_call",
        request={"prompt": "hello"},
        prefix_hash=chain.extend("hello"),
    )
    trace = Trace(trace_id="t", task_id="task", harness_ref="ref", spans=[good])
    assert verify_prefix_chain(trace)

    trace.span("s1").request = {"prompt": "hello, tampered"}
    assert not verify_prefix_chain(trace)


def test_chained_spans_skip_root_and_middleware() -> None:
    trace = Trace(
        trace_id="t",
        task_id="task",
        harness_ref="ref",
        spans=[
            Span(span_id="root", t=0, kind="env"),
            Span(span_id="m", t=1, kind="model_call"),
            Span(span_id="tool", t=2, kind="tool_call"),
            Span(span_id="mw", t=3, kind="middleware"),
        ],
    )
    assert [s.span_id for s in chained_spans(trace)] == ["m", "tool"]


async def test_a_plan_built_from_a_trace_replays_that_trace_whole() -> None:
    env = MockEnvironment()
    suite = default_suite()
    task = suite.get("airline-002")
    harness = default_harness()

    recorded = await env.rollout(harness, task, seed=0)
    plan = replay_plan_from_trace(recorded)
    assert divergence_point(plan, recorded) is None

    replayed = await env.rollout(harness, task, seed=0, replay=plan)
    assert replayed.metrics["replayed_spans"] == float(len(chained_spans(recorded)))
    assert replayed.metrics["divergence_t"] == -1.0


async def test_prompt_level_damage_diverges_at_the_first_model_call() -> None:
    env = MockEnvironment()
    suite = default_suite()
    task = suite.get("airline-002")
    harness = default_harness()

    plan = replay_plan_from_trace(await env.rollout(harness, task, seed=0))
    damaged = harness.with_intervention(Intervention("system_rules:core", "ablate"))
    probe = await env.rollout(damaged, task, seed=0, replay=plan)

    # The system rules are rendered into every prompt, so nothing is reusable.
    # This is the expensive half of the M2 cost story, measured rather than assumed.
    assert probe.metrics["divergence_t"] == 1.0
    assert probe.metrics["replayed_spans"] == 0.0


async def test_tool_level_damage_diverges_late_and_reuses_the_prefix() -> None:
    env = MockEnvironment()
    suite = default_suite()
    task = suite.get("airline-002")
    harness = default_harness()

    recorded = await env.rollout(harness, task, seed=0)
    plan = replay_plan_from_trace(recorded)
    damaged = harness.with_intervention(Intervention("tool_impl:change_flight", "ablate"))
    probe = await env.rollout(damaged, task, seed=0, replay=plan)

    # tool_impl never reaches a prompt, so every model call before the damaged
    # tool call keeps its key and gets reused.
    assert probe.metrics["replayed_spans"] > 0
    assert probe.metrics["divergence_t"] > 1.0


def test_diverge_after_t_cuts_the_plan_off() -> None:
    chain = PrefixChain("task", 0)
    spans = []
    for t in (1, 2, 3):
        prompt = f"prompt {t}"
        spans.append(
            Span(
                span_id=f"s{t}",
                t=t,
                kind="model_call",
                request={"prompt": prompt},
                response={"ok": True},
                prefix_hash=chain.extend(prompt),
            )
        )
    trace = Trace(trace_id="t", task_id="task", harness_ref="ref", spans=spans)

    plan = replay_plan_from_trace(trace, diverge_after_t=2)
    assert len(plan.responses) == 3
    assert divergence_point(plan, trace) == 3


def test_spans_without_a_response_are_left_out_of_the_plan() -> None:
    trace = Trace(
        trace_id="t",
        task_id="task",
        harness_ref="ref",
        spans=[Span(span_id="s1", t=1, kind="model_call", prefix_hash="abc")],
    )
    assert replay_plan_from_trace(trace).responses == {}
