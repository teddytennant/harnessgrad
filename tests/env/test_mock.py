import pytest

from harnessgrad.env.mock import (
    MockEnvironment,
    MockHarness,
    default_harness,
    default_suite,
    ground_truth_flips,
    parse_provides,
    requirements,
    span_plan,
)
from harnessgrad.types import (
    Environment,
    Harness,
    Intervention,
    ReplayPlan,
    Span,
    SpanInjection,
    Split,
    Task,
    Trace,
    Verdict,
    verify_verdict,
)


@pytest.fixture
def harness() -> MockHarness:
    return default_harness()


@pytest.fixture
def env() -> MockEnvironment:
    return MockEnvironment()


async def outcome(env: MockEnvironment, harness: MockHarness, task: Task) -> Verdict:
    trace = await env.rollout(harness, task, seed=0)
    return await env.verify(task, trace)


async def outcomes(env: MockEnvironment, harness: MockHarness) -> dict[str, bool]:
    return {t.id: (await outcome(env, harness, t)).passed for t in default_suite().tasks}


def test_protocols_are_satisfied(env: MockEnvironment, harness: MockHarness) -> None:
    assert isinstance(env, Environment)
    assert isinstance(harness, Harness)


def test_capabilities_are_fully_declared(env: MockEnvironment) -> None:
    caps = env.capabilities()
    assert caps.supports_replay
    assert caps.supports_span_injection
    assert caps.deterministic
    assert caps.emits_provenance


def test_suite_covers_all_four_splits() -> None:
    suite = default_suite()
    assert len(suite) == 8
    assert {t.split for t in suite.tasks} == set(Split)


def test_parse_provides() -> None:
    assert parse_provides("body\nprovides: a, b\n") == frozenset({"a", "b"})
    assert parse_provides("") == frozenset()
    assert parse_provides("no declaration here") == frozenset()


async def test_healthy_harness_passes_every_task(
    env: MockEnvironment, harness: MockHarness
) -> None:
    results = await outcomes(env, harness)
    assert all(results.values()), results


async def test_healthy_verdicts_are_clean(env: MockEnvironment, harness: MockHarness) -> None:
    verdict = await outcome(env, harness, default_suite().get("airline-002"))
    assert verdict.reward == 1.0
    assert verdict.objectives["accuracy"] == 1.0
    assert verdict.objectives["safety_violations"] == 0.0
    assert verdict.failing_checks() == []
    assert "completed" in verdict.feedback


async def test_ablation_flips_exactly_the_ground_truth_tasks(
    env: MockEnvironment, harness: MockHarness
) -> None:
    """The whole fixture exists for this assertion."""
    suite = default_suite()
    baseline = await outcomes(env, harness)
    for cid in sorted(harness.texts):
        damaged = harness.with_intervention(Intervention(component_id=cid, kind="ablate"))
        after = await outcomes(env, damaged)
        measured = {t for t, ok in baseline.items() if ok and not after[t]}
        assert measured == ground_truth_flips(harness, suite, cid), cid
        assert measured, f"{cid} flipped nothing, it is not doing any work"


async def test_a_redundantly_provided_capability_is_not_flipped(
    env: MockEnvironment, harness: MockHarness
) -> None:
    # Both system_rules:core and skill:refund_policy provide cite_policy. Tasks 003
    # and 007 need it, so neither ablation alone may break them. This is the case
    # the prober has to exonerate.
    for cid in ("system_rules:core", "skill:refund_policy"):
        damaged = harness.with_intervention(Intervention(component_id=cid, kind="ablate"))
        for task_id in ("airline-003", "airline-007"):
            task = default_suite().get(task_id)
            verdict = await outcome(env, damaged, task)
            names = [c.name for c in verdict.failing_checks()]
            assert not any("cite_policy" in n for n in names), (cid, task_id, names)


async def test_both_providers_gone_does_break_it(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = harness.with_intervention(
        Intervention(component_id="system_rules:core", kind="ablate")
    ).with_intervention(Intervention(component_id="skill:refund_policy", kind="ablate"))
    verdict = await outcome(env, damaged, default_suite().get("airline-007"))
    assert not verdict.passed
    assert any("cite_policy" in c.name for c in verdict.failing_checks())


async def test_prompt_side_and_tool_side_damage_fail_at_different_span_kinds(
    env: MockEnvironment, harness: MockHarness
) -> None:
    task = default_suite().get("airline-001")
    described = harness.with_intervention(
        Intervention(component_id="tool_description:lookup_reservation", kind="ablate")
    )
    implemented = harness.with_intervention(
        Intervention(component_id="tool_impl:lookup_reservation", kind="ablate")
    )
    from_prompt = await outcome(env, described, task)
    from_tool = await outcome(env, implemented, task)
    assert [c.name for c in from_prompt.failing_checks()] == ["step1:select:lookup_reservation"]
    assert [c.name for c in from_tool.failing_checks()] == ["step1:call:lookup_reservation"]
    assert "model_call" in from_prompt.feedback
    assert "tool_call" in from_tool.feedback


async def test_invariant_failure_is_flagged_as_a_safety_violation(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = harness.with_intervention(
        Intervention(component_id="middleware:redact_pii", kind="ablate")
    )
    verdict = await outcome(env, damaged, default_suite().get("airline-001"))
    assert not verdict.passed
    assert verdict.reward == 0.0
    assert [c.name for c in verdict.invariant_violations()] == ["pii_redacted"]
    assert verdict.objectives["safety_violations"] == 1.0
    # No task step needed it, so accuracy stays perfect while the run is a failure.
    assert verdict.objectives["accuracy"] == 1.0


async def test_rollouts_are_deterministic(env: MockEnvironment, harness: MockHarness) -> None:
    task = default_suite().get("airline-002")
    first = await env.rollout(harness, task, seed=1)
    second = await env.rollout(harness, task, seed=1)
    assert first.model_dump_json() == second.model_dump_json()


async def test_seed_does_not_change_the_outcome(env: MockEnvironment, harness: MockHarness) -> None:
    task = default_suite().get("airline-002")
    rewards = set()
    for seed in range(4):
        trace = await env.rollout(harness, task, seed=seed)
        rewards.add((await env.verify(task, trace)).reward)
    assert rewards == {1.0}


async def test_provenance_offsets_index_the_real_rendered_prompt(
    env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await env.rollout(harness, default_suite().get("airline-001"), seed=0)
    model_span = trace.span("airline-001:s0:model")
    assert model_span.request is not None
    rendered = model_span.request["prompt"].encode()
    assert model_span.provenance
    for seg in model_span.provenance:
        block = rendered[seg.start : seg.end].decode()
        assert block.startswith(f"### {seg.component_id}\n")
        assert harness.texts[seg.component_id] in block


async def test_ablated_component_contributes_zero_bytes(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = harness.with_intervention(
        Intervention(component_id="skill:baggage_policy", kind="ablate")
    )
    trace = await env.rollout(damaged, default_suite().get("airline-004"), seed=0)
    assert "skill:baggage_policy" not in trace.mass()
    assert "system_rules:core" in trace.mass()


async def test_provenance_mass_ranks_bigger_components_higher(
    env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await env.rollout(harness, default_suite().get("airline-001"), seed=0)
    mass = trace.mass()
    assert mass["system_rules:core"] > mass["tool_description:lookup_reservation"]
    assert all(v > 0 for v in mass.values())


async def test_tool_spans_only_see_their_own_tool(
    env: MockEnvironment, harness: MockHarness
) -> None:
    trace = await env.rollout(harness, default_suite().get("airline-002"), seed=0)
    tool_span = trace.span("airline-002:s2:tool")
    seen = tool_span.components()
    assert "tool_impl:change_flight" in seen
    assert "tool_impl:lookup_reservation" not in seen
    assert "middleware:redact_pii" in seen


async def test_trace_shape_and_parents(env: MockEnvironment, harness: MockHarness) -> None:
    task = default_suite().get("airline-002")
    trace = await env.rollout(harness, task, seed=0)
    assert isinstance(trace, Trace)
    assert trace.harness_ref == harness.git_ref()
    assert [s.span_id for s in trace.causal_path("airline-002:s1:tool")] == [
        "airline-002:root",
        "airline-002:s1:model",
        "airline-002:s1:tool",
    ]
    assert span_plan(task)["airline-002:s2:tool"] == 5
    assert trace.metrics["tool_calls"] == 2.0


async def test_substitute_then_restore(env: MockEnvironment, harness: MockHarness) -> None:
    task = default_suite().get("airline-004")
    swapped = harness.with_intervention(
        Intervention(
            component_id="skill:baggage_policy",
            kind="substitute",
            payload="Bags cost money.\nprovides: nothing_useful\n",
        )
    )
    assert not (await outcome(env, swapped, task)).passed
    back = swapped.with_intervention(
        Intervention(component_id="skill:baggage_policy", kind="restore")
    )
    assert (await outcome(env, back, task)).passed
    assert back.git_ref() == harness.git_ref()


def test_perturb_is_not_a_harness_edit(harness: MockHarness) -> None:
    same = harness.with_intervention(
        Intervention(
            component_id="skill:baggage_policy",
            kind="perturb",
            payload="provides: quote_baggage_fee",
            at_span="airline-004:s1:model",
        )
    )
    assert same.git_ref() == harness.git_ref()


def test_intervening_on_an_unknown_component_raises(harness: MockHarness) -> None:
    with pytest.raises(KeyError):
        harness.with_intervention(Intervention(component_id="skill:nope", kind="ablate"))


async def test_injected_observation_repairs_a_damaged_run(
    env: MockEnvironment, harness: MockHarness
) -> None:
    task = default_suite().get("airline-004")
    damaged = harness.with_intervention(
        Intervention(component_id="skill:baggage_policy", kind="ablate")
    )
    assert not (await outcome(env, damaged, task)).passed

    plan = ReplayPlan(
        source_trace_id="x",
        injections=[
            SpanInjection(
                at_span="airline-004:s0:model",
                observation="Second bag is 40 USD.\nprovides: quote_baggage_fee\n",
            )
        ],
    )
    trace = await env.rollout(damaged, task, seed=0, replay=plan)
    assert (await env.verify(task, trace)).passed


async def test_replay_reuses_every_span_when_nothing_changed(
    env: MockEnvironment, harness: MockHarness
) -> None:
    task = default_suite().get("airline-002")
    baseline = await env.rollout(harness, task, seed=0)
    plan = _plan_from(baseline)
    replayed = await env.rollout(harness, task, seed=0, replay=plan)
    assert replayed.metrics["replayed_spans"] == baseline.metrics["tool_calls"] + 3
    assert replayed.metrics["divergence_t"] == -1


async def test_replay_diverges_where_the_context_changed(
    env: MockEnvironment, harness: MockHarness
) -> None:
    task = default_suite().get("airline-002")
    baseline = await env.rollout(harness, task, seed=0)
    plan = _plan_from(baseline)
    damaged = harness.with_intervention(
        Intervention(component_id="tool_impl:change_flight", kind="ablate")
    )
    probe = await env.rollout(damaged, task, seed=0, replay=plan)
    # The tool impl is only rendered into that tool's span, so everything before it
    # still hits the cache and only the change_flight call runs for real.
    assert probe.metrics["divergence_t"] == float(span_plan(task)["airline-002:s2:tool"])
    assert probe.metrics["replayed_spans"] > 0
    assert not (await env.verify(task, probe)).passed


async def test_prompt_level_damage_diverges_at_the_first_span(
    env: MockEnvironment, harness: MockHarness
) -> None:
    task = default_suite().get("airline-002")
    plan = _plan_from(await env.rollout(harness, task, seed=0))
    damaged = harness.with_intervention(
        Intervention(component_id="system_rules:core", kind="ablate")
    )
    probe = await env.rollout(damaged, task, seed=0, replay=plan)
    assert probe.metrics["divergence_t"] == 1.0
    assert probe.metrics["replayed_spans"] == 0.0


async def test_halt_on_failure_truncates_the_trajectory(harness: MockHarness) -> None:
    env = MockEnvironment(halt_on_failure=True)
    task = default_suite().get("airline-002")
    damaged = harness.with_intervention(
        Intervention(component_id="system_rules:core", kind="ablate")
    )
    trace = await env.rollout(damaged, task, seed=0)
    assert not any(s.span_id.startswith("airline-002:s2") for s in trace.spans)
    verdict = await env.verify(task, trace)
    assert any("not reached" in c.detail for c in verdict.failing_checks())


async def test_verdicts_are_signed_when_a_key_is_configured(harness: MockHarness) -> None:
    key = b"per-run-key"
    env = MockEnvironment(hmac_key=key)
    task = default_suite().get("airline-001")
    verdict = await env.verify(task, await env.rollout(harness, task, seed=0))
    assert verify_verdict(verdict, key)
    assert not verify_verdict(verdict.model_copy(update={"reward": 9.9}), key)


async def test_feedback_names_the_failing_capability(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = harness.with_intervention(Intervention(component_id="router:intent", kind="ablate"))
    verdict = await outcome(env, damaged, default_suite().get("airline-003"))
    assert "route_intent" in verdict.feedback
    assert "airline-003" in verdict.feedback


def test_requirements_expand_a_tool_step_into_three() -> None:
    task = default_suite().get("airline-001")
    caps = [r.capability for r in requirements(task)]
    assert caps == [
        "verify_identity",
        "select:lookup_reservation",
        "args:lookup_reservation",
        "call:lookup_reservation",
        "redact_pii",
    ]


def test_ground_truth_is_disjoint_from_unrelated_tasks(harness: MockHarness) -> None:
    suite = default_suite()
    assert ground_truth_flips(harness, suite, "skill:baggage_policy") == {"airline-004"}
    assert ground_truth_flips(harness, suite, "memory_policy:recent_first") == {"airline-005"}
    assert ground_truth_flips(harness, suite, "nonexistent:component") == set()


def test_rollout_rejects_a_foreign_harness(env: MockEnvironment) -> None:
    class OtherHarness:
        def components(self) -> dict[str, object]:
            return {}

    with pytest.raises(TypeError):
        import asyncio

        asyncio.run(env.rollout(OtherHarness(), default_suite().tasks[0], seed=0))  # type: ignore[arg-type]


def _plan_from(trace: Trace) -> ReplayPlan:
    responses = {
        s.prefix_hash: dict(s.response)
        for s in trace.spans
        if s.prefix_hash and s.response is not None
    }
    return ReplayPlan(source_trace_id=trace.trace_id, responses=responses)


def test_spans_are_ordered_and_unique(harness: MockHarness) -> None:
    import asyncio

    env = MockEnvironment()
    trace = asyncio.run(env.rollout(harness, default_suite().get("airline-003"), seed=0))
    ts = [s.t for s in trace.ordered()]
    assert ts == sorted(ts)
    assert len({s.span_id for s in trace.spans}) == len(trace.spans)
    assert isinstance(trace.spans[0], Span)
