import pytest

from harnessgrad.env.mock import (
    MockEnvironment,
    MockHarness,
    default_harness,
    default_suite,
    ground_truth_flips,
    is_enabled,
    parse_provides,
    provides_order,
    requirements,
    schema_accepts,
    span_plan,
)
from harnessgrad.predict.faultgen.mutators import (
    BUILTIN_MUTATORS,
    DegradeToolOutputRaise,
    DegradeToolOutputTruncate,
    DropRequiredSchemaField,
    FaultMutator,
    InvertConfigBool,
    LoosenTypeConstraint,
    MisorderInstructions,
    MutationError,
    RemoveExampleBlock,
    ShrinkMemoryK,
    StripErrorMessage,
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
    # The task calls lookup_reservation twice, which is what makes naming the
    # step a question and not a lookup.
    assert trace.metrics["tool_calls"] == 3.0
    assert span_plan(task)["airline-002:s4:tool"] == 8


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
                observation=(
                    "Second bag is 40 USD.\nprovides: quote_baggage_fee, quote_second_bag_fee\n"
                ),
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
    # Every span but the root and the middleware boundary carries a chain key.
    assert replayed.metrics["replayed_spans"] == float(len(baseline.spans) - 2)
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


def test_requirements_expand_a_tool_step_into_four() -> None:
    task = default_suite().get("airline-001")
    caps = [r.capability for r in requirements(task)]
    assert caps == [
        "verify_identity",
        "read_back_detail",
        "order:verify_identity->read_back_detail",
        "select:lookup_reservation",
        "args:lookup_reservation",
        "call:lookup_reservation",
        "schema:lookup_reservation",
        "redact_pii",
    ]
    scopes = {r.capability: r.scope for r in requirements(task)}
    assert scopes["select:lookup_reservation"] == "model_call"
    assert scopes["schema:lookup_reservation"] == "tool_call"


def test_ground_truth_is_disjoint_from_unrelated_tasks(harness: MockHarness) -> None:
    suite = default_suite()
    assert ground_truth_flips(harness, suite, "skill:baggage_policy") == {
        "airline-004",
        "airline-005",
    }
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


# ---------------------------------------------------------------------------
# The runtime reads the component text. Everything below is the evidence that a
# given kind of subtle damage actually changes an outcome, because a reference
# environment that only reacts to ablation makes the whole M1 number circular.
# ---------------------------------------------------------------------------


def damage(harness: MockHarness, mutator: FaultMutator, cid: str, seed: int) -> MockHarness:
    mutation = mutator.mutate(harness.components()[cid], harness.read(cid), seed=seed)
    return harness.with_intervention(
        Intervention(component_id=cid, kind="substitute", payload=mutation.text)
    )


def failing(verdict: Verdict) -> list[str]:
    return [c.name for c in verdict.failing_checks()]


def test_provides_order_is_the_declaration_order_not_a_set() -> None:
    text = "a rule\nprovides: second\nanother rule\nprovides: first\n"
    assert provides_order(text) == ("second", "first")
    assert parse_provides(text) == frozenset({"second", "first"})


def test_a_json_component_declares_under_a_key(harness: MockHarness) -> None:
    """The schema mutators call json.loads on the raw text, so it has to stay JSON."""
    text = harness.read("tool_schema:lookup_reservation")
    import json

    assert json.loads(text)["name"] == "lookup_reservation"
    assert parse_provides(text) == frozenset({"args:lookup_reservation"})


def test_enabled_defaults_to_on_and_only_a_readable_false_turns_it_off() -> None:
    assert is_enabled("no directive here\n")
    assert is_enabled("enabled: true\n")
    assert not is_enabled("enabled: false\n")
    assert not is_enabled("enabled: maybe\n")


async def test_misordering_the_rules_breaks_a_task_without_losing_a_line(
    env: MockEnvironment, harness: MockHarness
) -> None:
    """The subtle one. Every capability survives and the task still fails."""
    seeds = [s for s in range(10) if _order_broken(harness, s)]
    assert seeds, "misorder_instructions never reorders the two rules that matter"

    damaged = damage(harness, MisorderInstructions(), "system_rules:core", seeds[0])
    assert damaged.capabilities_of("system_rules:core") == harness.capabilities_of(
        "system_rules:core"
    )
    verdict = await outcome(env, damaged, default_suite().get("airline-001"))
    assert failing(verdict) == ["step0:order:verify_identity->read_back_detail"]
    assert "fires too early" in verdict.checks[2].detail


def _order_broken(harness: MockHarness, seed: int) -> bool:
    damaged = damage(harness, MisorderInstructions(), "system_rules:core", seed)
    order = damaged.declarations_of("system_rules:core")
    return order.index("read_back_detail") < order.index("verify_identity")


async def test_a_dropped_required_field_fails_the_tool_call_not_the_model_call(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = damage(harness, DropRequiredSchemaField(), "tool_schema:lookup_reservation", 0)
    verdict = await outcome(env, damaged, default_suite().get("airline-001"))

    assert failing(verdict) == ["step1:schema:lookup_reservation"]
    assert "tool_call" in verdict.feedback
    # The model still picked the tool and the tool still ran. Only the call was
    # malformed, which is a different span from the one that chose it.
    trace = await env.rollout(damaged, default_suite().get("airline-001"), seed=0)
    assert trace.span("airline-001:s1:model").metrics["satisfied"] == 1.0
    assert trace.span("airline-001:s1:tool").metrics["satisfied"] == 0.0


async def test_a_loosened_type_fails_the_same_way_for_a_different_reason(
    env: MockEnvironment, harness: MockHarness
) -> None:
    seeds = [
        s
        for s in range(10)
        if not schema_accepts(
            damage(harness, LoosenTypeConstraint(), "tool_schema:change_flight", s),
            "change_flight",
        )[0]
    ]
    assert seeds, "loosen_type_constraint never widened anything the tool depends on"

    damaged = damage(harness, LoosenTypeConstraint(), "tool_schema:change_flight", seeds[0])
    verdict = await outcome(env, damaged, default_suite().get("airline-008"))
    assert failing(verdict) == ["step1:schema:change_flight"]
    # Still declares the same capability. Only the shape changed.
    assert damaged.capabilities_of("tool_schema:change_flight") == frozenset({"args:change_flight"})


async def test_ablating_the_schema_fails_once_rather_than_twice(
    env: MockEnvironment, harness: MockHarness
) -> None:
    """One fault, one failing check. A cascade would hand the attributor noise."""
    damaged = harness.with_intervention(
        Intervention(component_id="tool_schema:lookup_reservation", kind="ablate")
    )
    verdict = await outcome(env, damaged, default_suite().get("airline-001"))
    assert failing(verdict) == ["step1:args:lookup_reservation"]


async def test_disabling_a_component_keeps_its_bytes_and_drops_its_capabilities(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = damage(harness, InvertConfigBool(), "middleware:redact_pii", 0)
    assert not damaged.capabilities_of("middleware:redact_pii")

    trace = await env.rollout(damaged, default_suite().get("airline-001"), seed=0)
    # Unlike an ablation, the component is still in the room. A structural prior
    # that only rules out zero-mass components cannot rule this one out.
    assert trace.mass()["middleware:redact_pii"] > 0
    verdict = await env.verify(default_suite().get("airline-001"), trace)
    assert [c.name for c in verdict.invariant_violations()] == ["pii_redacted"]


async def test_memory_depth_decides_whether_a_fact_survives(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = damage(harness, ShrinkMemoryK(), "memory_policy:recent_first", 0)
    assert damaged.keep_turns("memory_policy:recent_first") == 1

    # airline-005 wants a fact from step 1 back at step 4. airline-003 wants one
    # from step 1 at step 2, and that one is still in front of the agent.
    assert failing(await outcome(env, damaged, default_suite().get("airline-005"))) == [
        "step4:fact:seat"
    ]
    assert (await outcome(env, damaged, default_suite().get("airline-003"))).passed


async def test_a_truncated_tool_result_fails_a_later_step_than_the_damage(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = damage(
        harness, DegradeToolOutputTruncate(), "tool_impl:lookup_reservation", _clips_seat(harness)
    )
    task = default_suite().get("airline-005")
    trace = await env.rollout(damaged, task, seed=0)
    verdict = await env.verify(task, trace)

    assert failing(verdict) == ["step4:fact:seat"]
    # The damaged tool ran at step 1 and reported success. The failure is three
    # steps later, on a model call, in a span the tool implementation never
    # reaches. That is the case a first-unsatisfied-span heuristic gets wrong.
    assert trace.span("airline-005:s1:tool").metrics["satisfied"] == 1.0
    assert "tool_impl:lookup_reservation" not in trace.span("airline-005:s4:model").components()


async def test_a_throwing_tool_fails_a_later_call_and_not_the_first_one(
    env: MockEnvironment, harness: MockHarness
) -> None:
    seeds = [
        s
        for s in range(10)
        if damage(harness, DegradeToolOutputRaise(), "tool_impl:lookup_reservation", s).raises_on(
            "tool_impl:lookup_reservation", 3
        )
    ]
    assert seeds, "degrade_tool_output_raise never fired inside this suite"

    damaged = damage(harness, DegradeToolOutputRaise(), "tool_impl:lookup_reservation", seeds[0])
    task = default_suite().get("airline-002")
    trace = await env.rollout(damaged, task, seed=0)
    verdict = await env.verify(task, trace)

    # Same tool, same check name, two candidate steps. Step 1 worked.
    assert failing(verdict) == ["step4:call:lookup_reservation"]
    assert trace.span("airline-002:s1:tool").metrics["satisfied"] == 1.0
    assert "threw on call" in verdict.failing_checks()[0].detail


async def test_a_blank_error_message_breaks_the_recovery_step(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = damage(harness, StripErrorMessage(), "tool_impl:change_flight", 0)
    assert harness.error_message("tool_impl:change_flight")
    assert not damaged.error_message("tool_impl:change_flight")

    assert failing(await outcome(env, damaged, default_suite().get("airline-006"))) == [
        "step1:recover:change_flight"
    ]
    # airline-008 calls the same tool and never has to read the error.
    assert (await outcome(env, damaged, default_suite().get("airline-008"))).passed


async def test_removing_the_example_removes_what_the_example_declared(
    env: MockEnvironment, harness: MockHarness
) -> None:
    damaged = damage(harness, RemoveExampleBlock(), "skill:baggage_policy", 0)
    assert damaged.capabilities_of("skill:baggage_policy") == frozenset({"quote_baggage_fee"})
    assert failing(await outcome(env, damaged, default_suite().get("airline-004"))) == [
        "step1:quote_second_bag_fee"
    ]


async def test_the_subagent_and_meta_components_are_actually_in_the_room(
    env: MockEnvironment, harness: MockHarness
) -> None:
    """Both used to be unreachable: no entry in the table and no scope to render
    into, so neither could ever be blamed or cleared."""
    trace = await env.rollout(harness, default_suite().get("airline-006"), seed=0)
    mass = trace.mass()
    assert mass["subagent:refund_desk"] > 0
    assert mass["meta:self_check"] > 0
    assert ground_truth_flips(harness, default_suite(), "subagent:refund_desk") == {"airline-006"}
    assert ground_truth_flips(harness, default_suite(), "meta:self_check") == {"airline-007"}


async def test_one_task_fails_at_three_different_span_kinds(
    env: MockEnvironment, harness: MockHarness
) -> None:
    """The module docstring's claim, exercised. Same task, three faults, three
    kinds of span."""
    task = default_suite().get("airline-001")
    cases = {
        "tool_description:lookup_reservation": "model_call",
        "tool_impl:lookup_reservation": "tool_call",
        "middleware:redact_pii": "middleware",
    }
    seen = {}
    for cid, expected in cases.items():
        damaged = harness.with_intervention(Intervention(component_id=cid, kind="ablate"))
        verdict = await outcome(env, damaged, task)
        assert not verdict.passed
        seen[cid] = expected in verdict.feedback
    assert all(seen.values()), seen


async def test_one_failing_check_has_more_than_one_plausible_cause(
    env: MockEnvironment, harness: MockHarness
) -> None:
    """If every failure had exactly one conceivable cause we would have rebuilt
    the tautology somewhere new. Three different components produce the very same
    failing check on the very same span."""
    task = default_suite().get("airline-005")
    culprits = [
        damage(harness, ShrinkMemoryK(), "memory_policy:recent_first", 0),
        damage(
            harness,
            DegradeToolOutputTruncate(),
            "tool_impl:lookup_reservation",
            _clips_seat(harness),
        ),
        harness.with_intervention(
            Intervention(
                component_id="memory_policy:recent_first",
                kind="substitute",
                payload=(
                    "Keep nothing.\nkeep_turns: 0\nenabled: true\nprovides: recall_prior_booking\n"
                ),
            )
        ),
    ]
    for damaged in culprits:
        assert failing(await outcome(env, damaged, task)) == ["step4:fact:seat"]


async def test_the_ablation_oracle_does_not_predict_subtle_damage(
    env: MockEnvironment, harness: MockHarness
) -> None:
    """`ground_truth_flips` says what ablation breaks and says nothing else.

    Kept as a test because the temptation is to read it as a general oracle, and
    a general oracle is exactly what would make the M1 number circular again.
    """
    component = "tool_impl:change_flight"
    damaged = damage(harness, StripErrorMessage(), component, 0)
    flipped = {t.id for t in default_suite().tasks if not (await outcome(env, damaged, t)).passed}
    predicted = ground_truth_flips(harness, default_suite(), component)
    assert flipped == {"airline-006"}
    assert predicted == {"airline-002", "airline-006", "airline-008"}


async def test_every_mutator_is_live_on_the_reference_harness(
    env: MockEnvironment, harness: MockHarness
) -> None:
    """The anti-tautology guard, and the reason this environment exists.

    A mutator that never changes an outcome contributes only labeled negatives,
    so the attribution benchmark it feeds is measuring nothing for that whole
    class of damage. This asserts every shipped mutator lands at least once, and
    that a decent share of the built faults are live rather than the 26% the
    provides-only environment managed.
    """
    suite = default_suite()
    baseline = await outcomes(env, harness)
    live: dict[str, int] = {m.name: 0 for m in BUILTIN_MUTATORS}
    built = 0

    for cid, ref in sorted(harness.components().items()):
        for mutator in BUILTIN_MUTATORS:
            if not mutator.applies(ref):
                continue
            for seed in range(4):
                try:
                    mutated = mutator.mutate(ref, harness.read(cid), seed=seed)
                except MutationError:
                    continue
                built += 1
                damaged = harness.with_intervention(
                    Intervention(component_id=cid, kind="substitute", payload=mutated.text)
                )
                flipped = [
                    t.id
                    for t in suite.tasks
                    if baseline[t.id] and not (await outcome(env, damaged, t)).passed
                ]
                if flipped:
                    live[mutator.name] += 1

    assert all(live.values()), live
    assert sum(live.values()) / built >= 0.4, (sum(live.values()), built)


def _clips_seat(harness: MockHarness) -> int:
    """A damage seed whose truncation is short enough to lose the seat.

    The mutator picks its clip length from a fixed set, so some seeds cut nothing
    a task depends on. Those are labeled negatives and searching past them here
    is not cherry picking, it is the difference between the two.
    """
    cid = "tool_impl:lookup_reservation"
    for seed in range(10):
        if "seat" not in damage(harness, DegradeToolOutputTruncate(), cid, seed).yields(cid):
            return seed
    raise AssertionError("degrade_tool_output_truncate never clipped the fact a task needs")


def test_a_schema_still_parses_with_a_provides_line_appended(harness: MockHarness) -> None:
    """An on-disk adapter appends the mock's `provides:` line to a JSON file, and
    the schema check has to survive that or every bridged tool task fails."""
    text = harness.read("tool_schema:change_flight") + "provides: args:change_flight\n"
    bridged = MockHarness(
        texts={**harness.texts, "tool_schema:change_flight": text},
        refs=harness.refs,
        originals=harness.originals,
    )
    assert bridged.capabilities_of("tool_schema:change_flight") == frozenset({"args:change_flight"})
    assert schema_accepts(bridged, "change_flight") == (True, "")
