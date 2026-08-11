from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from harnessgrad.types import (
    MIN_CLUSTER_SUPPORT,
    Attribution,
    AttributionEvidence,
    AttributionMethod,
    Check,
    ClusterSignature,
    ComponentKind,
    ComponentRef,
    ContextSegment,
    Contract,
    EnvCapabilities,
    FailureCluster,
    FailureCode,
    FlipProvenance,
    FlipRecord,
    Gradient,
    InjectedFault,
    Intervention,
    MutatorKind,
    ProbeBudget,
    ProbeResult,
    ReplayPlan,
    Span,
    SpanInjection,
    Split,
    Task,
    TaskSuite,
    Trace,
    TraceSlice,
    Verdict,
    mask_signature,
    sign_verdict,
    verify_verdict,
)


def contract() -> Contract:
    return Contract(signature=None, json_schema=None, invariants=[], max_tokens=100)


def test_component_kind_has_ten_kinds() -> None:
    assert len(list(ComponentKind)) == 10
    assert ComponentKind.META.value == "meta"
    assert len({k.value for k in ComponentKind}) == 10


def test_component_ref_requires_kind_prefixed_id() -> None:
    ref = ComponentRef(
        id="tool_description:lookup_reservation",
        kind=ComponentKind.TOOL_DESCRIPTION,
        path=Path("a.md"),
        contract=contract(),
    )
    assert ref.name == "lookup_reservation"
    assert ComponentRef.make_id(ComponentKind.SKILL, "baggage") == "skill:baggage"


@pytest.mark.parametrize("bad", ["lookup_reservation", "skill:", ":x"])
def test_component_ref_rejects_malformed_id(bad: str) -> None:
    with pytest.raises(ValueError):
        ComponentRef(id=bad, kind=ComponentKind.SKILL, path=Path("a.md"), contract=contract())


def test_component_ref_rejects_mismatched_prefix() -> None:
    with pytest.raises(ValueError):
        ComponentRef(
            id="skill:x", kind=ComponentKind.ROUTER, path=Path("a.md"), contract=contract()
        )


def test_context_segment_validation() -> None:
    assert ContextSegment(0, 10, "skill:x").length == 10
    with pytest.raises(ValueError):
        ContextSegment(-1, 4, "skill:x")
    with pytest.raises(ValueError):
        ContextSegment(9, 4, "skill:x")


def span_with(*segments: ContextSegment) -> Span:
    return Span(span_id="s", t=1, kind="model_call", provenance=list(segments))


def test_mass_is_empty_without_provenance() -> None:
    assert span_with().mass() == {}


def test_mass_counts_disjoint_segments() -> None:
    mass = span_with(
        ContextSegment(0, 10, "a"), ContextSegment(20, 25, "a"), ContextSegment(10, 20, "b")
    ).mass()
    assert mass == {"a": 15, "b": 10}


def test_mass_merges_adjacent_segments_of_one_component() -> None:
    mass = span_with(ContextSegment(0, 10, "a"), ContextSegment(10, 30, "a")).mass()
    assert mass == {"a": 30}


def test_mass_counts_overlapping_bytes_once_per_component() -> None:
    mass = span_with(
        ContextSegment(0, 10, "a"), ContextSegment(5, 20, "a"), ContextSegment(8, 12, "a")
    ).mass()
    assert mass == {"a": 20}


def test_mass_counts_shared_bytes_for_every_component_present() -> None:
    # Both components were in the room for bytes 0..10, so both are charged for them.
    mass = span_with(ContextSegment(0, 10, "a"), ContextSegment(0, 10, "b")).mass()
    assert mass == {"a": 10, "b": 10}


def test_mass_ignores_a_fully_contained_segment() -> None:
    mass = span_with(ContextSegment(0, 100, "a"), ContextSegment(40, 50, "a")).mass()
    assert mass == {"a": 100}


def test_zero_length_segment_contributes_nothing() -> None:
    assert span_with(ContextSegment(7, 7, "a")).mass() == {"a": 0}


def test_span_round_trips() -> None:
    span = Span(
        span_id="s1",
        parent_id=None,
        t=3,
        kind="tool_call",
        provenance=[ContextSegment(0, 4, "tool_impl:x")],
        request={"prompt": "hi"},
        response={"ok": True},
        prefix_hash="deadbeef",
        metrics={"bytes": 4.0},
    )
    again = Span.model_validate_json(span.model_dump_json())
    assert again == span
    assert again.mass() == {"tool_impl:x": 4}


def test_span_rejects_unknown_kind_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Span(span_id="s", t=0, kind="not_a_kind")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Span(span_id="s", t=0, kind="env", nonsense=1)  # type: ignore[call-arg]


def sample_trace() -> Trace:
    return Trace(
        trace_id="tr",
        task_id="t1",
        harness_ref="abc",
        spans=[
            Span(span_id="root", t=0, kind="env"),
            Span(
                span_id="m0",
                parent_id="root",
                t=1,
                kind="model_call",
                provenance=[ContextSegment(0, 30, "system_rules:core")],
            ),
            Span(
                span_id="c0",
                parent_id="m0",
                t=2,
                kind="tool_call",
                provenance=[ContextSegment(0, 12, "tool_impl:x")],
            ),
            Span(span_id="m1", parent_id="root", t=3, kind="model_call"),
        ],
    )


def test_trace_navigation() -> None:
    trace = sample_trace()
    assert [s.span_id for s in trace.ordered()] == ["root", "m0", "c0", "m1"]
    assert [s.span_id for s in trace.causal_path("c0")] == ["root", "m0", "c0"]
    assert [s.span_id for s in trace.children("root")] == ["m0", "m1"]
    assert [s.span_id for s in trace.siblings("m0")] == ["m1"]
    assert trace.mass() == {"system_rules:core": 30, "tool_impl:x": 12}
    with pytest.raises(KeyError):
        trace.span("nope")


def test_trace_rejects_duplicate_span_ids() -> None:
    with pytest.raises(ValidationError):
        Trace(
            trace_id="tr",
            task_id="t",
            harness_ref="a",
            spans=[Span(span_id="s", t=0, kind="env"), Span(span_id="s", t=1, kind="env")],
        )


def test_trace_round_trips() -> None:
    trace = sample_trace()
    assert Trace.model_validate_json(trace.model_dump_json()) == trace


def test_trace_slice_round_trips() -> None:
    sl = TraceSlice(
        trace_id="tr",
        task_id="t1",
        focus_span_id="c0",
        spans=sample_trace().spans[:2],
        components=["system_rules:core"],
        mass={"system_rules:core": 30},
        failing_checks=["step0:verify_identity"],
    )
    assert TraceSlice.model_validate_json(sl.model_dump_json()) == sl


def test_verdict_pass_and_failing_checks() -> None:
    verdict = Verdict(
        reward=0.5,
        checks=[
            Check(name="a", passed=True),
            Check(name="b", passed=False, severity="task"),
            Check(name="c", passed=False, severity="soft"),
        ],
    )
    assert verdict.passed is False
    assert [c.name for c in verdict.failing_checks()] == ["b", "c"]
    assert verdict.invariant_violations() == []
    soft_only = Verdict(reward=1.0, checks=[Check(name="c", passed=False, severity="soft")])
    assert soft_only.passed is True


def test_verdict_signature_round_trip_and_tamper_detection() -> None:
    key = b"run-key"
    verdict = Verdict(reward=1.0, feedback="fine", checks=[Check(name="a", passed=True)])
    signed = sign_verdict(verdict, key)
    assert signed.signature
    assert verify_verdict(signed, key)
    assert not verify_verdict(signed, b"other-key")
    forged = signed.model_copy(update={"reward": 0.0})
    assert not verify_verdict(forged, key)


def test_verdict_signature_is_not_part_of_the_payload() -> None:
    verdict = Verdict(reward=1.0)
    assert (
        verdict.unsigned_payload()
        == verdict.model_copy(update={"signature": "zzz"}).unsigned_payload()
    )


def test_task_suite_lookup_and_splits() -> None:
    suite = TaskSuite(
        name="s",
        tasks=[
            Task(id="a", prompt="p", split=Split.TRAIN),
            Task(id="b", prompt="q", split=Split.DEV),
        ],
    )
    assert len(suite) == 2
    assert suite.get("b").split is Split.DEV
    assert [t.id for t in suite.by_split(Split.TRAIN)] == ["a"]
    with pytest.raises(KeyError):
        suite.get("missing")


def test_task_suite_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError):
        TaskSuite(name="s", tasks=[Task(id="a", prompt="p"), Task(id="a", prompt="q")])


def test_split_has_four_pools() -> None:
    assert {s.value for s in Split} == {"train", "probe_anchor", "dev", "test"}


def test_env_capabilities_defaults_are_pessimistic() -> None:
    caps = EnvCapabilities(name="x")
    assert not caps.supports_replay
    assert not caps.emits_provenance


def test_replay_plan_stops_at_the_divergence_point() -> None:
    plan = ReplayPlan(
        source_trace_id="tr",
        responses={"h1": {"content": "a"}},
        diverge_after_t=2,
        injections=[SpanInjection(at_span="m0", observation="provides: x")],
    )
    assert plan.response_for("h1", 2) == {"content": "a"}
    assert plan.response_for("h1", 3) is None
    assert plan.response_for("unknown", 1) is None
    assert ReplayPlan.model_validate_json(plan.model_dump_json()) == plan


def test_intervention_kinds() -> None:
    assert Intervention(component_id="skill:x", kind="ablate").payload is None
    assert Intervention(component_id="skill:x", kind="restore").kind == "restore"
    sub = Intervention(component_id="skill:x", kind="substitute", payload="new text")
    perturb = Intervention(
        component_id="skill:x", kind="perturb", payload="provides: y", at_span="m0"
    )
    assert sub.key != perturb.key
    assert Intervention(component_id="skill:x", kind="ablate").key.startswith("ablate:skill:x")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "substitute"},
        {"kind": "perturb", "payload": "text"},
        {"kind": "perturb", "at_span": "m0"},
        {"kind": "ablate", "payload": "text"},
    ],
)
def test_intervention_rejects_incoherent_payloads(kwargs: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        Intervention(component_id="skill:x", **kwargs)  # type: ignore[arg-type]


def test_probe_budget_validation() -> None:
    budget = ProbeBudget()
    assert budget.min_seeds <= budget.max_seeds_per_intervention
    with pytest.raises(ValueError):
        ProbeBudget(min_seeds=9, max_seeds_per_intervention=2)
    with pytest.raises(ValueError):
        ProbeBudget(alpha=1.5)


def test_probe_result_flip() -> None:
    result = ProbeResult(
        intervention=Intervention(component_id="skill:x", kind="ablate"),
        task_id="t1",
        seed=0,
        baseline_passed=True,
        probe_passed=False,
        baseline_reward=1.0,
        probe_reward=0.0,
    )
    assert result.flipped
    assert ProbeResult.model_validate_json(result.model_dump_json()) == result


def test_failure_code_ontology() -> None:
    codes = list(FailureCode)
    assert 20 <= len(codes) <= 32
    assert len({c.value for c in codes}) == len(codes)
    assert FailureCode.TOOL_SCHEMA_AMBIGUOUS.family == "tool"
    assert FailureCode.PLAN_PREMATURE_FINALIZATION.value == "plan.premature_finalization"
    assert FailureCode.CLAIM_UNSUPPORTED.family == "claim"
    assert FailureCode.DELEGATION_CONTEXT_LOSS.family == "delegation"
    assert FailureCode.CONTEXT_NEEDED_FACT_EVICTED.family == "context"


def test_mask_signature_ignores_order_and_repeats() -> None:
    assert mask_signature(["b", "a"]) == mask_signature(["a", "b", "a"])
    assert mask_signature(["a"]) != mask_signature(["a", "b"])


def cluster(task_ids: list[str]) -> FailureCluster:
    return FailureCluster(
        id="c1",
        code=FailureCode.TOOL_SCHEMA_AMBIGUOUS,
        signature=ClusterSignature("step1:args", "tool_call", mask_signature(["tool_schema:x"])),
        task_ids=task_ids,
        trace_ids=[f"tr-{t}" for t in task_ids],
        mass={"tool_schema:x": 120},
    )


def test_cluster_support_counts_distinct_tasks() -> None:
    assert cluster(["a", "a", "a"]).support == 1
    assert not cluster(["a", "a", "a"]).clears_consensus()
    assert cluster(["a", "b", "c"]).clears_consensus()
    assert cluster(["a", "b", "c"]).signature.key.startswith("step1:args|tool_call|")


def test_cluster_round_trips() -> None:
    c = cluster(["a", "b", "c"])
    assert FailureCluster.model_validate_json(c.model_dump_json()) == c


def test_causal_evidence_must_carry_a_flip_rate() -> None:
    with pytest.raises(ValidationError):
        AttributionEvidence(method=AttributionMethod.CAUSAL)
    ok = AttributionEvidence(method=AttributionMethod.CAUSAL, flip_rate=0.8, n_probes=5)
    assert ok.method is AttributionMethod.CAUSAL


def test_attribution_records_the_method_that_ran() -> None:
    attr = Attribution(
        cluster_id="c1",
        component_id="tool_schema:x",
        score=0.7,
        rank=1,
        evidence=AttributionEvidence(method=AttributionMethod.STRUCTURAL, provenance_bytes=340),
    )
    assert attr.evidence.method is AttributionMethod.STRUCTURAL
    assert Attribution.model_validate_json(attr.model_dump_json()) == attr


def gradient(support: list[str]) -> Gradient:
    return Gradient(
        cluster_id="c1",
        code=FailureCode.TOOL_SCHEMA_AMBIGUOUS,
        component_id="tool_schema:x",
        credit=0.6,
        ci_low=0.2,
        ci_high=0.9,
        support=support,
        evidence=AttributionEvidence(method=AttributionMethod.CAUSAL, flip_rate=0.6),
        exonerated=["system_rules:core"],
    )


def test_gradient_needs_consensus_support() -> None:
    g = gradient(["a", "b", "c"])
    assert g.significant
    assert len(g.support) >= MIN_CLUSTER_SUPPORT
    with pytest.raises(ValidationError):
        gradient(["a", "b"])
    with pytest.raises(ValidationError):
        gradient(["a", "a", "a"])


def test_gradient_rejects_inverted_interval() -> None:
    with pytest.raises(ValidationError):
        Gradient(
            cluster_id="c1",
            code=FailureCode.UNKNOWN,
            component_id="skill:x",
            credit=0.1,
            ci_low=0.5,
            ci_high=0.1,
            support=["a", "b", "c"],
            evidence=AttributionEvidence(method=AttributionMethod.STRUCTURAL),
        )


def test_gradient_round_trips() -> None:
    g = gradient(["a", "b", "c"])
    assert Gradient.model_validate_json(g.model_dump_json()) == g


def flip(before: bool, after: bool) -> FlipRecord:
    return FlipRecord(
        id="f1",
        provenance=FlipProvenance.INJECTION,
        component_id="tool_impl:x",
        component_kind=ComponentKind.TOOL_IMPL,
        intervention_kind="ablate",
        task_id="t1",
        split=Split.TRAIN,
        harness_ref="abc",
        before_passed=before,
        after_passed=after,
    )


def test_flip_direction() -> None:
    assert flip(True, False).direction == "regression"
    assert flip(False, True).direction == "fix"
    assert flip(True, True).direction == "none"
    assert not flip(True, True).flipped


def test_flip_provenance_has_three_sources() -> None:
    assert {p.value for p in FlipProvenance} == {"injection", "probe", "trial"}


def test_flip_record_round_trips() -> None:
    record = flip(True, False)
    again = FlipRecord.model_validate_json(record.model_dump_json())
    assert again.id == record.id
    assert isinstance(again.created_at, datetime)
    assert again.direction == "regression"


def test_injected_fault_carries_ground_truth() -> None:
    fault = InjectedFault(
        fault_id="fi-1",
        component_id="tool_description:lookup_reservation",
        mutator=MutatorKind.TRUNCATE_DESCRIPTION,
        expected_flips=["airline-001"],
    )
    assert InjectedFault.model_validate_json(fault.model_dump_json()) == fault
    assert len(list(MutatorKind)) == 9
