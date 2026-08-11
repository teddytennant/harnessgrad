import pytest
from pydantic import ValidationError

from harnessgrad.env.capabilities import (
    AttestedEnvironment,
    CapabilityError,
    attest,
    audit_attributions,
    best_available_method,
    capability_summary,
    permitted_methods,
    require_attributions_honest,
    require_method,
    supports_intervention,
)
from harnessgrad.env.mock import MockEnvironment, MockHarness, default_harness, default_suite
from harnessgrad.types import (
    Attribution,
    AttributionEvidence,
    AttributionMethod,
    EnvCapabilities,
    Environment,
    Harness,
    ReplayPlan,
    Span,
    SpanInjection,
    Task,
    Trace,
    Verdict,
)

FULL = EnvCapabilities(
    name="full",
    supports_replay=True,
    supports_span_injection=True,
    deterministic=True,
    emits_provenance=True,
)
PROVENANCE_ONLY = EnvCapabilities(name="structural", emits_provenance=True)
BARE = EnvCapabilities(name="proxy")


class StubEnvironment:
    """Declares whatever caps it is handed and returns whatever trace it is handed."""

    def __init__(self, caps: EnvCapabilities, trace: Trace) -> None:
        self.caps = caps
        self.trace = trace
        self.calls = 0

    def capabilities(self) -> EnvCapabilities:
        return self.caps

    async def rollout(
        self,
        harness: Harness,
        task: Task,
        *,
        seed: int = 0,
        replay: ReplayPlan | None = None,
    ) -> Trace:
        self.calls += 1
        return self.trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return Verdict(reward=1.0)


@pytest.fixture
def harness() -> MockHarness:
    return default_harness()


@pytest.fixture
def task() -> Task:
    return default_suite().get("airline-001")


def test_permitted_methods_track_the_declaration() -> None:
    assert permitted_methods(FULL) == frozenset(AttributionMethod)
    assert permitted_methods(PROVENANCE_ONLY) == {
        AttributionMethod.STRUCTURAL,
        AttributionMethod.REFLECTIVE,
    }
    assert permitted_methods(BARE) == {AttributionMethod.REFLECTIVE}


def test_best_available_method_is_the_strongest_permitted() -> None:
    assert best_available_method(FULL) is AttributionMethod.CAUSAL
    assert best_available_method(PROVENANCE_ONLY) is AttributionMethod.STRUCTURAL
    assert best_available_method(BARE) is AttributionMethod.REFLECTIVE


def test_perturb_needs_span_injection() -> None:
    assert supports_intervention(FULL, "perturb")
    assert not supports_intervention(PROVENANCE_ONLY, "perturb")
    for kind in ("ablate", "restore", "substitute"):
        assert supports_intervention(BARE, kind)


def test_require_method_names_the_ceiling() -> None:
    require_method(FULL, AttributionMethod.CAUSAL)
    with pytest.raises(CapabilityError, match="strongest it declared is reflective"):
        require_method(BARE, AttributionMethod.CAUSAL)


def test_attest_stamps_the_method_that_ran() -> None:
    evidence = attest(PROVENANCE_ONLY, AttributionMethod.STRUCTURAL, provenance_bytes=340)
    assert evidence.method is AttributionMethod.STRUCTURAL
    assert evidence.provenance_bytes == 340


def test_attest_refuses_to_launder_a_guess_into_a_measurement() -> None:
    with pytest.raises(CapabilityError):
        attest(PROVENANCE_ONLY, AttributionMethod.CAUSAL, flip_rate=1.0)


def test_causal_evidence_still_needs_a_flip_rate() -> None:
    with pytest.raises(ValidationError):
        attest(FULL, AttributionMethod.CAUSAL)


def test_audit_catches_an_overclaiming_attribution() -> None:
    claim = Attribution(
        cluster_id="c1",
        component_id="skill:refund_policy",
        score=0.9,
        evidence=AttributionEvidence(method=AttributionMethod.CAUSAL, flip_rate=0.8),
    )
    honest = Attribution(
        cluster_id="c1",
        component_id="system_rules:core",
        score=0.4,
        evidence=AttributionEvidence(method=AttributionMethod.REFLECTIVE),
    )
    assert audit_attributions([claim, honest], BARE) == [
        "c1/skill:refund_policy claims causal on environment 'proxy', which supports reflective"
    ]
    assert audit_attributions([claim, honest], FULL) == []
    with pytest.raises(CapabilityError):
        require_attributions_honest([claim], BARE)
    require_attributions_honest([claim, honest], FULL)


def test_capability_summary_reads() -> None:
    assert capability_summary(FULL) == (
        "full: replay, span_injection, deterministic, provenance; "
        "max attribution method causal; parallel 1"
    )
    assert "none" in capability_summary(BARE)


async def test_attested_environment_passes_a_healthy_rollout_through(
    harness: MockHarness, task: Task
) -> None:
    env = AttestedEnvironment(MockEnvironment())
    assert isinstance(env, Environment)
    trace = await env.rollout(harness, task, seed=0)
    assert trace.task_id == task.id
    assert (await env.verify(task, trace)).passed
    assert env.capabilities().supports_replay


async def test_attested_environment_rejects_replay_the_adapter_cannot_do(
    harness: MockHarness, task: Task
) -> None:
    inner = StubEnvironment(BARE, Trace(trace_id="t", task_id=task.id, harness_ref=""))
    env = AttestedEnvironment(inner)
    plan = ReplayPlan(source_trace_id="t", responses={"h": {"ok": True}})
    with pytest.raises(CapabilityError, match="does not support replay"):
        await env.rollout(harness, task, seed=0, replay=plan)
    assert inner.calls == 0


async def test_attested_environment_rejects_injection_the_adapter_cannot_do(
    harness: MockHarness, task: Task
) -> None:
    caps = EnvCapabilities(name="replay-only", supports_replay=True)
    inner = StubEnvironment(caps, Trace(trace_id="t", task_id=task.id, harness_ref=""))
    env = AttestedEnvironment(inner)
    plan = ReplayPlan(
        source_trace_id="t",
        injections=[SpanInjection(at_span="x", observation="y")],
    )
    with pytest.raises(CapabilityError, match="span injection"):
        await env.rollout(harness, task, seed=0, replay=plan)


async def test_attested_environment_catches_a_provenance_claim_it_did_not_keep(
    harness: MockHarness, task: Task
) -> None:
    bare_trace = Trace(
        trace_id="t",
        task_id=task.id,
        harness_ref="",
        spans=[Span(span_id="s", t=0, kind="model_call")],
    )
    env = AttestedEnvironment(StubEnvironment(PROVENANCE_ONLY, bare_trace))
    with pytest.raises(CapabilityError, match="declares provenance but trace"):
        await env.rollout(harness, task, seed=0)


async def test_an_empty_replay_plan_is_not_a_replay(harness: MockHarness, task: Task) -> None:
    trace = Trace(trace_id="t", task_id=task.id, harness_ref="")
    env = AttestedEnvironment(StubEnvironment(BARE, trace))
    assert await env.rollout(harness, task, seed=0, replay=ReplayPlan(source_trace_id="t"))
