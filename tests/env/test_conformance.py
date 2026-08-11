from collections.abc import Sequence

import pytest

from harnessgrad.env.conformance import (
    AdapterHonestyError,
    HonestyCheck,
    HonestyStatus,
    check_adapter_honesty,
    run_adapter_honesty_check,
)
from harnessgrad.env.mock import MockEnvironment, MockHarness, default_harness, default_suite
from harnessgrad.env.proxy import ProxyRecord, RecordingProxyEnvironment
from harnessgrad.types import (
    AttributionMethod,
    Check,
    ContextSegment,
    EnvCapabilities,
    Harness,
    ReplayPlan,
    Task,
    Trace,
    Verdict,
)


class BlanketProvenanceEnvironment:
    """The adapter this whole check exists to catch.

    It reports every component in the harness on every span, with well formed
    offsets, so nothing about it looks broken until you ablate something and the
    mask does not move.
    """

    def __init__(self, inner: MockEnvironment) -> None:
        self.inner = inner

    def capabilities(self) -> EnvCapabilities:
        return EnvCapabilities(
            name="blanket",
            supports_replay=True,
            deterministic=True,
            emits_provenance=True,
        )

    async def rollout(
        self,
        harness: Harness,
        task: Task,
        *,
        seed: int = 0,
        replay: ReplayPlan | None = None,
    ) -> Trace:
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        cids = sorted(harness.components())
        for span in trace.spans:
            if span.kind != "env":
                span.provenance = [
                    ContextSegment(i * 8, i * 8 + 8, cid) for i, cid in enumerate(cids)
                ]
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class InsensitiveEnvironment:
    """Scores everything as a pass, so no injected fault is ever visible."""

    def __init__(self, inner: MockEnvironment) -> None:
        self.inner = inner

    def capabilities(self) -> EnvCapabilities:
        return self.inner.capabilities()

    async def rollout(
        self,
        harness: Harness,
        task: Task,
        *,
        seed: int = 0,
        replay: ReplayPlan | None = None,
    ) -> Trace:
        return await self.inner.rollout(harness, task, seed=seed, replay=replay)

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return Verdict(reward=1.0, checks=[Check(name="always", passed=True)])


@pytest.fixture
def harness() -> MockHarness:
    return default_harness()


@pytest.fixture
def task() -> Task:
    return default_suite().get("airline-002")


def states(checks: Sequence[HonestyCheck], name: str) -> str:
    return next(c.state for c in checks if c.name == name)


async def test_a_provenance_emitting_adapter_is_honest(harness: MockHarness, task: Task) -> None:
    report = await check_adapter_honesty(MockEnvironment(), harness, task)
    assert report.status is HonestyStatus.HONEST, report.summary()
    assert report.max_method is AttributionMethod.CAUSAL
    assert report.component_id
    assert report.divergent_span_id
    assert not [c for c in report.checks if c.state == "fail"]
    report.raise_for_status()


async def test_a_pinned_fault_localizes_to_the_span_that_ran_the_tool(
    harness: MockHarness,
) -> None:
    task = default_suite().get("airline-001")
    report = await check_adapter_honesty(
        MockEnvironment(), harness, task, component_id="tool_impl:lookup_reservation"
    )
    assert report.status is HonestyStatus.HONEST, report.summary()
    assert report.divergent_span_id == "airline-001:s1:tool"
    assert states(report.checks, "failure_localizes_to_a_span") == "pass"


async def test_a_blanket_adapter_fails_loudly(harness: MockHarness, task: Task) -> None:
    env = BlanketProvenanceEnvironment(MockEnvironment())
    report = await check_adapter_honesty(env, harness, task)
    assert report.status is HonestyStatus.DISHONEST
    failed = {c.name for c in report.checks if c.state == "fail"}
    assert "mask_is_narrower_than_the_harness" in failed
    assert "fault_removes_its_own_bytes" in failed
    assert "failure_localizes_to_a_span" in failed
    assert "mask_varies_across_span_kinds" in failed
    # It still emits well formed offsets, which is exactly why pass rate never catches it.
    assert states(report.checks, "offsets_index_the_request") == "pass"
    with pytest.raises(AdapterHonestyError):
        report.raise_for_status()


async def test_an_insensitive_suite_is_reported_not_swallowed(
    harness: MockHarness, task: Task
) -> None:
    report = await check_adapter_honesty(InsensitiveEnvironment(MockEnvironment()), harness, task)
    assert report.status is HonestyStatus.DISHONEST
    assert states(report.checks, "fault_is_observable") == "fail"


async def test_a_recording_proxy_is_degraded_and_says_so(harness: MockHarness, task: Task) -> None:
    env = RecordingProxyEnvironment({task.id: [ProxyRecord(task_id=task.id, t=1)]})
    report = await check_adapter_honesty(env, harness, task)
    assert report.status is HonestyStatus.DEGRADED
    assert report.max_method is AttributionMethod.REFLECTIVE
    assert "reflective" in report.checks[0].detail
    report.raise_for_status()
    with pytest.raises(AdapterHonestyError):
        report.raise_for_status(allow_degraded=False)


def test_the_sync_entry_point_init_calls(harness: MockHarness) -> None:
    report = run_adapter_honesty_check(
        MockEnvironment(), harness, default_suite().get("airline-004")
    )
    assert report.status is HonestyStatus.HONEST, report.summary()
    assert "honest" in report.summary()


async def test_a_prose_only_task_skips_the_cross_kind_check(harness: MockHarness) -> None:
    # airline-004 never calls a tool, so there is nothing to compare model spans to.
    report = await check_adapter_honesty(
        MockEnvironment(), harness, default_suite().get("airline-004")
    )
    assert states(report.checks, "mask_varies_across_span_kinds") == "skip"
    assert report.status is HonestyStatus.HONEST
