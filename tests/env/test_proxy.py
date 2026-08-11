from datetime import UTC, datetime
from pathlib import Path

import pytest

from harnessgrad.env.capabilities import CapabilityError, best_available_method
from harnessgrad.env.mock import MockHarness, default_harness, default_suite
from harnessgrad.env.proxy import (
    JsonlRecordStore,
    LiteLLMRecorder,
    ProxyRecord,
    RecordingProxyEnvironment,
    record_from_litellm,
    trace_from_records,
)
from harnessgrad.types import AttributionMethod, Environment, Task, Trace, Verdict


class FakeResponse:
    """Stands in for a provider response object with a pydantic style dump."""

    def model_dump(self) -> dict[str, object]:
        return {"choices": [{"message": {"content": "hello"}}]}


@pytest.fixture
def harness() -> MockHarness:
    return default_harness()


@pytest.fixture
def task() -> Task:
    return default_suite().get("airline-001")


def kwargs_for(task_id: str) -> dict[str, object]:
    return {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_params": {"metadata": {"task_id": task_id}},
    }


def test_record_from_litellm_pulls_the_task_id_out_of_metadata() -> None:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    end = datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC)
    record = record_from_litellm(kwargs_for("airline-001"), FakeResponse(), start, end)
    assert record.task_id == "airline-001"
    assert record.model == "gpt-4o-mini"
    assert record.request["messages"][0]["content"] == "hi"
    assert record.response["choices"][0]["message"]["content"] == "hello"
    assert record.latency_ms == 2000.0


def test_record_from_litellm_survives_a_response_it_does_not_understand() -> None:
    record = record_from_litellm({"model": "m"}, object(), task_id="t")
    assert record.task_id == "t"
    assert "repr" in record.response
    assert record.latency_ms == 0.0


def test_recorder_numbers_calls_per_task() -> None:
    seen: list[ProxyRecord] = []
    recorder = LiteLLMRecorder(seen.append)
    recorder.on_success(kwargs_for("a"), FakeResponse())
    recorder.on_success(kwargs_for("b"), FakeResponse())
    recorder.on_success(kwargs_for("a"), FakeResponse())
    assert [(r.task_id, r.t) for r in seen] == [("a", 1), ("b", 1), ("a", 2)]


def test_store_roundtrips_and_groups(tmp_path: Path) -> None:
    store = JsonlRecordStore(tmp_path / "runs" / "calls.jsonl")
    assert store.read_all() == []
    store.append(ProxyRecord(task_id="a", t=2, model="m"))
    store.append(ProxyRecord(task_id="a", t=1, model="m"))
    store.append(ProxyRecord(task_id="b", t=1, model="m"))
    grouped = store.by_task()
    assert [r.t for r in grouped["a"]] == [1, 2]
    assert list(grouped) == ["a", "b"]


def test_a_proxy_trace_carries_no_provenance() -> None:
    records = [ProxyRecord(task_id="a", t=1), ProxyRecord(task_id="a", t=2)]
    trace = trace_from_records(records, task_id="a", harness_ref="deadbeef")
    assert [s.span_id for s in trace.ordered()] == ["a:root", "a:call1", "a:call2"]
    # The structural prior is empty here, and that is the honest answer.
    assert trace.mass() == {}
    assert trace.metrics["model_calls"] == 2.0
    assert all(s.prefix_hash for s in trace.spans if s.kind == "model_call")


def test_proxy_capabilities_cap_attribution_at_reflective() -> None:
    env = RecordingProxyEnvironment()
    assert isinstance(env, Environment)
    caps = env.capabilities()
    assert not caps.emits_provenance
    assert not caps.supports_replay
    assert best_available_method(caps) is AttributionMethod.REFLECTIVE


async def test_proxy_serves_what_it_recorded(harness: MockHarness, task: Task) -> None:
    env = RecordingProxyEnvironment()
    env.add([ProxyRecord(task_id=task.id, t=1, model="m")])
    trace = await env.rollout(harness, task, seed=3)
    assert isinstance(trace, Trace)
    assert trace.trace_id == f"proxy:{task.id}:3"
    assert trace.harness_ref == harness.git_ref()


async def test_proxy_refuses_replay_and_unknown_tasks(harness: MockHarness, task: Task) -> None:
    from harnessgrad.types import ReplayPlan

    env = RecordingProxyEnvironment({task.id: [ProxyRecord(task_id=task.id, t=1)]})
    with pytest.raises(CapabilityError, match="replays nothing"):
        await env.rollout(harness, task, seed=0, replay=ReplayPlan(source_trace_id="x"))
    with pytest.raises(KeyError):
        await env.rollout(harness, default_suite().get("airline-003"), seed=0)


async def test_proxy_needs_an_injected_verifier(harness: MockHarness, task: Task) -> None:
    env = RecordingProxyEnvironment({task.id: [ProxyRecord(task_id=task.id, t=1)]})
    trace = await env.rollout(harness, task, seed=0)
    with pytest.raises(CapabilityError, match="no verifier"):
        await env.verify(task, trace)

    def scored(task: Task, trace: Trace) -> Verdict:
        return Verdict(reward=float(len(trace.spans)))

    env.verifier = scored
    assert (await env.verify(task, trace)).reward == 2.0


def test_from_store_builds_the_task_index(tmp_path: Path) -> None:
    store = JsonlRecordStore(tmp_path / "calls.jsonl")
    store.append(ProxyRecord(task_id="a", t=1))
    env = RecordingProxyEnvironment.from_store(store, name="recorded")
    assert env.capabilities().name == "recorded"
    assert list(env.records) == ["a"]
