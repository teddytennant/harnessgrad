"""Fixtures for the attribution tests. One injected fault, four failing tasks."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from harnessgrad.env.mock import MockEnvironment, MockHarness, default_harness, default_suite
from harnessgrad.types import (
    ClusterSignature,
    ComponentKind,
    FailureCluster,
    FailureCode,
    Intervention,
    Task,
    TaskSuite,
    Trace,
    Verdict,
    mask_signature,
)

# Sole provider of select:lookup_reservation, so ablating it breaks every task
# that has to call that tool, and it breaks them at a model_call span.
FAULT = "tool_description:lookup_reservation"
FAULT_TASKS = ("airline-001", "airline-002", "airline-003", "airline-005")
FAILING_CHECK = "step1:select:lookup_reservation"


class FakeLLM:
    """Records what it was asked and replies from a fixed script."""

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    async def complete(self, *, system: str, user: str) -> str:
        self.calls.append((system, user))
        if not self.replies:
            raise AssertionError("fake llm ran out of scripted replies")
        return self.replies[0] if len(self.replies) == 1 else self.replies.pop(0)


def hypotheses_json(*pairs: tuple[str, float]) -> str:
    return json.dumps(
        {
            "hypotheses": [
                {"component_id": cid, "confidence": c, "rationale": "scripted"} for cid, c in pairs
            ]
        }
    )


@dataclass
class Scenario:
    env: MockEnvironment
    harness: MockHarness
    suite: TaskSuite
    cluster: FailureCluster
    traces: list[Trace] = field(default_factory=list)
    verdicts: dict[str, Verdict] = field(default_factory=dict)

    @property
    def universe(self) -> dict[str, ComponentKind]:
        return {cid: ref.kind for cid, ref in self.harness.components().items()}

    def task(self, task_id: str) -> Task:
        return self.suite.get(task_id)


@pytest.fixture
def suite() -> TaskSuite:
    return default_suite()


@pytest.fixture
def clean() -> MockHarness:
    return default_harness()


@pytest.fixture
def faulted(clean: MockHarness) -> MockHarness:
    return clean.with_intervention(Intervention(component_id=FAULT, kind="ablate"))


@pytest.fixture
def env(suite: TaskSuite) -> MockEnvironment:
    return MockEnvironment(suite)


@pytest.fixture
async def scenario(env: MockEnvironment, faulted: MockHarness, suite: TaskSuite) -> Scenario:
    traces: list[Trace] = []
    verdicts: dict[str, Verdict] = {}
    for task_id in FAULT_TASKS:
        task = suite.get(task_id)
        trace = await env.rollout(faulted, task, seed=0)
        verdict = await env.verify(task, trace)
        assert not verdict.passed, f"{task_id} should fail under the injected fault"
        traces.append(trace)
        verdicts[trace.trace_id] = verdict

    focus = traces[0].span(f"{FAULT_TASKS[0]}:s1:model")
    cluster = FailureCluster(
        id="cluster-lookup",
        code=FailureCode.TOOL_WRONG_SELECTION,
        signature=ClusterSignature(
            failing_check=FAILING_CHECK,
            terminal_span_kind="model_call",
            mask_signature=mask_signature(focus.components()),
        ),
        task_ids=list(FAULT_TASKS),
        trace_ids=[t.trace_id for t in traces],
        feedback_samples=[verdicts[t.trace_id].feedback for t in traces[:2]],
    )
    return Scenario(
        env=env, harness=faulted, suite=suite, cluster=cluster, traces=traces, verdicts=verdicts
    )
