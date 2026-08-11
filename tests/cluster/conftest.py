from collections.abc import Sequence

import pytest

from harnessgrad.cluster import FailureObservation
from harnessgrad.env.mock import (
    MockEnvironment,
    MockHarness,
    default_harness,
    default_suite,
)
from harnessgrad.types import (
    ClusterSignature,
    Intervention,
    Task,
    TaskSuite,
    Trace,
    Verdict,
)


@pytest.fixture
def harness() -> MockHarness:
    return default_harness()


@pytest.fixture
def suite() -> TaskSuite:
    return default_suite()


@pytest.fixture
def env(suite: TaskSuite) -> MockEnvironment:
    return MockEnvironment(suite)


async def episodes(
    env: MockEnvironment, harness: MockHarness, suite: TaskSuite, seed: int = 0
) -> list[tuple[Task, Trace, Verdict]]:
    out: list[tuple[Task, Trace, Verdict]] = []
    for task in suite.tasks:
        trace = await env.rollout(harness, task, seed=seed)
        out.append((task, trace, await env.verify(task, trace)))
    return out


def ablated(harness: MockHarness, component_id: str) -> MockHarness:
    return harness.with_intervention(Intervention(component_id, "ablate"))


def observation(
    task_id: str,
    feedback: str,
    *,
    domain: str = "airline",
    check: str = "step1:select:lookup_reservation",
    kind: str = "model_call",
    mask: str = "mask0000",
    mass: Sequence[tuple[str, int]] = (),
    trace_id: str = "",
) -> FailureObservation:
    """A hand built observation, for the cases the mock does not naturally produce."""
    signature = ClusterSignature(
        failing_check=check,
        terminal_span_kind=kind,  # type: ignore[arg-type]
        mask_signature=mask,
    )
    return FailureObservation(
        task_id=task_id,
        trace_id=trace_id or f"trace-{task_id}",
        domain=domain,
        signature=signature,
        feedback=feedback,
        failing_checks=(check,),
        mass=dict(mass),
    )
