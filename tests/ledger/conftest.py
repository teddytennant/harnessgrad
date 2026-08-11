from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from harnessgrad.env.mock import MockEnvironment, MockHarness, default_harness, default_suite
from harnessgrad.ledger import Ledger, Store
from harnessgrad.types import (
    ComponentKind,
    FlipProvenance,
    FlipRecord,
    Intervention,
    InterventionKind,
    ProbeResult,
    Split,
    TaskSuite,
    Trace,
    Verdict,
)

HMAC_KEY = b"m1-test-key"


@pytest.fixture
def harness() -> MockHarness:
    return default_harness()


@pytest.fixture
def suite() -> TaskSuite:
    return default_suite()


@pytest.fixture
def env(suite: TaskSuite) -> MockEnvironment:
    return MockEnvironment(suite, hmac_key=HMAC_KEY)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    with Store(tmp_path / "public", hmac_key=HMAC_KEY) as s:
        yield s


@pytest.fixture
def ledger(tmp_path: Path) -> Iterator[Ledger]:
    with Ledger(
        tmp_path / "ledger",
        run_id="run-a",
        hmac_key=HMAC_KEY,
        private_access=True,
    ) as led:
        yield led


async def rollout(env: MockEnvironment, harness: MockHarness, task_id: str, seed: int = 0) -> Trace:
    return await env.rollout(harness, env.suite.get(task_id), seed=seed)


async def verdict_for(env: MockEnvironment, trace: Trace) -> Verdict:
    return await env.verify(env.suite.get(trace.task_id), trace)


def flip(
    *,
    fid: str,
    component_id: str = "tool_description:lookup_reservation",
    task_id: str = "airline-001",
    before: bool = True,
    after: bool = False,
    split: Split = Split.TRAIN,
    run_id: str = "run-a",
    provenance: FlipProvenance = FlipProvenance.INJECTION,
    harness_ref: str = "abc123",
    seed: int = 0,
) -> FlipRecord:
    return FlipRecord(
        id=fid,
        provenance=provenance,
        component_id=component_id,
        component_kind=ComponentKind.TOOL_DESCRIPTION,
        intervention_kind="ablate",
        task_id=task_id,
        split=split,
        harness_ref=harness_ref,
        seed=seed,
        before_passed=before,
        after_passed=after,
        mass_bytes=120,
        run_id=run_id,
    )


def probe(
    *,
    component_id: str = "skill:refund_policy",
    kind: InterventionKind = "ablate",
    payload: str | None = None,
    task_id: str = "airline-006",
    seed: int = 0,
    probe_passed: bool = False,
) -> ProbeResult:
    intervention = Intervention(component_id=component_id, kind=kind, payload=payload)
    return ProbeResult(
        intervention=intervention,
        task_id=task_id,
        seed=seed,
        baseline_passed=True,
        probe_passed=probe_passed,
        baseline_reward=1.0,
        probe_reward=0.0 if not probe_passed else 1.0,
        baseline_trace_id="base",
        probe_trace_id="probe",
        divergence_t=2,
        replayed_fraction=0.5,
        cost_rollouts=0.4,
    )
