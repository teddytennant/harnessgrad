"""What is covered here, and what is not.

Covered: the JSON to Task mapping, the deterministic split, and the reward to
Verdict mapping, all against hand written fixtures shaped like the interface
documented in harnessgrad.env.tau2. Also that the loader fails with a clear error
when tau2-bench is absent, which is the real state of this machine.

Not covered, and not pretended otherwise: anything that touches real tau2-bench
objects. The fixtures below are assumptions about their schema, not captures of
it. Passing tests here mean the adapter is internally consistent, not that the
integration works.
"""

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from harnessgrad.env.tau2 import (
    UNEXERCISED,
    Tau2Evaluator,
    Tau2NotInstalledError,
    Tau2VerifierAdapter,
    assign_split,
    load_installed_tau2_tasks,
    load_tau2_tasks,
    prompt_from_tau2,
    suite_from_tau2,
    task_from_tau2,
    verdict_from_tau2_reward,
)
from harnessgrad.types import Split, Task, Trace

RAW: dict[str, Any] = {
    "id": "12",
    "description": {"purpose": "check a refund"},
    "user_scenario": {"instructions": {"task_instructions": "Ask for a refund on ABC123."}},
    "evaluation_criteria": {
        "actions": [{"name": "get_reservation", "arguments": {"code": "ABC123"}}],
        "communicate_info": ["refund amount"],
        "nl_assertions": ["the agent quoted the fare rule"],
    },
}


@dataclass
class FakeReward:
    """The documented reward shape, not a captured one."""

    reward: float
    reward_breakdown: dict[str, float] = field(default_factory=dict)
    note: str = ""


@dataclass
class FakeEvaluator:
    reward: FakeReward
    seen: list[tuple[Any, Any]] = field(default_factory=list)

    def calculate_reward(self, task: Any, trajectory: Any) -> FakeReward:
        self.seen.append((task, trajectory))
        return self.reward


def test_the_adapter_still_declares_itself_unexercised() -> None:
    assert UNEXERCISED is True


def test_task_mapping() -> None:
    task = task_from_tau2(RAW, domain="airline", split=Split.TRAIN)
    assert task.id == "tau2-airline-12"
    assert task.prompt == "Ask for a refund on ABC123."
    assert task.domain == "tau2-airline"
    assert task.split is Split.TRAIN
    assert task.metadata["tau2_id"] == "12"
    assert task.metadata["evaluation_criteria"]["communicate_info"] == ["refund amount"]


def test_prompt_falls_back_through_the_documented_locations() -> None:
    assert prompt_from_tau2({"description": {"purpose": "  do a thing "}}) == "do a thing"
    assert prompt_from_tau2({"instruction": "bare"}) == "bare"
    assert prompt_from_tau2({"user_scenario": {"instructions": {}}}) == ""


def test_a_task_without_an_id_is_an_error() -> None:
    with pytest.raises(ValueError, match="no id"):
        task_from_tau2({"instruction": "x"}, domain="airline")


def test_split_is_stable_and_covers_all_four_pools() -> None:
    ids = [f"tau2-airline-{i}" for i in range(200)]
    once = [assign_split(i) for i in ids]
    assert once == [assign_split(i) for i in ids]
    assert set(once) == set(Split)
    # Roughly the declared weights, loose enough not to be a hash test.
    assert 0.35 < once.count(Split.TRAIN) / len(once) < 0.65


def test_the_salt_moves_the_split() -> None:
    ids = [f"t{i}" for i in range(200)]
    assert [assign_split(i) for i in ids] != [assign_split(i, salt="other") for i in ids]


def test_suite_mapping_keeps_ids_unique() -> None:
    raws = [dict(RAW, id=str(i)) for i in range(5)]
    suite = suite_from_tau2(raws, domain="airline")
    assert suite.name == "tau2-airline"
    assert len(suite) == 5
    assert len({t.id for t in suite.tasks}) == 5


def test_load_accepts_both_documented_file_shapes(tmp_path: Path) -> None:
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps([RAW]), encoding="utf-8")
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"tasks": [RAW]}), encoding="utf-8")
    assert load_tau2_tasks(bare) == load_tau2_tasks(wrapped) == [RAW]

    junk = tmp_path / "junk.json"
    junk.write_text(json.dumps({"nope": 1}), encoding="utf-8")
    assert load_tau2_tasks(junk) == []


@pytest.mark.skipif(
    importlib.util.find_spec("tau2") is not None,
    reason="tau2-bench is installed here, so the missing-package path cannot run",
)
def test_loading_without_the_package_says_so() -> None:
    with pytest.raises(Tau2NotInstalledError, match="not installed"):
        load_installed_tau2_tasks("airline")


def test_reward_mapping_names_every_component() -> None:
    verdict = verdict_from_tau2_reward(
        FakeReward(reward=0.0, reward_breakdown={"DB": 1.0, "NL_ASSERTION": 0.0})
    )
    assert [c.name for c in verdict.checks] == ["tau2:DB", "tau2:NL_ASSERTION", "tau2:reward"]
    assert [c.name for c in verdict.failing_checks()] == ["tau2:NL_ASSERTION", "tau2:reward"]
    assert verdict.reward == 0.0
    assert not verdict.passed


def test_reward_mapping_accepts_a_plain_dict() -> None:
    verdict = verdict_from_tau2_reward({"reward": 1.0, "reward_breakdown": {"DB": 1.0}})
    assert verdict.passed
    assert verdict.objectives["accuracy"] == 1.0


async def test_verifier_adapter_wires_evaluator_and_trajectory_builder() -> None:
    task = task_from_tau2(RAW, domain="airline")
    trace = Trace(trace_id="t", task_id=task.id, harness_ref="")
    evaluator = FakeEvaluator(FakeReward(reward=1.0, reward_breakdown={"DB": 1.0}, note="fine"))
    assert isinstance(evaluator, Tau2Evaluator)

    def build(task: Task, trace: Trace) -> str:
        return f"trajectory:{task.id}"

    adapter = Tau2VerifierAdapter(evaluator=evaluator, tasks={task.id: RAW}, build_trajectory=build)
    verdict = await adapter.verify(task, trace)
    assert verdict.passed
    assert verdict.feedback == "fine"
    assert evaluator.seen == [(RAW, "trajectory:tau2-airline-12")]


async def test_verifier_adapter_refuses_an_unregistered_task() -> None:
    task = task_from_tau2(RAW, domain="airline")
    adapter = Tau2VerifierAdapter(evaluator=FakeEvaluator(FakeReward(reward=1.0)))
    with pytest.raises(KeyError):
        await adapter.verify(task, Trace(trace_id="t", task_id=task.id, harness_ref=""))


async def test_the_default_trajectory_builder_admits_it_is_a_stub() -> None:
    task = task_from_tau2(RAW, domain="airline")
    adapter = Tau2VerifierAdapter(
        evaluator=FakeEvaluator(FakeReward(reward=1.0)), tasks={task.id: RAW}
    )
    with pytest.raises(NotImplementedError, match="needs the real"):
        await adapter.verify(task, Trace(trace_id="t", task_id=task.id, harness_ref=""))
