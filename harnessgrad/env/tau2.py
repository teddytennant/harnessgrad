"""tau2-bench task adapter. Unexercised against the real package.

tau2-bench is not a dependency in M1, so none of this has ever run against it.
It is shipped importable so the M1 campaign has one seam to fill instead of a
blank file, and it is written against a documented interface rather than a
captured payload. Treat every field name below as an assumption until someone
runs it and the constant `UNEXERCISED` is flipped off.

Assumed task shape, one entry of the tasks JSON each domain ships:

    {
      "id": "0",
      "description": {"purpose": "..."},
      "user_scenario": {"instructions": {"task_instructions": "..."}},
      "evaluation_criteria": {
        "actions": [{"name": "...", "arguments": {...}}],
        "communicate_info": ["..."],
        "nl_assertions": ["..."]
      }
    }

Assumed reward shape, what their evaluator returns per task:

    reward: float                       # 0.0 or 1.0 in the usual configuration
    reward_breakdown: {str: float}      # per component, DB / NL_ASSERTION / COMMUNICATE

Only two things here are actually exercised by tests: the JSON to `Task`
mapping, and the reward to `Verdict` mapping, both against hand written fixtures
of the shape above. The evaluator and the trajectory builder are injected, so
the untested part is exactly the glue that needs the real package.

tau2 ships no splits. `assign_split` makes one deterministically from the task
id, so the four way split is reproducible without storing a manifest.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from harnessgrad.types import Check, Split, Task, TaskSuite, Trace, Verdict

__all__ = [
    "DEFAULT_SPLIT_WEIGHTS",
    "UNEXERCISED",
    "Tau2Evaluator",
    "Tau2NotInstalledError",
    "Tau2VerifierAdapter",
    "assign_split",
    "load_installed_tau2_tasks",
    "load_tau2_tasks",
    "prompt_from_tau2",
    "suite_from_tau2",
    "task_from_tau2",
    "verdict_from_tau2_reward",
]

# Flip this off in the same commit that lands a passing run against real tau2.
UNEXERCISED = True

# Train is the only pool the diagnoser and the editor ever see, so it gets half.
DEFAULT_SPLIT_WEIGHTS: tuple[tuple[Split, float], ...] = (
    (Split.TRAIN, 0.50),
    (Split.PROBE_ANCHOR, 0.15),
    (Split.DEV, 0.20),
    (Split.TEST, 0.15),
)


class Tau2NotInstalledError(ImportError):
    """tau2-bench is not on the path, or its task files are not where we looked."""


def assign_split(
    task_id: str,
    *,
    salt: str = "harnessgrad",
    weights: Sequence[tuple[Split, float]] = DEFAULT_SPLIT_WEIGHTS,
) -> Split:
    """Deterministic four way split from the id alone.

    Same id and same salt give the same split on any machine and in any order, so
    a run can be reproduced without shipping the split manifest alongside it.
    """
    digest = hashlib.sha256(f"{salt}|{task_id}".encode()).digest()
    point = int.from_bytes(digest[:8], "big") / float(1 << 64)
    total = sum(w for _, w in weights)
    cursor = 0.0
    for split, weight in weights:
        cursor += weight / total
        if point < cursor:
            return split
    return weights[-1][0]


_PROMPT_PATHS: tuple[tuple[str, ...], ...] = (
    ("user_scenario", "instructions", "task_instructions"),
    ("user_scenario", "instructions", "domain"),
    ("description", "purpose"),
    ("instruction",),
)


def _dig(raw: Mapping[str, Any], path: Sequence[str]) -> Any:
    cur: Any = raw
    for key in path:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(key)
    return cur


def prompt_from_tau2(raw: Mapping[str, Any]) -> str:
    """First populated string among the documented locations, else empty."""
    for path in _PROMPT_PATHS:
        value = _dig(raw, path)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def task_from_tau2(
    raw: Mapping[str, Any],
    *,
    domain: str,
    split: Split | None = None,
    salt: str = "harnessgrad",
) -> Task:
    """Ids are namespaced because ours join across domains and theirs are bare integers."""
    raw_id = str(raw.get("id", ""))
    if not raw_id:
        raise ValueError("tau2 task has no id")
    task_id = f"tau2-{domain}-{raw_id}"
    criteria = raw.get("evaluation_criteria") or {}
    return Task(
        id=task_id,
        prompt=prompt_from_tau2(raw),
        domain=f"tau2-{domain}",
        split=split if split is not None else assign_split(task_id, salt=salt),
        tags=["tau2", domain],
        metadata={
            "tau2_id": raw_id,
            "evaluation_criteria": dict(criteria) if isinstance(criteria, Mapping) else {},
        },
    )


def suite_from_tau2(
    raws: Sequence[Mapping[str, Any]],
    *,
    domain: str,
    name: str | None = None,
    salt: str = "harnessgrad",
) -> TaskSuite:
    return TaskSuite(
        name=name or f"tau2-{domain}",
        tasks=[task_from_tau2(raw, domain=domain, salt=salt) for raw in raws],
    )


def load_tau2_tasks(path: Path) -> list[dict[str, Any]]:
    """Read a tasks JSON. Accepts a bare list or a {"tasks": [...]} wrapper."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, Mapping):
        data = data.get("tasks", [])
    if not isinstance(data, list):
        raise ValueError(f"{path} does not hold a list of tasks")
    return [dict(entry) for entry in data]


def load_installed_tau2_tasks(domain: str) -> list[dict[str, Any]]:
    """Find the tasks JSON inside an installed tau2-bench and parse it.

    Deliberately reads their data file rather than calling their loader, because
    the file layout is stable and their Python API is not pinned here.
    """
    spec = importlib.util.find_spec("tau2")
    if spec is None or not spec.submodule_search_locations:
        raise Tau2NotInstalledError(
            "tau2-bench is not installed. Install it in the run environment, or "
            "pass the tasks JSON to load_tau2_tasks()."
        )
    for root in spec.submodule_search_locations:
        candidate = Path(root) / "domains" / domain / "tasks.json"
        if candidate.exists():
            return load_tau2_tasks(candidate)
    raise Tau2NotInstalledError(
        f"tau2-bench is installed but no tasks.json was found for domain {domain!r}"
    )


# -- verifier seam ---------------------------------------------------------


@runtime_checkable
class Tau2Evaluator(Protocol):
    """Their scorer. One call per task, given whatever trajectory object they expect."""

    def calculate_reward(self, task: Any, trajectory: Any) -> Any: ...


TrajectoryBuilder = Callable[[Task, Trace], Any]


def _unbuilt_trajectory(task: Task, trace: Trace) -> Any:
    raise NotImplementedError(
        "converting a harnessgrad Trace into a tau2 trajectory needs the real "
        "package on the path; pass build_trajectory= to Tau2VerifierAdapter"
    )


def _breakdown(reward_obj: Any) -> dict[str, float]:
    for attr in ("reward_breakdown", "breakdown"):
        value = getattr(reward_obj, attr, None)
        if value is None and isinstance(reward_obj, Mapping):
            value = reward_obj.get(attr)
        if isinstance(value, Mapping):
            return {str(getattr(k, "value", k)): float(v) for k, v in value.items()}
    return {}


def _reward_value(reward_obj: Any) -> float:
    if isinstance(reward_obj, Mapping):
        return float(reward_obj.get("reward", 0.0))
    return float(getattr(reward_obj, "reward", 0.0))


def verdict_from_tau2_reward(
    reward_obj: Any, *, feedback: str = "", threshold: float = 1.0
) -> Verdict:
    """Turn their reward into named checks.

    Every breakdown entry becomes a task check. None of them are marked invariant:
    tau2's database check is the closest thing to one, but calling it invariant
    would zero the reward on a partially correct run and we would rather see the
    partial credit here.
    """
    reward = _reward_value(reward_obj)
    checks = [
        Check(name=f"tau2:{key}", passed=value >= threshold, detail=f"{value:g}")
        for key, value in sorted(_breakdown(reward_obj).items())
    ]
    checks.append(
        Check(
            name="tau2:reward",
            passed=reward >= threshold,
            detail=f"{reward:g}",
        )
    )
    return Verdict(
        reward=reward,
        objectives={"accuracy": reward},
        checks=checks,
        feedback=feedback,
    )


@dataclass
class Tau2VerifierAdapter:
    """Wraps their evaluator behind our `verify`. Both halves are injected.

    `tasks` maps our namespaced id back to their task object, which is what their
    evaluator wants. Build it from the same list `suite_from_tau2` consumed.
    """

    evaluator: Tau2Evaluator
    tasks: Mapping[str, Any] = field(default_factory=dict)
    build_trajectory: TrajectoryBuilder = _unbuilt_trajectory
    threshold: float = 1.0

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        native = self.tasks.get(task.id)
        if native is None:
            raise KeyError(f"no tau2 task registered for {task.id!r}")
        trajectory = self.build_trajectory(task, trace)
        reward_obj = self.evaluator.calculate_reward(native, trajectory)
        return verdict_from_tau2_reward(
            reward_obj,
            feedback=str(getattr(reward_obj, "note", "")),
            threshold=self.threshold,
        )
