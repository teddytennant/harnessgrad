"""Corrupt one component, run the suite, record what flipped.

This is the only source of causally correct attribution labels that costs no
model calls: the fault is known because we wrote it, so a flip is measured
ground truth rather than an opinion about a trace.

A campaign is long and gets interrupted, so the unit of work is one fault and
the store commits it atomically. Resuming skips faults that already committed
and redoes anything that was in flight.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable, Mapping, MutableSequence, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from harnessgrad.predict.faultgen.mutators import (
    BUILTIN_MUTATORS,
    FaultMutator,
    Mutation,
    MutationError,
)
from harnessgrad.types import (
    ComponentRef,
    Environment,
    FlipProvenance,
    FlipRecord,
    Harness,
    InjectedFault,
    Intervention,
    Split,
    Task,
    TaskSuite,
    Trace,
    Verdict,
)

__all__ = [
    "FaultInjector",
    "FaultOutcome",
    "FaultPlan",
    "InMemorySweepStore",
    "JsonlSweepStore",
    "SilentInterventionError",
    "SweepReport",
    "SweepStore",
]


class SilentInterventionError(RuntimeError):
    """The harness accepted a substitution and kept the old text.

    Loud on purpose. Every downstream label from such a harness would say a
    component was damaged when it was not.
    """


@dataclass(frozen=True)
class FaultPlan:
    """One unit of work. Ordering is deterministic so resume is deterministic."""

    fault_id: str
    component_id: str
    mutator: str
    seed: int


@dataclass(frozen=True)
class FaultOutcome:
    """One damaged harness and everything the campaign observed under it.

    `sweep` throws the episodes away because the ledger only wants flip records.
    Attribution wants the traces, so the loop yields them and each caller keeps
    what it needs.
    """

    fault: InjectedFault
    harness: Harness
    records: list[FlipRecord]
    episodes: list[tuple[Task, Trace, Verdict]]

    @property
    def flipped_task_ids(self) -> list[str]:
        return sorted({r.task_id for r in self.records if r.direction == "regression"})

    def failures(self) -> list[tuple[Task, Trace, Verdict]]:
        return [(t, tr, v) for t, tr, v in self.episodes if not v.passed]


@dataclass
class SweepReport:
    faults: list[InjectedFault] = field(default_factory=list)
    records: list[FlipRecord] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    @property
    def flips(self) -> list[FlipRecord]:
        return [r for r in self.records if r.flipped]

    @property
    def regressions(self) -> list[FlipRecord]:
        return [r for r in self.records if r.direction == "regression"]

    def records_for(self, fault_id: str) -> list[FlipRecord]:
        return [r for r in self.records if r.id.startswith(f"{fault_id}|")]


class SweepStore(Protocol):
    """Where a sweep's committed work lives between interruptions."""

    def completed(self) -> set[str]: ...

    def commit(self, fault: InjectedFault, records: Sequence[FlipRecord]) -> None: ...

    def load(self) -> tuple[list[InjectedFault], list[FlipRecord]]: ...


class InMemorySweepStore:
    """Default store. Survives nothing, which is fine for a short sweep."""

    def __init__(self) -> None:
        self._faults: list[InjectedFault] = []
        self._records: list[FlipRecord] = []

    def completed(self) -> set[str]:
        return {f.fault_id for f in self._faults}

    def commit(self, fault: InjectedFault, records: Sequence[FlipRecord]) -> None:
        self._faults.append(fault)
        self._records.extend(records)

    def load(self) -> tuple[list[InjectedFault], list[FlipRecord]]:
        return list(self._faults), list(self._records)


class JsonlSweepStore:
    """Append only JSONL, one line per record, the fault line last.

    The fault line is the commit marker. Flip lines for a fault that has no
    marker belong to a run that died mid-fault, so they are dropped on load and
    the fault is redone. A half written trailing line is skipped for the same
    reason.

    The redo leaves the abandoned lines in the file, so load dedupes by id and
    the last write wins. Mutations are seeded, so the redo produces the same
    fault and the two agree anyway.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def completed(self) -> set[str]:
        return {str(entry["fault_id"]) for entry in self._entries() if entry.get("type") == "fault"}

    def commit(self, fault: InjectedFault, records: Sequence[FlipRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            for record in records:
                fh.write(
                    json.dumps(
                        {
                            "type": "flip",
                            "fault_id": fault.fault_id,
                            "record": record.model_dump(mode="json"),
                        }
                    )
                    + "\n"
                )
            fh.write(
                json.dumps(
                    {
                        "type": "fault",
                        "fault_id": fault.fault_id,
                        "fault": fault.model_dump(mode="json"),
                    }
                )
                + "\n"
            )
            fh.flush()

    def load(self) -> tuple[list[InjectedFault], list[FlipRecord]]:
        entries = self._entries()
        done = self.completed()
        faults: dict[str, InjectedFault] = {}
        records: dict[str, FlipRecord] = {}
        for entry in entries:
            if entry.get("type") == "fault":
                fault = InjectedFault.model_validate(entry["fault"])
                faults[fault.fault_id] = fault
            elif entry.get("type") == "flip" and str(entry["fault_id"]) in done:
                record = FlipRecord.model_validate(entry["record"])
                records[record.id] = record
        return list(faults.values()), list(records.values())

    def _entries(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        out: list[dict[str, object]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if isinstance(entry, dict) and "fault_id" in entry:
                out.append(entry)
        return out


@dataclass(frozen=True)
class _Baseline:
    passed: bool
    reward: float
    trace_id: str
    mass: Mapping[str, int]


class FaultInjector:
    """Runs the campaign. The environment is injected, so nothing here calls a model."""

    def __init__(
        self,
        env: Environment,
        suite: TaskSuite,
        *,
        mutators: Sequence[FaultMutator] = BUILTIN_MUTATORS,
        store: SweepStore | None = None,
        run_id: str = "faultgen",
    ) -> None:
        self.env = env
        self.suite = suite
        self.mutators = tuple(mutators)
        self.store: SweepStore = store if store is not None else InMemorySweepStore()
        self.run_id = run_id
        self._baselines: dict[tuple[str, str, int], _Baseline] = {}

    def plan(
        self,
        harness: Harness,
        *,
        seeds: Sequence[int] = (0,),
        components: Iterable[str] | None = None,
    ) -> list[FaultPlan]:
        """Every (component, mutator, seed) the mutator set claims it can damage.

        Claims, not guarantees: a mutator that declines once it sees the text is
        dropped during the sweep, not here.
        """
        refs = harness.components()
        wanted = sorted(refs) if components is None else sorted(set(components))
        out: list[FaultPlan] = []
        for cid in wanted:
            ref = refs[cid]
            for mutator in self.mutators:
                if not mutator.applies(ref):
                    continue
                for seed in seeds:
                    out.append(
                        FaultPlan(
                            fault_id=f"{mutator.name}@{cid}#{seed}",
                            component_id=cid,
                            mutator=mutator.name,
                            seed=seed,
                        )
                    )
        return out

    async def iter_faults(
        self,
        harness: Harness,
        *,
        seeds: Sequence[int] = (0,),
        rollout_seeds: Sequence[int] = (0,),
        components: Iterable[str] | None = None,
        splits: Iterable[Split] | None = None,
        max_faults: int | None = None,
        skipped: MutableSequence[tuple[str, str]] | None = None,
    ) -> AsyncIterator[FaultOutcome]:
        """The campaign itself, one damaged harness at a time.

        Nothing is committed here, so a caller that only wants to look does not
        pollute the store. Mutators that decline are appended to `skipped` rather
        than raised, because a mutator declining is normal and a campaign should
        not stop for it.
        """
        tasks = self._tasks(splits)
        plans = self.plan(harness, seeds=seeds, components=components)
        if max_faults is not None:
            plans = plans[:max_faults]

        by_name = {m.name: m for m in self.mutators}
        refs = harness.components()
        base_ref = harness.git_ref()
        done = self.store.completed()

        for plan in plans:
            if plan.fault_id in done:
                continue
            ref = refs[plan.component_id]
            try:
                mutation = by_name[plan.mutator].mutate(
                    ref, harness.read(plan.component_id), seed=plan.seed
                )
            except MutationError as exc:
                if skipped is not None:
                    skipped.append((plan.fault_id, str(exc)))
                continue
            damaged = self._damage(harness, ref, mutation)
            records, episodes, flipped = await self._measure(
                harness, damaged, ref, mutation, base_ref, tasks, rollout_seeds
            )
            fault = mutation.fault.model_copy(
                update={"harness_ref": base_ref, "expected_flips": sorted(flipped)}
            )
            yield FaultOutcome(fault=fault, harness=damaged, records=records, episodes=episodes)

    async def sweep(
        self,
        harness: Harness,
        *,
        seeds: Sequence[int] = (0,),
        rollout_seeds: Sequence[int] = (0,),
        components: Iterable[str] | None = None,
        splits: Iterable[Split] | None = None,
        max_faults: int | None = None,
    ) -> SweepReport:
        """Damage one component at a time and record every task outcome.

        `seeds` varies the damage, `rollout_seeds` varies the run. Both are
        recorded, because a fault that only flips under one rollout seed is a
        weaker label than one that flips under all of them.
        """
        skipped: list[tuple[str, str]] = []
        outcomes = self.iter_faults(
            harness,
            seeds=seeds,
            rollout_seeds=rollout_seeds,
            components=components,
            splits=splits,
            max_faults=max_faults,
            skipped=skipped,
        )
        async for outcome in outcomes:
            self.store.commit(outcome.fault, outcome.records)

        faults, records = self.store.load()
        return SweepReport(faults=faults, records=records, skipped=skipped)

    # -- internals ---------------------------------------------------------

    def _tasks(self, splits: Iterable[Split] | None) -> list[Task]:
        if splits is None:
            return list(self.suite.tasks)
        wanted = set(splits)
        return [t for t in self.suite.tasks if t.split in wanted]

    def _damage(self, harness: Harness, ref: ComponentRef, mutation: Mutation) -> Harness:
        damaged = harness.with_intervention(
            Intervention(component_id=ref.id, kind="substitute", payload=mutation.text)
        )
        if damaged.read(ref.id) == harness.read(ref.id):
            raise SilentInterventionError(
                f"substituting {ref.id} changed nothing; this harness ignores interventions"
            )
        return damaged

    async def _measure(
        self,
        harness: Harness,
        damaged: Harness,
        ref: ComponentRef,
        mutation: Mutation,
        base_ref: str,
        tasks: Sequence[Task],
        rollout_seeds: Sequence[int],
    ) -> tuple[list[FlipRecord], list[tuple[Task, Trace, Verdict]], set[str]]:
        records: list[FlipRecord] = []
        episodes: list[tuple[Task, Trace, Verdict]] = []
        flipped: set[str] = set()
        for task in tasks:
            for seed in rollout_seeds:
                baseline = await self._baseline(harness, base_ref, task, seed)
                trace = await self.env.rollout(damaged, task, seed=seed)
                verdict = await self.env.verify(task, trace)
                episodes.append((task, trace, verdict))
                record = FlipRecord(
                    id=f"{mutation.fault.fault_id}|{task.id}|{seed}",
                    provenance=FlipProvenance.INJECTION,
                    component_id=ref.id,
                    component_kind=ref.kind,
                    intervention_kind="substitute",
                    task_id=task.id,
                    split=task.split,
                    harness_ref=base_ref,
                    seed=seed,
                    before_passed=baseline.passed,
                    after_passed=verdict.passed,
                    before_reward=baseline.reward,
                    after_reward=verdict.reward,
                    mass_bytes=baseline.mass.get(ref.id, 0),
                    run_id=self.run_id,
                )
                records.append(record)
                if record.direction == "regression":
                    flipped.add(task.id)
        return records, episodes, flipped

    async def _baseline(self, harness: Harness, base_ref: str, task: Task, seed: int) -> _Baseline:
        key = (base_ref, task.id, seed)
        cached = self._baselines.get(key)
        if cached is not None:
            return cached
        trace = await self.env.rollout(harness, task, seed=seed)
        verdict = await self.env.verify(task, trace)
        baseline = _Baseline(
            passed=verdict.passed,
            reward=verdict.reward,
            trace_id=trace.trace_id,
            mass=trace.mass(),
        )
        self._baselines[key] = baseline
        return baseline
