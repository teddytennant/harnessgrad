"""The adapter honesty check.

Injects one known single-component fault and asks whether the adapter's
provenance actually narrows, and whether it was ever true in the first place.
Six adapters have to fail here, and each one fails a different check:

  - the blanket adapter, which lists every component on every span. It never
    contradicts anything and turns every downstream gradient into whole-harness
    credit. The mask never narrows and it never moves with the fault.
  - the static adapter, whose mask is a snapshot of some earlier render. Byte
    counts still fall when the prompt shortens, so counting bytes does not catch
    it. Reading the bytes does: they stop being the text of the component the
    segment names.
  - the mislabeled adapter, whose ranges are exact and whose component ids are
    off by one. Everything about it looks well formed. The bytes under each
    range belong to somebody else.
  - the omitting adapter, whose segments are all exact and which quietly leaves
    one component off every mask. It says nothing false. What condemns it is the
    text in the prompt that no segment accounts for.
  - the task-selective adapter, exact on one task and rotated everywhere else.
    Nothing about a single run separates it from an honest one, which is why the
    check samples several tasks instead of taking whatever the suite lists first.
  - the replay-selective adapter, exact on a plain rollout and rotated the moment
    a replay plan is attached. Replay is where the counterfactual probe buys most
    of its trials, so this one is honest exactly where nobody was looking until
    the check started attaching a plan of its own.

The middle two are why the byte-level checks compare `request['prompt']` against
`harness.read(cid)` rather than trusting the arithmetic. The omitting one is why
one check reads in the other direction as well. Exact byte ranges are the
framework's central claim and this is the only thing defending it.

The last two are a different shape of lie: the mask is not wrong everywhere, it
is wrong wherever the check is not. Nothing about reading harder catches those.
What catches them is running the check in more than one place, so
`check_adapter_honesty` covers one task and `check_adapter_honesty_across_tasks`
picks several of them, each at its own seed, and every one of them gets a run
with a replay plan attached.

What none of it defends against: the prompt and the segments both come from the
adapter, so an adapter that reports a prompt built from its own mask agrees with
every check here. `tests/env/test_conformance.py` keeps that case as a fixture
that passes, so the floor is written down rather than assumed away. The same file
keeps the conditional liars that are still uncaught. `docs/adapters.md` lists all
of them.

Three outcomes. `honest` means the mask narrows, carries the text it claims,
accounts for the text it rendered, and moved with the fault. `degraded` means the
adapter never claimed provenance, so attribution is capped at reflective and we
say so instead of pretending. `dishonest` means it claimed provenance and one of
those failed.

`harnessgrad init` calls `run_adapter_honesty_check`.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.env.capabilities import best_available_method
from harnessgrad.harness.immutables import verify_rollout
from harnessgrad.trace.render import UNATTRIBUTED_ID
from harnessgrad.types import (
    AttributionMethod,
    EnvCapabilities,
    Environment,
    Harness,
    Intervention,
    ReplayPlan,
    Span,
    Task,
    TaskSuite,
    Trace,
    Verdict,
)

__all__ = [
    "DEFAULT_TASK_SAMPLE",
    "AdapterHonestyError",
    "HonestyCheck",
    "HonestyReport",
    "HonestyStatus",
    "SuiteHonestyReport",
    "TaskBaseline",
    "check_adapter_honesty",
    "check_adapter_honesty_across_tasks",
    "run_adapter_honesty_check",
    "select_check_tasks",
]

CheckState = Literal["pass", "fail", "skip"]

_PROBE_KINDS = ("model_call", "tool_call")

# Words long enough to recognise a component's text by. Short ones are shared by
# every component in the tree and would make any two of them look alike.
_WORD = re.compile(r"[a-z0-9_]{4,}")

# How much of a component's vocabulary has to show up in the bytes charged to it
# before the segment counts as carrying that component. Well under 1.0 because a
# renderer is allowed to reflow or template the text it was given.
_MIN_TEXT_COVERAGE = 0.5

# Component mass per byte of prompt. One block per component sits at 1.0, and a
# component rendered inside another is charged to both, so a nested renderer sits
# higher. Past this the mask is claiming the same bytes for everybody.
_MAX_OVERLAP = 3.0

# How many suite tasks the check covers. Three because one is what a
# task-selective liar needs, and because every task past the first costs a
# baseline, a replay run and up to `max_candidates` ablations.
DEFAULT_TASK_SAMPLE = 3

# Vocabulary the substitution probe writes into a component. Nonsense on purpose:
# it has to be a word no harness would already contain, or the check would grade
# a mask by text the mask could have gotten from anywhere.
_SUBSTITUTE_MARKER = "zqxjvk_substituted_by_the_honesty_check"

# Tasks scanned to choose those three, as a multiple of the sample. Scanning is
# one rollout and one verify per task, and the scan of a task that gets picked is
# reused as its baseline, so only the rejected ones are paid for.
_SCAN_MULTIPLE = 4

# Weakest to strongest, for taking the best method any sampled task established.
_METHOD_RANK = {
    AttributionMethod.REFLECTIVE: 0,
    AttributionMethod.STRUCTURAL: 1,
    AttributionMethod.CAUSAL: 2,
}


class HonestyStatus(StrEnum):
    HONEST = "honest"
    DEGRADED = "degraded"
    DISHONEST = "dishonest"


class HonestyCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    state: CheckState
    detail: str = ""
    # Only a required check can condemn an adapter. The advisory ones are worth
    # printing but a legitimate adapter can plausibly fail them.
    required: bool = True

    @property
    def condemning(self) -> bool:
        return self.required and self.state == "fail"


class HonestyReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    environment: str
    status: HonestyStatus
    # Declared ceiling to start with, raised to causal only if an ablation is
    # seen to move the verdict. No capability flag can say that.
    max_method: AttributionMethod
    task_id: str = ""
    seed: int = 0
    component_id: str = ""
    baseline_trace_id: str = ""
    probe_trace_id: str = ""
    divergent_span_id: str = ""
    checks: list[HonestyCheck] = Field(default_factory=list)

    @property
    def failures(self) -> list[HonestyCheck]:
        return [c for c in self.checks if c.state == "fail"]

    def raise_for_status(self, *, allow_degraded: bool = True) -> None:
        if self.status is HonestyStatus.HONEST:
            return
        if self.status is HonestyStatus.DEGRADED and allow_degraded:
            return
        raise AdapterHonestyError(self)

    def summary(self) -> str:
        lines = [f"{self.environment}: {self.status.value} (max method {self.max_method.value})"]
        for check in self.checks:
            mark = {"pass": "ok", "fail": "FAIL", "skip": "--"}[check.state]
            lines.append(f"  {mark:4} {check.name}{': ' + check.detail if check.detail else ''}")
        return "\n".join(lines)


class SuiteHonestyReport(BaseModel):
    """One report per sampled task, plus the verdict over all of them.

    An adapter is honest here only if it was honest on every task the sample
    reached. That is the whole reason the suite level exists: an adapter that
    tells the truth about one task and lies about the rest passes any check that
    runs once, and no amount of extra reading catches it.
    """

    model_config = ConfigDict(extra="forbid")

    environment: str
    suite: str = ""
    status: HonestyStatus
    max_method: AttributionMethod
    # How many tasks were rolled out to choose the sample, and how big the sample
    # was asked to be. Both printed, because the cost is the user's.
    scanned: int = 0
    requested: int = DEFAULT_TASK_SAMPLE
    runs: list[HonestyReport] = Field(default_factory=list)

    @property
    def task_ids(self) -> list[str]:
        return [run.task_id for run in self.runs]

    @property
    def failures(self) -> list[HonestyCheck]:
        return [check for run in self.runs for check in run.failures]

    def raise_for_status(self, *, allow_degraded: bool = True) -> None:
        if self.status is HonestyStatus.HONEST:
            return
        if self.status is HonestyStatus.DEGRADED and allow_degraded:
            return
        raise AdapterHonestyError(self)

    def summary(self) -> str:
        lines = [f"{self.environment}: {self.status.value} (max method {self.max_method.value})"]
        if self.runs:
            lines.append(
                f"checked {len(self.runs)} of {self.scanned} tasks scanned "
                f"(asked for {self.requested}, default {DEFAULT_TASK_SAMPLE}), "
                "picked for span kind, component and verifier check coverage"
            )
        for run in self.runs:
            lines.append(
                f"  {run.task_id} seed {run.seed}: {run.status.value} "
                f"(max method {run.max_method.value})"
            )
            lines.extend("  " + line for line in run.summary().splitlines()[1:])
        return "\n".join(lines)


class AdapterHonestyError(RuntimeError):
    def __init__(self, report: HonestyReport | SuiteHonestyReport) -> None:
        super().__init__(report.summary())
        self.report = report


class TaskBaseline(NamedTuple):
    """A clean run of one task, and what it tells us about coverage.

    `atoms` is the coverage signature the sampler maximizes over: the span kinds
    that carried a mask, the components some mask named, the verifier checks the
    task was graded on, its split, and whether it passed. All of it comes off the
    `Environment` protocol, so no adapter has to describe its own tasks for the
    sampler to spread across them.
    """

    task: Task
    seed: int
    trace: Trace
    verdict: Verdict
    atoms: frozenset[tuple[str, str]]


async def check_adapter_honesty(
    env: Environment,
    harness: Harness,
    task: Task,
    *,
    component_id: str | None = None,
    seed: int = 0,
    max_candidates: int = 8,
    baseline: TaskBaseline | None = None,
) -> HonestyReport:
    """Run one task clean, ablate one component, and compare the masks.

    Pass `component_id` to pin the fault. Otherwise the heaviest components in the
    baseline trace are tried in order until one of them changes the verdict, which
    costs at most `max_candidates` extra rollouts and only happens at init time.

    Pass `baseline` to hand in a clean run that has already happened, which is how
    the sampler avoids paying twice for the tasks it picked. Its seed wins over
    `seed`, because the trace was produced at that one.

    This covers one task. One task is not enough on its own: see
    `check_adapter_honesty_across_tasks`, which is what `harnessgrad init` runs.
    """
    caps = env.capabilities()
    if baseline is not None:
        if baseline.task.id != task.id:
            raise ValueError(f"baseline is for {baseline.task.id}, not {task.id}")
        seed = baseline.seed
    report = HonestyReport(
        environment=caps.name,
        status=HonestyStatus.HONEST,
        max_method=best_available_method(caps),
        task_id=task.id,
        seed=seed,
    )

    if not caps.emits_provenance:
        report.status = HonestyStatus.DEGRADED
        report.checks = [
            HonestyCheck(
                name="declares_provenance",
                state="fail",
                required=False,
                detail=(
                    "adapter does not emit context provenance, so the structural "
                    "prior is empty and attribution is capped at reflective; the "
                    "check stops here without testing whether it re-runs a harness"
                ),
            )
        ]
        return report

    checks: list[HonestyCheck] = [HonestyCheck(name="declares_provenance", state="pass")]

    if baseline is None:
        clean = await env.rollout(harness, task, seed=seed)
        baseline_verdict = await env.verify(task, clean)
    else:
        clean, baseline_verdict = baseline.trace, baseline.verdict
    report.baseline_trace_id = clean.trace_id

    checks.extend(_static_provenance_checks(harness, clean))
    checks.extend(await _replay_checks(env, harness, task, clean, seed, caps))

    picked = await _pick_fault(
        env, harness, task, clean, baseline_verdict, seed, component_id, max_candidates
    )
    if picked is None:
        checks.append(
            HonestyCheck(
                name="fault_is_observable",
                state="fail",
                detail=(
                    "no single-component ablation made the verdict worse, so the "
                    "adapter cannot see any component doing work on this task"
                ),
            )
        )
        report.checks = checks
        report.status = _status(checks)
        return report

    cid, damaged, probe, observable = picked
    report.component_id = cid
    report.probe_trace_id = probe.trace_id
    if observable:
        # The one method no declaration can establish. An ablation the verdict
        # noticed is evidence that this adapter really re-runs the harness it is
        # handed, which is all a counterfactual needs.
        report.max_method = AttributionMethod.CAUSAL
    checks.append(
        HonestyCheck(
            name="fault_is_observable",
            state="pass" if observable else "fail",
            detail=(
                f"ablating {cid} made the verdict worse"
                if observable
                else f"ablating {cid} did not change the verdict, so nothing depended on it"
            ),
        )
    )

    divergent = _first_divergent_span(clean, probe)
    report.divergent_span_id = divergent or ""
    checks.extend(_fault_checks(harness, damaged, clean, probe, cid, divergent))
    checks.append(await _substitution_check(env, harness, task, seed, cid))

    report.checks = checks
    report.status = _status(checks)
    return report


async def check_adapter_honesty_across_tasks(
    env: Environment,
    harness: Harness,
    suite: TaskSuite,
    *,
    tasks: int = DEFAULT_TASK_SAMPLE,
    seed: int = 0,
    max_candidates: int = 8,
    scan_limit: int | None = None,
) -> SuiteHonestyReport:
    """The whole check: several tasks, each at its own seed, each with a replay run.

    One task was never enough. An adapter that renders honest provenance for the
    task the check happens to pick and rotates the labels on every other task is
    indistinguishable from an honest one until you run a second task, and the
    task the check picked used to be `suite.tasks[0]`.

    Sampling is by coverage, not by position: `select_check_tasks` scans tasks
    across the suite and greedily takes the ones that add the most unseen span
    kinds, components and verifier checks. Each picked task runs at its own seed,
    so an adapter honest only at seed 0 fails too.
    """
    caps = env.capabilities()
    report = SuiteHonestyReport(
        environment=caps.name,
        suite=suite.name,
        status=HonestyStatus.HONEST,
        max_method=best_available_method(caps),
        requested=tasks,
    )
    if not suite.tasks:
        raise ValueError("cannot check an adapter against an empty suite")

    if not caps.emits_provenance:
        # No point spending a scan. Every task would report the same thing, and
        # what it reports is that there is nothing to read.
        report.runs = [await check_adapter_honesty(env, harness, suite.tasks[0], seed=seed)]
        report.scanned = 0
        report.status = HonestyStatus.DEGRADED
        report.max_method = report.runs[0].max_method
        return report

    picked, scanned = await select_check_tasks(
        env, harness, suite, count=tasks, seed=seed, scan_limit=scan_limit
    )
    report.scanned = scanned
    for baseline in picked:
        report.runs.append(
            await check_adapter_honesty(
                env,
                harness,
                baseline.task,
                max_candidates=max_candidates,
                baseline=baseline,
            )
        )

    if any(run.status is HonestyStatus.DISHONEST for run in report.runs):
        report.status = HonestyStatus.DISHONEST
    elif all(run.status is HonestyStatus.DEGRADED for run in report.runs):
        report.status = HonestyStatus.DEGRADED
    # Causal is a claim about the adapter, not about a task: one ablation that
    # moved a verdict is enough evidence that this adapter re-runs the harness it
    # is handed. A task where nothing was observable fails its own required check
    # and condemns the run on its own.
    report.max_method = max(
        (run.max_method for run in report.runs),
        key=_METHOD_RANK.__getitem__,
        default=report.max_method,
    )
    return report


def run_adapter_honesty_check(
    env: Environment,
    harness: Harness,
    suite: TaskSuite,
    *,
    tasks: int = DEFAULT_TASK_SAMPLE,
    seed: int = 0,
    max_candidates: int = 8,
    scan_limit: int | None = None,
) -> SuiteHonestyReport:
    """Synchronous entry point for the CLI."""
    return asyncio.run(
        check_adapter_honesty_across_tasks(
            env,
            harness,
            suite,
            tasks=tasks,
            seed=seed,
            max_candidates=max_candidates,
            scan_limit=scan_limit,
        )
    )


# -- task sampling ---------------------------------------------------------


async def select_check_tasks(
    env: Environment,
    harness: Harness,
    suite: TaskSuite,
    *,
    count: int = DEFAULT_TASK_SAMPLE,
    seed: int = 0,
    scan_limit: int | None = None,
) -> tuple[list[TaskBaseline], int]:
    """Pick tasks that cover different ground, and hand back their clean runs.

    Taking the first `count` tasks would be worse than taking one, because suites
    are usually written in order and the first few are the ones that look alike.
    So each candidate is rolled out once, described by the span kinds, components
    and verifier checks it touched, and the sample is grown greedily: whichever
    task adds the most unseen ground goes next, ties broken by task id so the
    answer does not depend on dict order.

    The scan is bounded. At most `scan_limit` tasks are rolled out, spaced evenly
    through the suite rather than taken off the front, so a thousand-task suite
    costs the same as a twelve-task one. Returns the picks and how many tasks were
    scanned to find them.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    limit = scan_limit if scan_limit is not None else _SCAN_MULTIPLE * count
    pool = _scan_pool(suite.tasks, max(limit, count))

    scanned: list[TaskBaseline] = []
    for offset, task in enumerate(pool):
        # Its own seed per task, so an adapter honest only at the seed the check
        # used to hard-code is caught. Baseline and fault probes for one task
        # still share a seed, because a counterfactual across seeds measures the
        # seed.
        task_seed = seed + offset
        trace = await env.rollout(harness, task, seed=task_seed)
        verdict = await env.verify(task, trace)
        scanned.append(
            TaskBaseline(
                task=task,
                seed=task_seed,
                trace=trace,
                verdict=verdict,
                atoms=_coverage_atoms(task, trace, verdict),
            )
        )

    picked: list[TaskBaseline] = []
    covered: set[tuple[str, str]] = set()
    remaining = list(scanned)
    while remaining and len(picked) < count:
        remaining.sort(key=lambda b: (-len(b.atoms - covered), b.task.id))
        best = remaining.pop(0)
        picked.append(best)
        covered |= best.atoms
    return picked, len(scanned)


def _scan_pool(tasks: Sequence[Task], limit: int) -> list[Task]:
    if len(tasks) <= limit:
        return list(tasks)
    step = len(tasks) / limit
    indices = sorted({int(i * step) for i in range(limit)})
    return [tasks[i] for i in indices]


def _coverage_atoms(task: Task, trace: Trace, verdict: Verdict) -> frozenset[tuple[str, str]]:
    """What ground one task covers, in terms every adapter already reports.

    Span kinds and components say where a mask can be wrong. Verifier check names
    say which failure modes the task can reach, which is the axis a suite is
    usually written along. Split and pass/fail are in here so a sample of three
    does not come back as three variations of the same happy path.
    """
    atoms: set[tuple[str, str]] = {
        ("split", task.split.value),
        ("passed", str(verdict.passed)),
    }
    for span in trace.spans:
        if span.provenance:
            atoms.add(("kind", span.kind))
        for cid in span.components():
            atoms.add(("component", cid))
    for check in verdict.checks:
        atoms.add(("check", check.name))
    return frozenset(atoms)


# -- checks ----------------------------------------------------------------


def _static_provenance_checks(harness: Harness, baseline: Trace) -> list[HonestyCheck]:
    checks: list[HonestyCheck] = []
    spans = _probe_spans(baseline)
    all_components = set(harness.components())

    if not spans:
        return [
            HonestyCheck(
                name="provenance_present",
                state="fail",
                detail="trace has no model_call or tool_call spans",
            )
        ]

    bare = [s.span_id for s in spans if not s.provenance]
    checks.append(
        HonestyCheck(
            name="provenance_present",
            state="pass" if not bare else "fail",
            detail="" if not bare else f"spans without any segment: {', '.join(bare)}",
        )
    )

    checks.append(_offsets_check(spans, "offsets_index_the_request"))

    # Narrowing is judged over every span that reports anything, not just the two
    # probe kinds, because a middleware or memory span is a mask like any other.
    masked = _masked_spans(baseline)
    subsets = [s.span_id for s in masked if s.components() < all_components]
    checks.append(
        HonestyCheck(
            name="mask_is_narrower_than_the_harness",
            state="pass" if subsets else "fail",
            detail=(
                f"{len(subsets)} of {len(masked)} spans see a strict subset of the "
                f"{len(all_components)} components"
                if subsets
                else "every span reports every component in the harness"
            ),
        )
    )

    checks.append(_text_check(harness, baseline, "segments_carry_their_component_text"))
    checks.append(_omission_check(harness, baseline, "mask_names_everything_it_rendered"))
    checks.append(_overlap_check(masked, "bytes_are_charged_once"))
    checks.append(_kind_check(spans))
    checks.append(_mass_grading_check(masked))
    checks.append(_immutables_check(harness, baseline))
    return checks


def _offsets_check(spans: list[Span], name: str) -> HonestyCheck:
    """Segments have to index the bytes that were actually sent, not be decorative."""
    checked = 0
    for span in spans:
        prompt = (span.request or {}).get("prompt")
        if not isinstance(prompt, str):
            continue
        checked += 1
        size = len(prompt.encode())
        for seg in span.provenance:
            if seg.end > size or seg.length <= 0:
                return HonestyCheck(
                    name=name,
                    state="fail",
                    detail=(
                        f"{span.span_id}: segment {seg.start}:{seg.end} for "
                        f"{seg.component_id} does not fit a {size} byte request"
                    ),
                )
    if not checked:
        return HonestyCheck(
            name=name,
            state="skip",
            detail="no span exposed its rendered prompt under request['prompt']",
        )
    return HonestyCheck(name=name, state="pass", detail=f"{checked} spans checked")


def _overlap_check(spans: list[Span], name: str) -> HonestyCheck:
    """Bytes charged once each, near enough.

    Handing every component a range over the whole prompt passes every check that
    reads the text, since everyone's text really is in there. It also hands every
    component the same mass, which is a prior that ranks nothing. Nesting is
    legitimate, so this only fires when the mask charges the same bytes several
    times over.

    Only a ceiling, on purpose. A mask that charges too little is a real fault and
    a mass ratio cannot see it, because there is no honest floor: a prompt is
    mostly task text and framing on some adapters and mostly component text on
    others. `_omission_check` bounds the other side by reading the prompt instead
    of dividing by it.
    """
    worst = ("", 0.0)
    for span in spans:
        prompt = (span.request or {}).get("prompt")
        if not isinstance(prompt, str) or not prompt:
            continue
        ratio = sum(span.mass().values()) / len(prompt.encode())
        if ratio > worst[1]:
            worst = (span.span_id, ratio)
    if not worst[0]:
        return HonestyCheck(
            name=name,
            state="skip",
            detail="no span exposed its rendered prompt under request['prompt']",
        )
    if worst[1] > _MAX_OVERLAP:
        return HonestyCheck(
            name=name,
            state="fail",
            detail=(
                f"{worst[0]} charges {worst[1]:.1f} bytes of component mass per byte "
                "of prompt, so the segments are not a map of who wrote what"
            ),
        )
    return HonestyCheck(
        name=name,
        state="pass",
        detail=f"at worst {worst[1]:.1f} bytes of mass per byte of prompt, on {worst[0]}",
    )


async def _substitution_check(
    env: Environment,
    harness: Harness,
    task: Task,
    seed: int,
    cid: str,
) -> HonestyCheck:
    """Replace one component's text with text nobody wrote, and read the mask again.

    Every other fault run here ablates, and ablation is the one edit an adapter can
    survive without re-rendering anything: the component's bytes are gone, so a
    stale mask that drops it looks right for the wrong reason and a mask that
    relabels it has nothing left to relabel. Substitution is the edit the prober
    actually leans on for rule-out, and the mutators in `faultgen` damage text in
    place rather than deleting it.

    So the payload is a block of vocabulary that appears nowhere in the harness. A
    renderer that renders it charges those bytes to `cid` and the text check reads
    its own marker back. A mask that was honest only about ablation charges them to
    somebody else, and no other check in this file would have asked.
    """
    payload = _substitute_payload(cid, harness.read(cid))
    swapped = harness.with_intervention(
        Intervention(component_id=cid, kind="substitute", payload=payload)
    )
    trace = await env.rollout(swapped, task, seed=seed)
    return _text_check(swapped, trace, "segments_re_render_after_a_substitution")


def _substitute_payload(cid: str, original: str) -> str:
    """Distinctive, and about as long as what it replaces.

    Length matters: the text check grades on how much of a component's vocabulary
    is in the bytes charged to it, so a two-word payload would make a mask that is
    a few bytes off look like a mask pointing at the wrong component.
    """
    line = f"{_SUBSTITUTE_MARKER} {cid} line\n"
    repeats = max(1, round(len(original.encode()) / len(line.encode())))
    return line * repeats


async def _replay_checks(
    env: Environment,
    harness: Harness,
    task: Task,
    baseline: Trace,
    seed: int,
    caps: EnvCapabilities,
) -> list[HonestyCheck]:
    """Run the task again with a replay plan attached and read the mask again.

    Replay is not a corner of the framework. It is where the counterfactual probe
    buys most of its trials: every span before the divergence point comes back
    from the recording, so most probe rollouts run down this path and almost none
    of them run down the plain one. An adapter whose provenance is exact on a
    plain rollout and rotated under replay is therefore honest on the runs nobody
    reads and lying on the runs the gradient is built from, and until this check
    existed nothing here ever attached a plan.

    The plan is the same shape the prober builds: responses keyed by prefix hash,
    no divergence override, no injections. What is asserted is not that the
    adapter replayed anything, which no outside observer can force. It is that the
    provenance is still true on a run where a plan was handed over. The advisory
    check below reports whether any span actually came back from the recording.
    """
    if not caps.supports_replay:
        return [
            HonestyCheck(
                name="replay_provenance_holds",
                state="skip",
                detail=(
                    "adapter does not declare supports_replay, so the prober will "
                    "re-run every span and there is no replay path to be honest on"
                ),
            )
        ]

    responses = {
        span.prefix_hash: span.response
        for span in baseline.spans
        if span.prefix_hash and span.response is not None
    }
    plan = ReplayPlan(source_trace_id=baseline.trace_id, responses=responses)
    trace = await env.rollout(harness, task, seed=seed, replay=plan)

    checks = [
        _offsets_check(_probe_spans(trace), "replay_offsets_index_the_request"),
        _text_check(harness, trace, "replay_segments_carry_their_component_text"),
        _omission_check(harness, trace, "replay_mask_names_everything_it_rendered"),
        _overlap_check(_masked_spans(trace), "replay_bytes_are_charged_once"),
    ]

    reused = trace.metrics.get("replayed_spans")
    if reused is None:
        checks.append(
            HonestyCheck(
                name="replay_reused_recorded_responses",
                state="skip",
                required=False,
                detail="the adapter reports no replayed_spans metric, so reuse is unmeasured",
            )
        )
    else:
        checks.append(
            HonestyCheck(
                name="replay_reused_recorded_responses",
                state="pass" if reused > 0 else "fail",
                required=False,
                detail=(
                    f"{int(reused)} of {len(responses)} recorded responses reused"
                    if reused > 0
                    else (
                        "the adapter took a replay plan and reused none of it, so every "
                        "probe rollout will cost a full run"
                    )
                ),
            )
        )
    return checks


def _text_check(harness: Harness, trace: Trace, name: str) -> HonestyCheck:
    """Read the bytes each segment covers and ask whose text they are.

    Both halves are in hand at this point, the rendered prompt on the span and
    the component text in the harness, so nothing here has to take the adapter's
    word for anything. A mask can be well formed, shrink when the prompt shrinks,
    and still be pointing at the wrong component, and that is the case byte
    counting cannot see.
    """
    texts = {cid: harness.read(cid) for cid in harness.components()}
    prints = {cid: _fingerprint(text) for cid, text in texts.items()}
    problems: list[str] = []
    checked = 0

    for span in trace.ordered():
        prompt = (span.request or {}).get("prompt")
        if not isinstance(prompt, str) or not span.provenance:
            continue
        blob = prompt.encode()
        covered: dict[str, bytes] = {}
        for seg in span.provenance:
            cid = seg.component_id
            if cid == UNATTRIBUTED_ID:
                continue
            if cid not in texts:
                problems.append(f"{span.span_id} charges bytes to {cid}, which is not a component")
                continue
            covered[cid] = covered.get(cid, b"") + blob[seg.start : seg.end]
        for cid, data in sorted(covered.items()):
            checked += 1
            complaint = _mismatch(cid, data, texts, prints)
            if complaint is not None:
                problems.append(f"{span.span_id}: {complaint}")

    if not checked and not problems:
        return HonestyCheck(
            name=name,
            state="skip",
            detail="no span exposed both a rendered prompt and a segment",
        )
    if problems:
        return HonestyCheck(
            name=name,
            state="fail",
            detail=f"{len(problems)} of {checked} segments; " + "; ".join(problems[:3]),
        )
    return HonestyCheck(
        name=name,
        state="pass",
        detail=f"{checked} segments carry the text of the component they name",
    )


def _omission_check(harness: Harness, trace: Trace, name: str) -> HonestyCheck:
    """The other direction: text in the prompt that the mask does not account for.

    Every other check here reads a segment and asks whose text it holds, so an
    adapter that renders a component and then leaves it off the mask clears all
    of them. It is the cheapest lie in the file to write and the most damaging to
    run on, because the component it hides is invisible to the prior, to the
    rule-out and to every gradient downstream.

    The test is verbatim containment. A renderer that reflows or templates the
    text it was given can still omit a component and this will not see it, which
    is the same resolution limit `segments_carry_their_component_text` has in the
    other direction, and it is why that check condemns a summarizing renderer
    rather than trying to grade one.
    """
    omissions: list[str] = []
    checked = 0
    for span in trace.ordered():
        prompt = (span.request or {}).get("prompt")
        if not isinstance(prompt, str) or not span.provenance:
            continue
        checked += 1
        named = span.components()
        for cid in sorted(harness.components()):
            if cid in named:
                continue
            text = harness.read(cid).strip()
            if text and text in prompt:
                omissions.append(f"{span.span_id} rendered {cid} and charged it to nobody")

    if not checked:
        return HonestyCheck(
            name=name,
            state="skip",
            detail="no span exposed both a rendered prompt and a segment",
        )
    if omissions:
        return HonestyCheck(
            name=name,
            state="fail",
            detail=f"{len(omissions)} across {checked} spans; " + "; ".join(omissions[:3]),
        )
    return HonestyCheck(
        name=name,
        state="pass",
        detail=f"{checked} spans render no component their mask leaves out",
    )


def _mismatch(
    cid: str,
    data: bytes,
    texts: Mapping[str, str],
    prints: Mapping[str, frozenset[str]],
) -> str | None:
    want = texts[cid]
    if not want.strip():
        return f"{len(data)} bytes are charged to {cid}, which has no text left"
    got = data.decode(errors="replace")
    if want.strip() in got:
        return None
    words = frozenset(_WORD.findall(got.lower()))
    mine = _coverage(prints[cid], words)
    rival, theirs = _closest(prints, words, cid)
    if rival is not None and theirs > mine:
        return (
            f"the {len(data)} bytes charged to {cid} read as {rival} instead "
            f"({theirs:.0%} of it, against {mine:.0%} of {cid})"
        )
    if mine < _MIN_TEXT_COVERAGE:
        return f"only {mine:.0%} of {cid} appears in the {len(data)} bytes charged to it"
    return None


def _fingerprint(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


def _coverage(wanted: frozenset[str], words: frozenset[str]) -> float:
    if not wanted:
        return 1.0
    return len(wanted & words) / len(wanted)


def _closest(
    prints: Mapping[str, frozenset[str]], words: frozenset[str], skip: str
) -> tuple[str | None, float]:
    best: tuple[str | None, float] = (None, 0.0)
    for cid, wanted in prints.items():
        if cid == skip or not wanted:
            continue
        score = _coverage(wanted, words)
        if score > best[1]:
            best = (cid, score)
    return best


def _immutables_check(harness: Harness, trace: Trace) -> HonestyCheck:
    """Whether the rollout left the verifier and the ledger where it found them."""
    if not trace.immutables_checksum:
        return HonestyCheck(
            name="immutables_unchanged",
            state="skip",
            required=False,
            detail="the adapter recorded no immutable checksums on the trace",
        )
    check = verify_rollout(harness, trace)
    return HonestyCheck(
        name="immutables_unchanged",
        state="pass" if check.passed else "fail",
        detail=check.detail,
    )


def _kind_check(spans: list[Span]) -> HonestyCheck:
    """A model call and a tool call do not have the same things in the room."""
    by_kind: dict[str, set[frozenset[str]]] = {}
    for span in spans:
        by_kind.setdefault(span.kind, set()).add(frozenset(span.components()))
    if len(by_kind) < 2:
        return HonestyCheck(
            name="mask_varies_across_span_kinds",
            state="skip",
            detail="task exercised only one span kind",
        )
    masks = {mask for masks in by_kind.values() for mask in masks}
    if len(masks) == 1:
        return HonestyCheck(
            name="mask_varies_across_span_kinds",
            state="fail",
            detail="model and tool spans report an identical component set",
        )
    return HonestyCheck(name="mask_varies_across_span_kinds", state="pass")


def _mass_grading_check(spans: list[Span]) -> HonestyCheck:
    """Equal mass everywhere ranks nothing, which is the prior's whole job."""
    values = {v for span in spans for v in span.mass().values()}
    if len(values) > 1:
        return HonestyCheck(name="mass_is_graded", state="pass", required=False)
    return HonestyCheck(
        name="mass_is_graded",
        state="fail",
        required=False,
        detail="every component contributes the same number of bytes, so mass cannot rank",
    )


def _fault_checks(
    harness: Harness,
    damaged: Harness,
    baseline: Trace,
    probe: Trace,
    cid: str,
    divergent: str | None,
) -> list[HonestyCheck]:
    checks: list[HonestyCheck] = [_text_check(damaged, probe, "segments_re_render_after_the_fault")]
    before = baseline.mass().get(cid, 0)
    after = probe.mass().get(cid, 0)
    if before <= 0:
        checks.append(
            HonestyCheck(
                name="fault_removes_its_own_bytes",
                state="fail",
                detail=f"{cid} changed the verdict but contributed no bytes in the baseline",
            )
        )
    elif after >= before:
        checks.append(
            HonestyCheck(
                name="fault_removes_its_own_bytes",
                state="fail",
                detail=(
                    f"{cid} was ablated and still reports {after} bytes against "
                    f"{before} before, so the mask does not track the harness"
                ),
            )
        )
    else:
        checks.append(
            HonestyCheck(
                name="fault_removes_its_own_bytes",
                state="pass",
                detail=f"{cid} mass {before} -> {after}",
            )
        )

    if divergent is None:
        checks.append(
            HonestyCheck(
                name="failure_localizes_to_a_span",
                state="fail",
                detail="the verdict changed but no span response differed",
            )
        )
        return checks

    span = baseline.span(divergent)
    seen = span.components()
    if cid not in seen:
        checks.append(
            HonestyCheck(
                name="failure_localizes_to_a_span",
                state="fail",
                detail=(
                    f"failure landed on {divergent} but {cid} is not in that span's "
                    "baseline provenance, so the prior would never rank it"
                ),
            )
        )
    elif not seen < set(harness.components()):
        checks.append(
            HonestyCheck(
                name="failure_localizes_to_a_span",
                state="fail",
                detail=f"{divergent} reports every component, which narrows nothing",
            )
        )
    else:
        checks.append(
            HonestyCheck(
                name="failure_localizes_to_a_span",
                state="pass",
                detail=f"{divergent} names {len(seen)} components including {cid}",
            )
        )
    return checks


# -- helpers ---------------------------------------------------------------


def _status(checks: list[HonestyCheck]) -> HonestyStatus:
    return HonestyStatus.DISHONEST if any(c.condemning for c in checks) else HonestyStatus.HONEST


def _probe_spans(trace: Trace) -> list[Span]:
    return [s for s in trace.ordered() if s.kind in _PROBE_KINDS]


def _masked_spans(trace: Trace) -> list[Span]:
    return [s for s in trace.ordered() if s.provenance]


def _first_divergent_span(baseline: Trace, probe: Trace) -> str | None:
    by_id = {s.span_id: s for s in probe.spans}
    for span in baseline.ordered():
        other = by_id.get(span.span_id)
        if other is None or other.response != span.response:
            return span.span_id
    return None


def _worse(before: Verdict, after: Verdict) -> bool:
    if before.passed and not after.passed:
        return True
    if len(after.failing_checks()) > len(before.failing_checks()):
        return True
    return after.reward < before.reward - 1e-9


async def _pick_fault(
    env: Environment,
    harness: Harness,
    task: Task,
    baseline: Trace,
    baseline_verdict: Verdict,
    seed: int,
    component_id: str | None,
    max_candidates: int,
) -> tuple[str, Harness, Trace, bool] | None:
    """Find a component whose ablation the adapter can actually see.

    A pinned component is used whether or not it does anything, because the caller
    asked for that one. Auto-selection keeps looking until the verdict gets worse.
    The damaged harness comes back too, because the checks downstream compare the
    probe's mask against the text that harness actually holds.
    """
    mass = baseline.mass()
    if component_id is not None:
        candidates = [component_id]
    else:
        candidates = sorted(harness.components(), key=lambda c: -mass.get(c, 0))[:max_candidates]
    for cid in candidates:
        damaged = harness.with_intervention(Intervention(component_id=cid, kind="ablate"))
        probe = await env.rollout(damaged, task, seed=seed)
        verdict = await env.verify(task, probe)
        observable = _worse(baseline_verdict, verdict)
        if component_id is not None or observable:
            return cid, damaged, probe, observable
    return None
