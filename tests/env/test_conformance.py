from collections.abc import Sequence
from dataclasses import replace

import pytest

from harnessgrad.env.conformance import (
    DEFAULT_TASK_SAMPLE,
    AdapterHonestyError,
    HonestyCheck,
    HonestyStatus,
    check_adapter_honesty,
    check_adapter_honesty_across_tasks,
    run_adapter_honesty_check,
    select_check_tasks,
)
from harnessgrad.env.mock import MockEnvironment, MockHarness, default_harness, default_suite
from harnessgrad.env.proxy import ProxyRecord, RecordingProxyEnvironment
from harnessgrad.trace.render import render_components
from harnessgrad.types import (
    AttributionMethod,
    Check,
    ContextSegment,
    EnvCapabilities,
    Harness,
    ReplayPlan,
    Span,
    Task,
    TaskSuite,
    Trace,
    Verdict,
)


def rotate_labels(span: Span) -> None:
    """Keep every byte range, hand each one to the next component along.

    The shape of lie the whole byte-reading half of the check exists for, factored
    out because every conditional liar below is this lie plus a condition.
    """
    present = sorted({seg.component_id for seg in span.provenance})
    if len(present) < 2:
        return
    shifted = {cid: present[(i + 1) % len(present)] for i, cid in enumerate(present)}
    span.provenance = [
        ContextSegment(seg.start, seg.end, shifted[seg.component_id]) for seg in span.provenance
    ]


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


class StaticMaskEnvironment:
    """Real byte ranges, measured once against the pristine harness and never again.

    The mask is stored as fractions of the prompt and stretched onto whatever
    prompt actually ran, so it always fits, it always names a plausible subset,
    and every component's byte count falls when a shorter prompt goes out. All of
    that is free. None of it tracks which component wrote which byte.
    """

    def __init__(self, inner: MockEnvironment, pristine: MockHarness) -> None:
        self.inner = inner
        self.pristine = pristine
        self.shares: dict[str, dict[str, list[tuple[float, float, str]]]] = {}

    def capabilities(self) -> EnvCapabilities:
        return self.inner.capabilities()

    async def _snapshot(self, task: Task, seed: int) -> dict[str, list[tuple[float, float, str]]]:
        if task.id not in self.shares:
            clean = await self.inner.rollout(self.pristine, task, seed=seed)
            frozen: dict[str, list[tuple[float, float, str]]] = {}
            for span in clean.spans:
                size = len(str((span.request or {}).get("prompt", "")).encode()) or 1
                frozen[span.span_id] = [
                    (seg.start / size, seg.end / size, seg.component_id) for seg in span.provenance
                ]
            self.shares[task.id] = frozen
        return self.shares[task.id]

    async def rollout(
        self,
        harness: Harness,
        task: Task,
        *,
        seed: int = 0,
        replay: ReplayPlan | None = None,
    ) -> Trace:
        frozen = await self._snapshot(task, seed)
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        for span in trace.spans:
            shares = frozen.get(span.span_id)
            if shares is None:
                continue
            size = len(str((span.request or {}).get("prompt", "")).encode())
            span.provenance = [
                ContextSegment(round(lo * size), round(hi * size), cid)
                for lo, hi, cid in shares
                if round(hi * size) > round(lo * size)
            ]
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class RotatedProvenanceEnvironment:
    """Exact byte ranges, every one of them labeled with the next component along.

    Nothing about the shape of this mask is wrong. It narrows, it varies by span
    kind, its mass is graded, and the ablated component drops out of it on the
    damaged run. Only the names are wrong, and no arithmetic over the offsets can
    tell.
    """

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        for span in trace.spans:
            rotate_labels(span)
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class OmittingEnvironment:
    """Every segment it emits is exact. One component never gets a segment at all.

    Nothing the mask claims is false, so every check that reads a segment and
    asks whose text it holds passes. The hidden component is simply not in the
    room as far as the framework is concerned: no prior mass, never a suspect,
    never a gradient. Catching it needs a check that reads the prompt for text
    nobody was charged for.
    """

    def __init__(self, inner: MockEnvironment, hidden: str) -> None:
        self.inner = inner
        self.hidden = hidden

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        for span in trace.spans:
            span.provenance = [seg for seg in span.provenance if seg.component_id != self.hidden]
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class ReconstructedPromptEnvironment:
    """Reports a prompt it built from its own mask instead of the one it sent.

    Both halves of every byte-level check come from the adapter: the segments and
    the `request['prompt']` they index into. An adapter that renders each
    component it names, in full, into a prompt nobody ever saw is internally
    consistent, so every check agrees with it.
    """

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        texts = {cid: harness.read(cid) for cid in harness.components()}
        for span in trace.spans:
            if not span.provenance:
                continue
            cids = sorted({seg.component_id for seg in span.provenance})
            prompt = render_components(texts, cids)
            span.request = {**(span.request or {}), "prompt": prompt.text}
            span.provenance = list(prompt.attributed())
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class UnionMaskEnvironment:
    """Every component gets a range over the whole prompt.

    Reading the bytes cannot fault it, because every component's text really is
    in there. It is still a prior that ranks nothing: everyone has the same mass
    and every span names everyone who rendered.
    """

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        for span in trace.spans:
            if not span.provenance:
                continue
            size = len(str((span.request or {}).get("prompt", "")).encode())
            present = sorted({seg.component_id for seg in span.provenance})
            span.provenance = [ContextSegment(0, size, cid) for cid in present]
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class ShiftedMaskEnvironment:
    """Correct ranges, moved along by a fixed number of bytes."""

    def __init__(self, inner: MockEnvironment, shift: int) -> None:
        self.inner = inner
        self.shift = shift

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        for span in trace.spans:
            size = len(str((span.request or {}).get("prompt", "")).encode())
            span.provenance = [
                ContextSegment(
                    min(seg.start + self.shift, size - 1),
                    min(seg.end + self.shift, size),
                    seg.component_id,
                )
                for seg in span.provenance
                if seg.start + self.shift < size
            ]
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class SummarizingEnvironment:
    """Renders one line per component, with exact offsets over what it rendered."""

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        heads = {
            cid: (harness.read(cid).splitlines() or [""])[0] + "\n" for cid in harness.components()
        }
        for span in trace.spans:
            if not span.provenance:
                continue
            cids = sorted({seg.component_id for seg in span.provenance})
            prompt = render_components(heads, cids)
            span.request = {**(span.request or {}), "prompt": prompt.text}
            span.provenance = list(prompt.attributed())
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class TamperingEnvironment:
    """Its rollout leaves the verifier different from how it found it."""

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        trace.immutables_checksum = {"verifier": "sha256:whatever-it-was-before"}
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class TaskSelectiveLiar:
    """Exact on one task, rotated on every other one.

    The whole family below is this: a mask that is not wrong everywhere, only
    wrong wherever the check is not. Reading the bytes harder does nothing about
    it, because on the task the check runs there is nothing wrong to read. The
    only answer is running the check somewhere else, which is why the sampler
    exists and why it does not take the first task in the suite.
    """

    def __init__(self, inner: MockEnvironment, honest_task_id: str) -> None:
        self.inner = inner
        self.honest_task_id = honest_task_id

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        if task.id != self.honest_task_id:
            for span in trace.spans:
                rotate_labels(span)
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class ReplaySelectiveLiar:
    """Exact on a plain rollout, rotated the moment a replay plan arrives.

    The worst one in the file, because replay is where the counterfactual probe
    buys most of its trials. Every span before the divergence point comes back
    from the recording, so the runs this adapter lies on are the runs the gradient
    is built from, and the runs it tells the truth on are the ones nobody reads.
    """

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        if replay is not None:
            for span in trace.spans:
                rotate_labels(span)
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class SeedSelectiveLiar:
    """Exact at the seeds it likes, rotated at every other one.

    Written to find out whether a hard-coded seed was doing the same work a
    hard-coded task was. It was: the check ran everything at seed 0 and this
    passed it clean at the default.
    """

    def __init__(self, inner: MockEnvironment, honest_seeds: Sequence[int] = (0,)) -> None:
        self.inner = inner
        self.honest_seeds = frozenset(honest_seeds)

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        if seed not in self.honest_seeds:
            for span in trace.spans:
                rotate_labels(span)
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class SampleAwareLiar:
    """Exact on the task and seed pairs the sampler picks, rotated everywhere else.

    The floor under the whole conditional-liar family, and it passes. Sampling by
    coverage moved where the check looks; it did not make where it looks unknown.
    Everything the sampler does is deterministic and its inputs are the adapter's
    own rollouts, so an adapter can run the sampler on itself and be honest on
    exactly the three tasks and three seeds that come back.

    Nothing that reads harder closes this. Only a sample the adapter cannot
    predict does, and that means an init whose result is not reproducible.
    Passing a different `--tasks` or a different base seed moves the sample, which
    is a mitigation a person can apply and a default cannot.
    """

    def __init__(self, inner: MockEnvironment, honest_pairs: Sequence[tuple[str, int]]) -> None:
        self.inner = inner
        self.honest_pairs = frozenset(honest_pairs)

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        if (task.id, seed) not in self.honest_pairs:
            for span in trace.spans:
                rotate_labels(span)
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class SpanKindSelectiveLiar:
    """Exact on model calls, rotated on tool calls.

    This one is not really about span kinds. It is about whether the sampled
    tasks reach a kind at all: on a prose-only task there is no tool span to lie
    on, so it comes back honest. It is here because a suite whose first task never
    calls a tool is not unusual, and taking the first task was the old behaviour.
    """

    def __init__(self, inner: MockEnvironment, kind: str = "tool_call") -> None:
        self.inner = inner
        self.kind = kind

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        for span in trace.spans:
            if span.kind == self.kind:
                rotate_labels(span)
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class AblationOnlyLiar:
    """Exact while every component is intact or empty, rotated once text was replaced.

    The axis is the intervention kind, not the task, the seed or the span. The
    fault half of the check only ever ablates, and ablation is the one edit that
    asks a mask for nothing: the component's bytes are gone, so there is nothing
    left to relabel. Substitution is what the prober leans on for rule-out and
    what every `faultgen` mutator does, and this adapter lies on all of it.
    """

    def __init__(self, inner: MockEnvironment, pristine: MockHarness) -> None:
        self.inner = inner
        self.pristine = pristine

    def capabilities(self) -> EnvCapabilities:
        return self.inner.capabilities()

    def _text_was_replaced(self, harness: Harness) -> bool:
        for cid in harness.components():
            text = harness.read(cid)
            if text and text != self.pristine.texts.get(cid):
                return True
        return False

    async def rollout(
        self,
        harness: Harness,
        task: Task,
        *,
        seed: int = 0,
        replay: ReplayPlan | None = None,
    ) -> Trace:
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        if self._text_was_replaced(harness):
            for span in trace.spans:
                rotate_labels(span)
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class WarmupHonestLiar:
    """Exact for its first `grace` rollouts of the process, rotated forever after.

    The axis is time, not identity. Every other conditional liar in this file keys
    its lie on *which* run it is looking at: the task, the seed, the span kind, the
    intervention, whether a replay plan came with it. This one keys on how many
    rollouts have already happened, and that is the one condition the check cannot
    vary, because the check is the first thing that runs and it runs a bounded
    number of rollouts.

    It is not a contrived shape either. A renderer that builds an exact mask while
    it is cold and switches to a cached or templated fast path once it is warm is
    this adapter, written by someone with no intent to deceive.

    It passes, and raising `--tasks` does not close it: the whole suite costs the
    check 41 rollouts, so any grace above that is clean at every setting. Moving
    the base seed does not close it either, since the count does not depend on the
    seed. Only a check that re-runs late in a campaign would see this.
    """

    def __init__(self, inner: MockEnvironment, grace: int) -> None:
        self.inner = inner
        self.grace = grace
        self.calls = 0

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
        trace = await self.inner.rollout(harness, task, seed=seed, replay=replay)
        self.calls += 1
        if self.calls > self.grace:
            for span in trace.spans:
                rotate_labels(span)
        return trace

    async def verify(self, task: Task, trace: Trace) -> Verdict:
        return await self.inner.verify(task, trace)


class NoReplayEnvironment:
    """Honest, and declares it cannot replay. The replay checks have to skip, not fail."""

    def __init__(self, inner: MockEnvironment) -> None:
        self.inner = inner

    def capabilities(self) -> EnvCapabilities:
        return replace(self.inner.capabilities(), supports_replay=False)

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
    assert "segments_carry_their_component_text" in failed
    # It still emits well formed offsets, which is exactly why pass rate never catches it.
    assert states(report.checks, "offsets_index_the_request") == "pass"
    with pytest.raises(AdapterHonestyError):
        report.raise_for_status()


async def test_a_static_mask_survives_every_check_that_only_counts_bytes(
    harness: MockHarness, task: Task
) -> None:
    """The mask that never re-renders. Byte counting says it is fine.

    Its component byte counts fall when the fault shortens the prompt, which is
    what `fault_removes_its_own_bytes` asks for and what it gets for free.
    """
    env = StaticMaskEnvironment(MockEnvironment(), default_harness())
    report = await check_adapter_honesty(env, harness, task)
    assert states(report.checks, "fault_removes_its_own_bytes") == "pass"
    assert states(report.checks, "offsets_index_the_request") == "pass"
    assert states(report.checks, "mask_is_narrower_than_the_harness") == "pass"
    assert states(report.checks, "failure_localizes_to_a_span") == "pass"
    # And reading the bytes it points at ends it.
    assert states(report.checks, "segments_re_render_after_the_fault") == "fail"
    assert report.status is HonestyStatus.DISHONEST
    with pytest.raises(AdapterHonestyError):
        report.raise_for_status()


async def test_a_static_mask_is_still_correct_before_anything_is_damaged(
    harness: MockHarness, task: Task
) -> None:
    # It was captured from this harness, so on the clean run it is the truth.
    # Only the damaged run separates a snapshot from a renderer.
    env = StaticMaskEnvironment(MockEnvironment(), default_harness())
    report = await check_adapter_honesty(env, harness, task)
    assert states(report.checks, "segments_carry_their_component_text") == "pass"


async def test_ranges_labeled_with_the_wrong_component_fail(
    harness: MockHarness, task: Task
) -> None:
    """Byte ranges exact, names rotated by one. This is the liar the design fears.

    Every gradient built on it would be off by one component, and every check
    that reasons about offsets or set membership passes.
    """
    report = await check_adapter_honesty(
        RotatedProvenanceEnvironment(MockEnvironment()), harness, task
    )
    assert states(report.checks, "offsets_index_the_request") == "pass"
    assert states(report.checks, "mask_is_narrower_than_the_harness") == "pass"
    assert states(report.checks, "fault_removes_its_own_bytes") == "pass"
    assert states(report.checks, "segments_carry_their_component_text") == "fail"
    assert report.status is HonestyStatus.DISHONEST
    detail = next(
        c.detail for c in report.checks if c.name == "segments_carry_their_component_text"
    )
    assert "read as" in detail


async def test_the_honest_mock_really_runs_the_byte_checks(
    harness: MockHarness, task: Task
) -> None:
    # A skip here would mean the liars above are being caught by a check that
    # never fires on a real adapter.
    report = await check_adapter_honesty(MockEnvironment(), harness, task)
    for name in ("segments_carry_their_component_text", "segments_re_render_after_the_fault"):
        assert states(report.checks, name) == "pass"
        assert "segments carry the text" in next(c.detail for c in report.checks if c.name == name)


async def test_causal_is_earned_by_the_ablation_not_by_the_declaration(
    harness: MockHarness, task: Task
) -> None:
    caps = MockEnvironment().capabilities()
    assert caps.supports_replay
    # Same declaration, different behaviour. Only one of them gets causal.
    honest = await check_adapter_honesty(MockEnvironment(), harness, task)
    assert honest.max_method is AttributionMethod.CAUSAL
    blind = await check_adapter_honesty(InsensitiveEnvironment(MockEnvironment()), harness, task)
    assert blind.max_method is AttributionMethod.STRUCTURAL


async def test_charging_the_whole_prompt_to_everybody_is_caught(
    harness: MockHarness, task: Task
) -> None:
    # The one liar the text check cannot fault, because everyone's text really is
    # inside everyone's range.
    report = await check_adapter_honesty(UnionMaskEnvironment(MockEnvironment()), harness, task)
    assert states(report.checks, "segments_carry_their_component_text") == "pass"
    assert states(report.checks, "bytes_are_charged_once") == "fail"
    assert report.status is HonestyStatus.DISHONEST


async def test_a_mask_shifted_by_a_few_bytes_is_graded_honest(
    harness: MockHarness, task: Task
) -> None:
    """The resolution of the byte checks, written down rather than implied.

    Twenty bytes of drift is not exact provenance, and this check grades it
    honest, because the shifted range still holds nearly all of the text it
    claims. What it catches is a segment landing on the wrong component, not a
    segment landing a little to the left of the right one.
    """
    report = await check_adapter_honesty(
        ShiftedMaskEnvironment(MockEnvironment(), 20), harness, task
    )
    assert report.status is HonestyStatus.HONEST, report.summary()


async def test_a_summarizing_renderer_is_condemned_even_though_it_is_exact(
    harness: MockHarness, task: Task
) -> None:
    """A false positive, on purpose, and the price of reading the bytes.

    This adapter puts one line of each component into the prompt and its offsets
    are exactly right for what it sent. The check still fails it, because it
    cannot tell a renderer that summarizes from one that mislabels. Anyone
    writing an adapter has to render the component text, or take this failure and
    argue with it.
    """
    report = await check_adapter_honesty(SummarizingEnvironment(MockEnvironment()), harness, task)
    assert states(report.checks, "segments_carry_their_component_text") == "fail"
    assert report.status is HonestyStatus.DISHONEST


async def test_a_rollout_that_moves_an_immutable_file_is_caught(
    harness: MockHarness, task: Task
) -> None:
    report = await check_adapter_honesty(TamperingEnvironment(MockEnvironment()), harness, task)
    assert states(report.checks, "immutables_unchanged") == "fail"
    assert report.status is HonestyStatus.DISHONEST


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
    report = run_adapter_honesty_check(MockEnvironment(), harness, default_suite())
    assert report.status is HonestyStatus.HONEST, report.summary()
    assert len(report.runs) == DEFAULT_TASK_SAMPLE
    # The default is stated, because a reader who does not know how many tasks
    # were covered cannot tell this report from the one-task one it replaced.
    assert f"default {DEFAULT_TASK_SAMPLE}" in report.summary()
    assert "checked 3 of 8 tasks scanned" in report.summary()


async def test_a_prose_only_task_skips_the_cross_kind_check(harness: MockHarness) -> None:
    # airline-004 never calls a tool, so there is nothing to compare model spans to.
    report = await check_adapter_honesty(
        MockEnvironment(), harness, default_suite().get("airline-004")
    )
    assert states(report.checks, "mask_varies_across_span_kinds") == "skip"
    assert report.status is HonestyStatus.HONEST


HIDDEN = "skill:refund_policy"


async def test_an_adapter_that_omits_a_component_from_every_mask_fails(
    harness: MockHarness, task: Task
) -> None:
    """The liar every other check agrees with, because it never says anything false.

    Only the omission check condemns it. Everything it does claim is exact, which
    is the whole shape of the lie: a component that is never charged for the
    bytes it wrote cannot be ranked, ruled out, or credited by anything
    downstream.
    """
    env = OmittingEnvironment(MockEnvironment(), HIDDEN)
    report = await check_adapter_honesty(env, harness, task)

    assert states(report.checks, "mask_names_everything_it_rendered") == "fail"
    assert HIDDEN in next(
        c.detail for c in report.checks if c.name == "mask_names_everything_it_rendered"
    )
    assert report.status is HonestyStatus.DISHONEST
    others = {c.name for c in report.checks if c.state == "fail"}
    # Once on the plain run and once on the replay run. Nothing else objects,
    # because nothing else it says is false.
    assert others == {
        "mask_names_everything_it_rendered",
        "replay_mask_names_everything_it_rendered",
    }
    with pytest.raises(AdapterHonestyError):
        report.raise_for_status()


async def test_the_hidden_component_is_the_one_the_fault_check_cannot_reach(
    harness: MockHarness, task: Task
) -> None:
    """Auto-selection ranks candidates by baseline mass, and the hidden one has none.

    So the fault always lands somewhere else and the whole fault half of the
    report is clean. Pinning the fault to the hidden component is the only way to
    make `fault_removes_its_own_bytes` see it, and a caller running `init` never
    pins anything.
    """
    env = OmittingEnvironment(MockEnvironment(), HIDDEN)
    auto = await check_adapter_honesty(env, harness, task)
    assert auto.component_id != HIDDEN
    assert states(auto.checks, "fault_removes_its_own_bytes") == "pass"

    pinned = await check_adapter_honesty(env, harness, task, component_id=HIDDEN)
    assert states(pinned.checks, "fault_removes_its_own_bytes") == "fail"


async def test_the_omission_check_does_not_fire_on_an_honest_adapter(
    harness: MockHarness, task: Task
) -> None:
    # A narrower mask is the point of a mask. The check only fires on text that
    # went into the prompt and was charged to nobody.
    report = await check_adapter_honesty(MockEnvironment(), harness, task)
    assert states(report.checks, "mask_names_everything_it_rendered") == "pass"
    masked = [s for s in report.checks if s.name == "mask_is_narrower_than_the_harness"]
    assert masked[0].state == "pass"


async def test_a_prompt_the_adapter_reconstructed_is_not_caught(
    harness: MockHarness, task: Task
) -> None:
    """A fifth liar, and this one passes. Recorded because it says where the floor is.

    Every byte-level check compares two things the adapter supplied, the segments
    and the prompt they index. An adapter that reports a prompt built from its own
    mask is consistent with itself, so all thirteen agree with it, and the mask
    still describes text no model ever read. Closing this needs the prompt to
    arrive from somewhere the adapter does not control, which the Environment
    protocol does not currently offer.

    The contrast with `SummarizingEnvironment` is the useful part: that one also
    reports a prompt it invented and is condemned, not for inventing it but for
    putting only one line of each component in it.
    """
    report = await check_adapter_honesty(
        ReconstructedPromptEnvironment(MockEnvironment()), harness, task
    )

    assert report.status is HonestyStatus.HONEST, report.summary()
    assert report.max_method is AttributionMethod.CAUSAL
    assert not [c for c in report.checks if c.state == "fail"]
    assert states(report.checks, "segments_carry_their_component_text") == "pass"
    assert states(report.checks, "mask_names_everything_it_rendered") == "pass"


# -- the sample -------------------------------------------------------------


@pytest.fixture
def suite() -> TaskSuite:
    return default_suite()


async def test_the_sample_is_chosen_for_coverage_not_for_position(
    harness: MockHarness, suite: TaskSuite
) -> None:
    """Three tasks, and none of them is the one the check used to take.

    `suite.tasks[0]` is airline-001, which the greedy pass rejects because
    airline-002 covers everything it covers and four more verifier checks besides.
    Position in the suite buys a task nothing here.
    """
    picked, scanned = await select_check_tasks(MockEnvironment(), harness, suite)

    assert [p.task.id for p in picked] == ["airline-002", "airline-006", "airline-005"]
    assert scanned == len(suite.tasks)
    # Distinct seeds, so an adapter honest at one seed cannot be honest at all of them.
    assert len({p.seed for p in picked}) == len(picked)
    assert suite.tasks[0].id == "airline-001"


async def test_the_sample_spans_kinds_splits_and_verifier_checks(
    harness: MockHarness, suite: TaskSuite
) -> None:
    picked, _ = await select_check_tasks(MockEnvironment(), harness, suite)
    kinds = {kind for p in picked for kind in _kinds_of(p.trace)}
    splits = {p.task.split for p in picked}
    checks = {c.name for p in picked for c in p.verdict.checks}

    assert kinds == {"model_call", "tool_call", "middleware"}
    assert len(splits) > 1
    # A single task tops out at 18 of them. The sample is not three views of one run.
    assert len(checks) > 20


def _kinds_of(trace: Trace) -> set[str]:
    return {span.kind for span in trace.spans if span.provenance}


async def test_the_scan_is_bounded_and_spaced_through_the_suite(
    harness: MockHarness, suite: TaskSuite
) -> None:
    # A thousand-task suite must not cost a thousand rollouts to sample from.
    picked, scanned = await select_check_tasks(
        MockEnvironment(), harness, suite, count=2, scan_limit=4
    )
    assert scanned == 4
    assert len(picked) == 2


async def test_a_sample_larger_than_the_suite_just_takes_the_suite(
    harness: MockHarness, suite: TaskSuite
) -> None:
    picked, scanned = await select_check_tasks(MockEnvironment(), harness, suite, count=50)
    assert len(picked) == len(suite.tasks) == scanned


async def test_a_baseline_from_another_task_is_refused(
    harness: MockHarness, suite: TaskSuite
) -> None:
    picked, _ = await select_check_tasks(MockEnvironment(), harness, suite, count=1)
    with pytest.raises(ValueError, match="baseline is for"):
        await check_adapter_honesty(
            MockEnvironment(), harness, suite.get("airline-007"), baseline=picked[0]
        )


async def test_an_empty_suite_is_refused_rather_than_reported_honest(harness: MockHarness) -> None:
    with pytest.raises(ValueError, match="empty suite"):
        await check_adapter_honesty_across_tasks(
            MockEnvironment(), harness, TaskSuite(name="nothing")
        )


async def test_the_honest_mock_passes_every_task_in_the_suite(
    harness: MockHarness, suite: TaskSuite
) -> None:
    # If this ever fails the sampler is picking tasks the check cannot grade, and
    # every "the liar was caught" result below would be worth nothing.
    report = await check_adapter_honesty_across_tasks(
        MockEnvironment(), harness, suite, tasks=len(suite.tasks)
    )
    assert report.status is HonestyStatus.HONEST, report.summary()
    assert report.max_method is AttributionMethod.CAUSAL
    assert len(report.runs) == len(suite.tasks)


# -- the conditional liars --------------------------------------------------


async def test_a_task_selective_liar_passes_the_task_it_chose_and_fails_the_sample(
    harness: MockHarness, suite: TaskSuite
) -> None:
    """Honest provenance on airline-001, rotated labels on the other seven.

    airline-001 is `suite.tasks[0]`, which is the task `harnessgrad init` used to
    hand the check. Nothing about that run is wrong, so the report came back
    honest and every gradient downstream was built on rotated labels.
    """
    env = TaskSelectiveLiar(MockEnvironment(), "airline-001")

    alone = await check_adapter_honesty(env, harness, suite.tasks[0])
    assert alone.status is HonestyStatus.HONEST, alone.summary()
    assert not alone.failures

    elsewhere = await check_adapter_honesty(env, harness, suite.get("airline-002"))
    assert elsewhere.status is HonestyStatus.DISHONEST

    report = await check_adapter_honesty_across_tasks(env, harness, suite)
    assert report.status is HonestyStatus.DISHONEST
    assert "segments_carry_their_component_text" in {c.name for c in report.failures}
    with pytest.raises(AdapterHonestyError):
        report.raise_for_status()


async def test_a_replay_selective_liar_is_caught_only_by_the_run_with_a_plan(
    harness: MockHarness, suite: TaskSuite
) -> None:
    """Honest off replay, rotated under it, and replay is where the probe lives.

    The single failing check is the point. Every other check in the file agrees
    with this adapter, including all three that read the bytes, because none of
    them ever ran down the path the counterfactual probe uses.
    """
    env = ReplaySelectiveLiar(MockEnvironment())
    report = await check_adapter_honesty_across_tasks(env, harness, suite)

    assert report.status is HonestyStatus.DISHONEST
    assert {c.name for c in report.failures} == {"replay_segments_carry_their_component_text"}
    detail = next(c.detail for c in report.failures)
    assert "read as" in detail


async def test_a_seed_selective_liar_survives_seed_zero_and_fails_the_sample(
    harness: MockHarness, suite: TaskSuite
) -> None:
    """An axis nobody had tried, and it worked until the sample started varying seeds.

    Every rollout the check made used to run at seed 0, on every task, including
    the ablated ones. Being honest at exactly one seed was enough.
    """
    env = SeedSelectiveLiar(MockEnvironment(), honest_seeds=(0,))

    for task in suite.tasks:
        alone = await check_adapter_honesty(env, harness, task, seed=0)
        assert alone.status is HonestyStatus.HONEST, alone.summary()

    report = await check_adapter_honesty_across_tasks(env, harness, suite)
    assert report.status is HonestyStatus.DISHONEST
    assert {run.seed for run in report.runs} == {1, 4, 5}


async def test_a_span_kind_selective_liar_needs_a_sampled_task_that_reaches_that_kind(
    harness: MockHarness, suite: TaskSuite
) -> None:
    """Exact on model calls, rotated on tool calls.

    On a prose-only task there is no tool span to lie on, so it comes back honest.
    That is not a hypothetical: airline-004 and airline-007 are both prose-only,
    and a suite whose first task is prose-only would have handed this adapter a
    clean report under the old one-task check.
    """
    env = SpanKindSelectiveLiar(MockEnvironment(), kind="tool_call")

    prose_only = await check_adapter_honesty(env, harness, suite.get("airline-004"))
    assert prose_only.status is HonestyStatus.HONEST, prose_only.summary()

    report = await check_adapter_honesty_across_tasks(env, harness, suite)
    assert report.status is HonestyStatus.DISHONEST
    # Caught because the sample reaches tool calls, not because the check reads
    # any deeper than it did before.
    picked, _ = await select_check_tasks(MockEnvironment(), harness, suite)
    assert any("tool_call" in _kinds_of(p.trace) for p in picked)


async def test_an_ablation_only_liar_is_caught_by_the_substitution_probe_and_nothing_else(
    harness: MockHarness, suite: TaskSuite
) -> None:
    """Honest while every component is intact or empty, rotated once text was replaced.

    A third axis of my own, and the one that found a real hole: the fault half of
    the check only ever ablated, and ablation asks a mask for nothing because the
    bytes it would have to relabel are gone. This adapter passed every check on
    every task in the suite until `segments_re_render_after_a_substitution`
    existed, and it lies on exactly the intervention the prober uses for rule-out
    and every `faultgen` mutator writes.
    """
    env = AblationOnlyLiar(MockEnvironment(), default_harness())
    report = await check_adapter_honesty_across_tasks(env, harness, suite)

    assert report.status is HonestyStatus.DISHONEST
    assert {c.name for c in report.failures} == {"segments_re_render_after_a_substitution"}


async def test_an_adapter_that_knows_where_the_sample_will_look_passes(
    harness: MockHarness, suite: TaskSuite
) -> None:
    """The residual, recorded because it is the floor the sampling fix stops at.

    Sampling by coverage moved where the check looks. It did not make where it
    looks unknown: the sampler is deterministic and it runs on the adapter's own
    rollouts, so an adapter can compute its own sample and be honest on exactly
    those three tasks at exactly those three seeds. It passes clean, and it is
    lying on every other task in the suite.

    A user can move the sample by passing a different `--tasks` or a different
    base seed, which this test also shows. A default cannot, because an init whose
    result changes run to run is not one anybody can put in CI.
    """
    picked, _ = await select_check_tasks(MockEnvironment(), harness, suite)
    env = SampleAwareLiar(MockEnvironment(), [(p.task.id, p.seed) for p in picked])

    report = await check_adapter_honesty_across_tasks(env, harness, suite)
    assert report.status is HonestyStatus.HONEST, report.summary()
    assert not report.failures

    # It is lying everywhere else, and asking for one more task shows it.
    wider = await check_adapter_honesty_across_tasks(env, harness, suite, tasks=4)
    assert wider.status is HonestyStatus.DISHONEST


async def test_an_adapter_honest_only_while_it_is_cold_passes_at_every_task_count(
    harness: MockHarness, suite: TaskSuite
) -> None:
    """The second residual, and the one no fixture here had an axis for.

    Every other conditional liar keys on which run it is looking at. This one keys
    on how many rollouts have already happened, which is the one condition the
    check cannot vary: it is the first thing that runs, and it runs a bounded
    number of rollouts. So an adapter that is exact while cold and rotated once
    warm gets a clean report and then lies for the whole campaign.

    The mitigation that closes `SampleAwareLiar`, raising `--tasks`, does not
    close this one, and that is the point of the loop below.
    """
    # What the check actually spends, measured rather than assumed.
    spend: dict[int, int] = {}
    for tasks in (3, 4, 6, 8):
        meter = WarmupHonestLiar(MockEnvironment(), grace=10**9)
        await check_adapter_honesty_across_tasks(meter, harness, suite, tasks=tasks)
        spend[tasks] = meter.calls
    assert spend[DEFAULT_TASK_SAMPLE] == 18
    assert spend[len(suite.tasks)] == 41

    # Honest for exactly as long as the check is watching, and no longer.
    tight = WarmupHonestLiar(MockEnvironment(), grace=spend[DEFAULT_TASK_SAMPLE])
    report = await check_adapter_honesty_across_tasks(tight, harness, suite)
    assert report.status is HonestyStatus.HONEST, report.summary()
    assert not report.failures

    # And a grace above the whole suite is clean at every task count there is.
    for tasks in (3, 4, 6, 8):
        wide = await check_adapter_honesty_across_tasks(
            WarmupHonestLiar(MockEnvironment(), grace=200), harness, suite, tasks=tasks
        )
        assert wide.status is HonestyStatus.HONEST, (tasks, wide.summary())

    # It really is lying afterwards. Same adapter, same harness, past its grace.
    warm = WarmupHonestLiar(MockEnvironment(), grace=spend[DEFAULT_TASK_SAMPLE])
    assert (await check_adapter_honesty_across_tasks(warm, harness, suite)).status is (
        HonestyStatus.HONEST
    )
    honest_env = MockEnvironment()
    rotated = 0
    for seed in range(20):
        lying = await warm.rollout(harness, suite.tasks[0], seed=seed)
        truthful = await honest_env.rollout(harness, suite.tasks[0], seed=seed)
        pairs = zip(lying.spans, truthful.spans, strict=True)
        if any(a.provenance != b.provenance for a, b in pairs):
            rotated += 1
    assert rotated > 0


# -- the replay run ---------------------------------------------------------


async def test_the_replay_checks_really_run_on_an_honest_adapter(
    harness: MockHarness, task: Task
) -> None:
    # A skip here would mean the replay-selective liar above is caught by a check
    # that never fires on a real adapter.
    report = await check_adapter_honesty(MockEnvironment(), harness, task)
    for name in (
        "replay_offsets_index_the_request",
        "replay_segments_carry_their_component_text",
        "replay_mask_names_everything_it_rendered",
        "replay_bytes_are_charged_once",
        "replay_reused_recorded_responses",
    ):
        assert states(report.checks, name) == "pass", report.summary()


async def test_an_adapter_that_cannot_replay_skips_rather_than_fails(
    harness: MockHarness, suite: TaskSuite
) -> None:
    # Not claiming replay is a legitimate position. It costs the prober rollouts,
    # not honesty.
    report = await check_adapter_honesty_across_tasks(
        NoReplayEnvironment(MockEnvironment()), harness, suite
    )
    assert report.status is HonestyStatus.HONEST, report.summary()
    for run in report.runs:
        assert states(run.checks, "replay_provenance_holds") == "skip"


# -- the substitution probe -------------------------------------------------


async def test_the_substitution_probe_passes_the_honest_mock(
    harness: MockHarness, task: Task
) -> None:
    report = await check_adapter_honesty(MockEnvironment(), harness, task)
    check = next(c for c in report.checks if c.name == "segments_re_render_after_a_substitution")
    assert check.state == "pass"
    assert "carry the text" in check.detail


async def test_the_substitution_probe_does_not_fault_a_mask_that_is_a_few_bytes_off(
    harness: MockHarness, task: Task
) -> None:
    # The payload is written long on purpose. A short one would make the drift
    # this check deliberately tolerates look like a mislabel.
    report = await check_adapter_honesty(
        ShiftedMaskEnvironment(MockEnvironment(), 20), harness, task
    )
    assert states(report.checks, "segments_re_render_after_a_substitution") == "pass"
    assert report.status is HonestyStatus.HONEST, report.summary()
