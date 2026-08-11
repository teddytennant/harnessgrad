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
from harnessgrad.trace.render import render_components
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
            present = sorted({seg.component_id for seg in span.provenance})
            if len(present) < 2:
                continue
            shifted = {cid: present[(i + 1) % len(present)] for i, cid in enumerate(present)}
            span.provenance = [
                ContextSegment(seg.start, seg.end, shifted[seg.component_id])
                for seg in span.provenance
            ]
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
    assert others == {"mask_names_everything_it_rendered"}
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
