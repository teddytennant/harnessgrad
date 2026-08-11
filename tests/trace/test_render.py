from __future__ import annotations

import pytest

from harnessgrad.env.mock import default_harness
from harnessgrad.trace.render import (
    UNATTRIBUTED_ID,
    PromptBuilder,
    ProvenanceError,
    RenderedPrompt,
    render_components,
    span_from_prompt,
)
from harnessgrad.types import ContextSegment, Intervention


def _seg_map(prompt: RenderedPrompt) -> dict[str, list[tuple[int, int]]]:
    out: dict[str, list[tuple[int, int]]] = {}
    for seg in prompt.segments:
        out.setdefault(seg.component_id, []).append((seg.start, seg.end))
    return out


def test_every_byte_is_owned_and_the_text_round_trips() -> None:
    prompt = (
        PromptBuilder()
        .add("system_rules:core", "always verify identity\n")
        .add("skill:refund_policy", "basic economy is not refundable\n")
        .build()
    )
    assert prompt.nbytes == len(prompt.text.encode())
    prompt.verify()
    covered = sorted((s.start, s.end) for s in prompt.segments)
    assert covered[0][0] == 0
    assert covered[-1][1] == prompt.nbytes
    assert prompt.text_of(prompt.segments[0]) == "always verify identity\n"
    assert prompt.text_of(prompt.segments[1]) == "basic economy is not refundable\n"


def test_offsets_are_bytes_not_characters() -> None:
    # Two characters, five bytes. A character-indexed renderer reports 2 here and
    # then every downstream mass number is quietly wrong on any non-ASCII prompt.
    prompt = PromptBuilder().add("skill:baggage_policy", "é漢").build()
    seg = prompt.segments[0]
    assert (seg.start, seg.end) == (0, 5)
    assert prompt.text_of(seg) == "é漢"
    assert prompt.mass() == {"skill:baggage_policy": 5}


def test_unicode_segment_boundaries_do_not_split_characters() -> None:
    prompt = (
        PromptBuilder().add("system_rules:core", "naïve").add("skill:refund_policy", "café").build()
    )
    assert [prompt.text_of(s) for s in prompt.segments] == ["naïve", "café"]
    assert prompt.mass() == {"system_rules:core": 6, "skill:refund_policy": 5}


def test_adjacent_writes_by_one_component_coalesce() -> None:
    builder = PromptBuilder()
    for line in ("one\n", "two\n", "three\n"):
        builder.add("system_rules:core", line)
    prompt = builder.build()
    assert len(prompt.segments) == 1
    assert prompt.segments[0] == ContextSegment(0, prompt.nbytes, "system_rules:core")


def test_a_component_interrupted_by_another_gets_two_segments() -> None:
    prompt = (
        PromptBuilder()
        .add("system_rules:core", "a")
        .add("router:intent", "b")
        .add("system_rules:core", "c")
        .build()
    )
    assert _seg_map(prompt)["system_rules:core"] == [(0, 1), (2, 3)]
    # Interrupted, so two segments, but the mass is still the union of both.
    assert prompt.mass()["system_rules:core"] == 2


def test_nested_components_are_both_charged_for_the_same_bytes() -> None:
    builder = PromptBuilder()
    with builder.component("system_rules:core"):
        builder.literal("rules preamble\n")
        builder.add("skill:refund_policy", "refund text\n")
        builder.literal("rules postamble\n")
    prompt = builder.build()

    mass = prompt.mass()
    assert mass["system_rules:core"] == prompt.nbytes
    assert mass["skill:refund_policy"] == len("refund text\n")
    # The inner component's bytes sit inside the outer component's single run.
    outer = _seg_map(prompt)["system_rules:core"]
    inner = _seg_map(prompt)["skill:refund_policy"][0]
    assert outer == [(0, prompt.nbytes)]
    assert outer[0][0] <= inner[0] < inner[1] <= outer[0][1]
    assert UNATTRIBUTED_ID not in mass


def test_nesting_three_deep_charges_all_three() -> None:
    builder = PromptBuilder()
    with builder.component("meta:diagnoser"), builder.component("subagent:refunds"):
        builder.add("skill:refund_policy", "leaf\n")
    prompt = builder.build()
    assert prompt.mass() == {
        "meta:diagnoser": 5,
        "subagent:refunds": 5,
        "skill:refund_policy": 5,
    }
    assert prompt.component_ids() == (
        "meta:diagnoser",
        "skill:refund_policy",
        "subagent:refunds",
    )


def test_open_components_are_popped_even_when_the_body_raises() -> None:
    builder = PromptBuilder()
    with pytest.raises(RuntimeError), builder.component("system_rules:core"):
        raise RuntimeError("boom")
    assert builder.open_components == ()


def test_unattributed_regions_are_labeled_not_dropped() -> None:
    prompt = (
        PromptBuilder()
        .literal("<|im_start|>system\n")
        .add("system_rules:core", "rules\n")
        .literal("<|im_end|>\n")
        .build()
    )
    gaps = prompt.unattributed()
    assert [prompt.text_of(g) for g in gaps] == ["<|im_start|>system\n", "<|im_end|>\n"]
    assert prompt.mass() == {"system_rules:core": 6}
    assert prompt.mass(include_unattributed=True)[UNATTRIBUTED_ID] == len(
        "<|im_start|>system\n<|im_end|>\n"
    )
    # The whole prompt is still accounted for, which is the point of labeling.
    assert sum(prompt.mass(include_unattributed=True).values()) == prompt.nbytes
    assert prompt.component_ids() == ("system_rules:core",)


def test_consecutive_literals_form_one_unattributed_run() -> None:
    prompt = PromptBuilder().literal("a").literal("b").literal("c").build()
    assert prompt.segments == (ContextSegment(0, 3, UNATTRIBUTED_ID),)


def test_literals_inside_a_component_block_belong_to_that_component() -> None:
    builder = PromptBuilder()
    with builder.component("middleware:redact_pii"):
        builder.literal("framing")
    prompt = builder.build()
    assert prompt.unattributed() == ()
    assert prompt.mass() == {"middleware:redact_pii": 7}


def test_empty_writes_produce_no_segment() -> None:
    prompt = PromptBuilder().add("system_rules:core", "").add("router:intent", "x").build()
    assert prompt.component_ids() == ("router:intent",)
    assert "system_rules:core" not in prompt.mass()


def test_empty_prompt_verifies() -> None:
    prompt = PromptBuilder().build()
    assert prompt.nbytes == 0
    assert prompt.segments == ()
    prompt.verify()


def test_verify_rejects_a_gap() -> None:
    broken = RenderedPrompt(
        text="abcdef",
        nbytes=6,
        segments=(ContextSegment(0, 2, "system_rules:core"), ContextSegment(4, 6, "router:intent")),
    )
    with pytest.raises(ProvenanceError, match=r"\[2, 4\)"):
        broken.verify()


def test_verify_rejects_short_coverage() -> None:
    broken = RenderedPrompt(
        text="abcdef", nbytes=6, segments=(ContextSegment(0, 4, "system_rules:core"),)
    )
    with pytest.raises(ProvenanceError, match="4 bytes"):
        broken.verify()


def test_render_components_charges_the_header_to_its_component() -> None:
    harness = default_harness()
    cids = ["system_rules:core", "tool_schema:lookup_reservation"]
    prompt = render_components(harness, cids)

    assert prompt.unattributed() == ()
    assert prompt.component_ids() == tuple(sorted(cids))
    for cid in cids:
        block = prompt.text_of(next(s for s in prompt.segments if s.component_id == cid))
        assert block.startswith(f"### {cid}\n")
        assert harness.read(cid) in block
    assert sum(prompt.mass().values()) == prompt.nbytes


def test_render_components_accepts_a_plain_mapping() -> None:
    prompt = render_components({"router:intent": "route it\n"}, ["router:intent"], header=None)
    assert prompt.text == "route it\n"


def test_render_components_skips_an_ablated_component_entirely() -> None:
    harness = default_harness()
    ablated = harness.with_intervention(Intervention("system_rules:core", "ablate"))
    cids = ["system_rules:core", "router:intent"]
    prompt = render_components(ablated, cids)

    # Not "a component with a header and no body". No bytes at all, so the
    # structural prior can say it provably was not in the room.
    assert "system_rules:core" not in prompt.mass()
    assert prompt.component_ids() == ("router:intent",)


def test_render_components_separator_shows_up_as_unattributed() -> None:
    prompt = render_components(
        {"router:intent": "a\n", "skill:refund_policy": "b\n"},
        ["router:intent", "skill:refund_policy"],
        header=None,
        separator="\n---\n",
        prologue="BEGIN\n",
        epilogue="END\n",
    )
    assert [prompt.text_of(g) for g in prompt.unattributed()] == ["BEGIN\n", "\n---\n", "END\n"]
    assert prompt.mass() == {"router:intent": 2, "skill:refund_policy": 2}
    assert sum(prompt.mass(include_unattributed=True).values()) == prompt.nbytes


def test_span_from_prompt_carries_provenance_and_the_exact_bytes() -> None:
    prompt = render_components(default_harness(), ["system_rules:core", "router:intent"])
    span = span_from_prompt(
        prompt,
        span_id="airline-001:s0:model",
        t=1,
        kind="model_call",
        parent_id="airline-001:root",
        prefix_hash="deadbeef",
        response={"satisfied": True},
    )
    assert span.request is not None
    assert span.request["prompt"] == prompt.text
    assert span.mass() == prompt.mass(include_unattributed=True)
    assert span.metrics["bytes"] == float(prompt.nbytes)
    assert span.components() == set(prompt.component_ids())


def test_span_from_prompt_can_drop_the_unattributed_runs() -> None:
    builder = PromptBuilder()
    builder.literal("framing").add("router:intent", "x")
    prompt = builder.build()
    span = span_from_prompt(prompt, span_id="s", t=1, kind="model_call", include_unattributed=False)
    assert span.components() == {"router:intent"}
    assert span.metrics["bytes"] == float(prompt.nbytes)
