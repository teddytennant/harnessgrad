"""The diagnoser layer: one call, a parsed contract, and no authority."""

from __future__ import annotations

import pytest

from harnessgrad.attribute.reflective import (
    HypothesisParseError,
    ReflectiveRanker,
    parse_hypotheses,
)
from harnessgrad.attribute.structural import StructuralAttributor
from harnessgrad.types import AttributionMethod, TraceSlice
from tests.attribute.conftest import FAULT, FakeLLM, Scenario, hypotheses_json

CANDIDATES = ["system_rules:core", "skill:refund_policy", FAULT]


def _slices(scenario: Scenario) -> list[TraceSlice]:
    attributor = StructuralAttributor()
    return [attributor.slice_trace(t, terminal_kind="model_call") for t in scenario.traces]


def test_parse_keeps_order_by_confidence() -> None:
    raw = hypotheses_json((FAULT, 0.3), ("system_rules:core", 0.9))
    out = parse_hypotheses(raw, CANDIDATES)
    assert [h.component_id for h in out.hypotheses] == ["system_rules:core", FAULT]
    assert out.dropped == []


def test_parse_drops_components_that_were_not_offered() -> None:
    raw = hypotheses_json(("tool_impl:invented", 0.9), (FAULT, 0.4))
    out = parse_hypotheses(raw, CANDIDATES)
    assert [h.component_id for h in out.hypotheses] == [FAULT]
    assert out.dropped == ["tool_impl:invented"]


def test_parse_drops_a_repeated_component() -> None:
    raw = hypotheses_json((FAULT, 0.9), (FAULT, 0.1))
    out = parse_hypotheses(raw, CANDIDATES)
    assert len(out.hypotheses) == 1
    assert out.dropped == [FAULT]


def test_parse_survives_a_code_fence() -> None:
    raw = "```json\n" + hypotheses_json((FAULT, 0.5)) + "\n```"
    assert parse_hypotheses(raw, CANDIDATES).hypotheses[0].component_id == FAULT


def test_parse_rejects_prose() -> None:
    with pytest.raises(HypothesisParseError):
        parse_hypotheses("I think it is the system prompt.", CANDIDATES)


def test_parse_rejects_a_confidence_outside_zero_to_one() -> None:
    with pytest.raises(HypothesisParseError):
        parse_hypotheses(hypotheses_json((FAULT, 1.7)), CANDIDATES)


def test_parse_rejects_extra_keys() -> None:
    with pytest.raises(HypothesisParseError):
        parse_hypotheses('{"hypotheses": [], "verdict": "system_rules:core"}', CANDIDATES)


async def test_one_call_per_cluster_not_one_per_task(scenario: Scenario) -> None:
    client = FakeLLM([hypotheses_json(("system_rules:core", 0.9), (FAULT, 0.3))])
    ranker = ReflectiveRanker(client=client)

    ranked = await ranker.rank(scenario.cluster, _slices(scenario), CANDIDATES)

    assert len(client.calls) == 1
    assert len(scenario.cluster.task_ids) == 4
    assert [a.component_id for a in ranked] == ["system_rules:core", FAULT]
    assert [a.rank for a in ranked] == [1, 2]
    assert all(a.evidence.method is AttributionMethod.REFLECTIVE for a in ranked)
    assert ranked[0].evidence.confidence == 0.9


async def test_no_candidates_means_no_call(scenario: Scenario) -> None:
    client = FakeLLM([hypotheses_json((FAULT, 0.5))])
    assert await ReflectiveRanker(client=client).rank(scenario.cluster, [], []) == []
    assert client.calls == []


async def test_the_prompt_marks_absent_candidates_and_pins_the_siblings(
    scenario: Scenario,
) -> None:
    slices = _slices(scenario)
    client = FakeLLM([hypotheses_json((FAULT, 0.5))])
    ranker = ReflectiveRanker(client=client)

    await ranker.rank(
        scenario.cluster,
        slices,
        CANDIDATES,
        absent=[FAULT],
        sibling_components=["middleware:redact_pii"],
    )
    _, user = client.calls[0]

    assert f"{FAULT}: 0 [absent]" in user
    assert "co-producers pinned at their current values" in user
    assert "middleware:redact_pii" in user
    assert scenario.cluster.signature.failing_check in user
    assert "support: 4 distinct tasks" in user


async def test_the_prompt_is_capped_at_a_few_slices(scenario: Scenario) -> None:
    client = FakeLLM([hypotheses_json((FAULT, 0.5))])
    ranker = ReflectiveRanker(client=client, max_slices=2)
    await ranker.rank(scenario.cluster, _slices(scenario), CANDIDATES)
    _, user = client.calls[0]

    assert user.count("failing span") == 2
