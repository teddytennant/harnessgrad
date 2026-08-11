"""The free prior: what it gets right, and the two things it cannot see."""

from __future__ import annotations

from harnessgrad.attribute.structural import StructuralAttributor, focus_span_id
from harnessgrad.types import AttributionMethod
from tests.attribute.conftest import FAULT, FAULT_TASKS, Scenario


def test_focus_lands_on_the_first_unsatisfied_span(scenario: Scenario) -> None:
    trace = scenario.traces[0]
    assert focus_span_id(trace, "model_call") == f"{FAULT_TASKS[0]}:s1:model"


def test_focus_falls_back_to_the_last_span_of_the_kind(scenario: Scenario) -> None:
    # airline-003 has three model calls, so the fallback and the failure differ.
    trace = scenario.traces[2]
    assert focus_span_id(trace, "model_call") == "airline-003:s1:model"
    healthy = trace.model_copy(
        update={"spans": [s.model_copy(update={"metrics": {}}) for s in trace.spans]}
    )
    assert focus_span_id(healthy, "model_call") == "airline-003:s2:model"


def test_the_path_carries_mass_and_the_siblings_do_not(scenario: Scenario) -> None:
    attributor = StructuralAttributor()
    sl = attributor.slice_trace(scenario.traces[0], terminal_kind="model_call")

    assert sl.focus_span_id == f"{FAULT_TASKS[0]}:s1:model"
    # Spans come back in time order, root first, and stop at the focus. The step 0
    # call is an earlier sibling so it is carried; the middleware span runs after
    # the failing call, so it is not a co-producer of it and is left out.
    assert [s.span_id for s in sl.spans] == [
        f"{FAULT_TASKS[0]}:root",
        f"{FAULT_TASKS[0]}:s0:model",
        sl.focus_span_id,
    ]
    assert "middleware:redact_pii" not in sl.components
    assert "middleware:redact_pii" not in sl.mass
    # Everything left in scope is on the path, so nothing is sibling-only here.
    assert attributor.sibling_components([sl]) == []
    assert set(sl.components) == set(sl.mass)


def test_mass_matches_the_bytes_the_span_actually_recorded(scenario: Scenario) -> None:
    trace = scenario.traces[0]
    sl = StructuralAttributor().slice_trace(trace, terminal_kind="model_call")
    assert sl.mass == trace.span(sl.focus_span_id).mass()


def test_mass_adds_up_across_the_cluster(scenario: Scenario) -> None:
    attributor = StructuralAttributor()
    slices = [attributor.slice_trace(t, terminal_kind="model_call") for t in scenario.traces]
    total = attributor.mass(slices)
    single = slices[0].mass["system_rules:core"]
    assert total["system_rules:core"] == single * len(slices)


def test_ranking_is_ordered_by_mass_and_normalised_to_the_heaviest(scenario: Scenario) -> None:
    attributor = StructuralAttributor()
    slices = [attributor.slice_trace(t, terminal_kind="model_call") for t in scenario.traces]
    ranked = attributor.rank(scenario.cluster.id, slices)

    assert ranked[0].score == 1.0
    assert ranked[0].rank == 1
    assert [a.score for a in ranked] == sorted((a.score for a in ranked), reverse=True)
    assert all(a.evidence.method is AttributionMethod.STRUCTURAL for a in ranked)
    assert ranked[0].evidence.provenance_bytes == attributor.mass(slices)[ranked[0].component_id]


def test_zero_bytes_rules_a_component_out_of_this_span(scenario: Scenario) -> None:
    attributor = StructuralAttributor()
    slices = [attributor.slice_trace(t, terminal_kind="model_call") for t in scenario.traces]
    ruled_out = attributor.ruled_out(slices, scenario.universe)

    # Tool implementations are never rendered into a model prompt, so they cannot
    # explain what this model call did.
    assert "tool_impl:lookup_reservation" in ruled_out
    assert "middleware:redact_pii" in ruled_out
    assert "system_rules:core" not in ruled_out


def test_the_deleted_component_is_ruled_out_too_which_is_the_hole(scenario: Scenario) -> None:
    """An ablated component contributes no bytes either, so mass alone would
    exonerate exactly the component that caused the failure."""
    attributor = StructuralAttributor()
    slices = [attributor.slice_trace(t, terminal_kind="model_call") for t in scenario.traces]

    assert FAULT in attributor.ruled_out(slices, scenario.universe)
    assert FAULT not in {a.component_id for a in attributor.rank(scenario.cluster.id, slices)}
    # Which is why the silent-component hint exists, and why it is exact here.
    assert attributor.absent(slices, scenario.universe) == [FAULT]


def test_absent_only_looks_at_kinds_that_were_in_the_room(scenario: Scenario) -> None:
    attributor = StructuralAttributor()
    slices = [attributor.slice_trace(t, terminal_kind="model_call") for t in scenario.traces]
    absent = attributor.absent(slices, scenario.universe)

    assert not any(cid.startswith("tool_impl:") for cid in absent)
    assert not any(cid.startswith("middleware:") for cid in absent)


def test_ranking_an_empty_slice_set_is_empty(scenario: Scenario) -> None:
    assert StructuralAttributor().rank(scenario.cluster.id, []) == []
