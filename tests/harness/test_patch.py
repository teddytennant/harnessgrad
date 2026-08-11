from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from harnessgrad.harness import (
    ComponentPatch,
    ContractError,
    ContractGate,
    DeltaOp,
    DeltaOpKind,
    PatchError,
    check_contract,
    check_permissions,
    estimate_tokens,
)
from harnessgrad.harness.patch import enforce
from harnessgrad.types import ComponentKind, ComponentRef, Contract


def ref(**kw: Any) -> ComponentRef:
    fields: dict[str, Any] = {
        "signature": None,
        "json_schema": None,
        "invariants": [],
        "max_tokens": 64,
        "writable_paths": ["components/skill/refunds.md"],
    }
    fields.update(kw)
    contract = Contract(**fields)
    return ComponentRef(
        id="skill:refunds",
        kind=ComponentKind.SKILL,
        path=Path("components/skill/refunds.md"),
        contract=contract,
    )


def test_set_text_replaces_everything() -> None:
    patch = ComponentPatch.set_text("skill:refunds", "new body")
    assert patch.apply_to("old body") == "new body"


def test_replace_is_exact_and_counted() -> None:
    patch = ComponentPatch.replace("skill:refunds", "24 hour", "48 hour")
    assert patch.apply_to("within the 24 hour window") == "within the 48 hour window"


def test_replace_refuses_when_the_count_is_wrong() -> None:
    patch = ComponentPatch.replace("skill:refunds", "fare", "price")
    with pytest.raises(PatchError, match="expected 1 occurrence"):
        patch.apply_to("fare rules and fare families")
    with pytest.raises(PatchError, match="found 0"):
        patch.apply_to("nothing here")


def test_replace_can_ask_for_several() -> None:
    patch = ComponentPatch.replace("skill:refunds", "fare", "price", count=2)
    assert patch.apply_to("fare and fare") == "price and price"


def test_ops_compose_in_order() -> None:
    patch = ComponentPatch(
        component_id="skill:refunds",
        ops=[
            DeltaOp(kind=DeltaOpKind.SET_TEXT, text="a b c"),
            DeltaOp(kind=DeltaOpKind.REPLACE, find="b", replace_with="B"),
        ],
    )
    assert patch.apply_to("ignored") == "a B c"


def test_a_patch_needs_at_least_one_op() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        ComponentPatch(component_id="skill:refunds", ops=[])


def test_ops_validate_their_own_fields() -> None:
    with pytest.raises(ValueError, match="set_text needs text"):
        DeltaOp(kind=DeltaOpKind.SET_TEXT)
    with pytest.raises(ValueError, match="replace needs find"):
        DeltaOp(kind=DeltaOpKind.REPLACE, find="a")
    with pytest.raises(ValueError, match="count must be at least 1"):
        DeltaOp(kind=DeltaOpKind.REPLACE, find="a", replace_with="b", count=0)


def test_token_budget_is_bytes_over_four() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_over_budget_text_is_refused() -> None:
    with pytest.raises(ContractError, match="over 64"):
        check_contract(ref(), "x" * 300)


def test_an_immutable_component_refuses_every_write() -> None:
    with pytest.raises(ContractError, match="is immutable"):
        check_permissions(ref(mutable=False))


def test_writable_paths_scope_the_write() -> None:
    with pytest.raises(ContractError, match="outside its writable paths"):
        check_permissions(ref(writable_paths=["components/skill/other.md"]))
    check_permissions(ref(writable_paths=["components/skill/*.md"]))


def test_invariants_are_literal_substrings() -> None:
    r = ref(invariants=["provides:"])
    check_contract(r, "body\nprovides: a\n")
    with pytest.raises(ContractError, match="must still contain"):
        check_contract(r, "body only")


def test_json_schema_check_is_shallow_but_real() -> None:
    r = ref(json_schema={"type": "object", "required": ["name"]}, max_tokens=999)
    check_contract(r, json.dumps({"name": "lookup", "extra": 1}))
    with pytest.raises(ContractError, match="not JSON"):
        check_contract(r, "not json at all")
    with pytest.raises(ContractError, match="missing required"):
        check_contract(r, json.dumps({"other": 1}))
    with pytest.raises(ContractError, match="should be a JSON object"):
        check_contract(r, json.dumps([1, 2]))


def test_the_permissions_gate_allows_damage_but_not_immutability() -> None:
    # This is the fault injection path: breaking an invariant on purpose is the
    # whole point, writing a component nobody may edit is still refused.
    r = ref(invariants=["provides:"])
    enforce(r, "damaged", ContractGate.PERMISSIONS)
    with pytest.raises(ContractError):
        enforce(r, "damaged", ContractGate.FULL)
    with pytest.raises(ContractError, match="is immutable"):
        enforce(ref(mutable=False), "damaged", ContractGate.PERMISSIONS)


def test_the_none_gate_checks_nothing() -> None:
    enforce(ref(mutable=False, invariants=["provides:"]), "x" * 500, ContractGate.NONE)
