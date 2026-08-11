"""Typed deltas, applied by plain Python, and the contract checks that gate them.

Two ops for M1. `set_text` is what a mutator produces, `replace` is what an edit
to a live component should look like. The enum leaves room for insert and
reorder ops later; what it deliberately does not leave room for is an op that
means "here is the whole file, rewritten by a model", which is the shape that
causes context collapse. `set_text` is safe here only because M1's producers are
deterministic Python.
"""

from __future__ import annotations

import json
import math
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from harnessgrad.harness.errors import ContractError, PatchError
from harnessgrad.harness.layout import matches
from harnessgrad.types import ComponentRef


class DeltaOpKind(StrEnum):
    SET_TEXT = "set_text"
    REPLACE = "replace"


class ContractGate(StrEnum):
    """How much of the contract a write has to satisfy.

    FULL is the editor path: token budget, invariants, schema, permissions.
    PERMISSIONS is the fault injection path, which is allowed to break a
    component on purpose but is still not allowed to touch one marked immutable.
    NONE is measurement, where the harness is a scratch value that will never be
    accepted.
    """

    FULL = "full"
    PERMISSIONS = "permissions"
    NONE = "none"


class DeltaOp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: DeltaOpKind
    text: str | None = None
    find: str | None = None
    replace_with: str | None = None
    count: int = 1

    @model_validator(mode="after")
    def _fields_match_kind(self) -> DeltaOp:
        if self.kind is DeltaOpKind.SET_TEXT and self.text is None:
            raise ValueError("set_text needs text")
        if self.kind is DeltaOpKind.REPLACE:
            if self.find is None or self.replace_with is None:
                raise ValueError("replace needs find and replace_with")
            if self.count < 1:
                raise ValueError("replace count must be at least 1")
        return self

    def apply_to(self, text: str) -> str:
        if self.kind is DeltaOpKind.SET_TEXT:
            return self.text or ""
        assert self.find is not None and self.replace_with is not None
        seen = text.count(self.find)
        if seen != self.count:
            raise PatchError(f"expected {self.count} occurrence(s) of {self.find!r}, found {seen}")
        return text.replace(self.find, self.replace_with)


class ComponentPatch(BaseModel):
    """One component, one or more ops. The trust region is a schema constraint."""

    model_config = ConfigDict(extra="forbid")

    component_id: str
    ops: list[DeltaOp] = Field(min_length=1)
    reason: str = ""

    @staticmethod
    def set_text(component_id: str, text: str, reason: str = "") -> ComponentPatch:
        return ComponentPatch(
            component_id=component_id,
            ops=[DeltaOp(kind=DeltaOpKind.SET_TEXT, text=text)],
            reason=reason,
        )

    @staticmethod
    def replace(
        component_id: str,
        find: str,
        replace_with: str,
        *,
        count: int = 1,
        reason: str = "",
    ) -> ComponentPatch:
        return ComponentPatch(
            component_id=component_id,
            ops=[
                DeltaOp(
                    kind=DeltaOpKind.REPLACE,
                    find=find,
                    replace_with=replace_with,
                    count=count,
                )
            ],
            reason=reason,
        )

    def apply_to(self, text: str) -> str:
        for op in self.ops:
            text = op.apply_to(text)
        return text


def estimate_tokens(text: str) -> int:
    """Bytes over four. Crude on purpose, and the only place that assumption lives."""
    return math.ceil(len(text.encode()) / 4)


def check_permissions(ref: ComponentRef) -> None:
    contract = ref.contract
    if not contract.mutable:
        raise ContractError(f"{ref.id} is immutable")
    rel = PurePosixPath(ref.path).as_posix()
    if not any(matches(pattern, rel) for pattern in contract.writable_paths):
        raise ContractError(
            f"{ref.id} lives at {rel}, which is outside its writable paths "
            f"({', '.join(contract.writable_paths) or 'none'})"
        )


def check_contract(ref: ComponentRef, text: str) -> None:
    contract = ref.contract
    check_permissions(ref)
    tokens = estimate_tokens(text)
    if tokens > contract.max_tokens:
        raise ContractError(f"{ref.id} would be ~{tokens} tokens, over {contract.max_tokens}")
    for invariant in contract.invariants:
        if invariant not in text:
            raise ContractError(f"{ref.id} must still contain {invariant!r}")
    if contract.json_schema is not None:
        _check_schema(ref.id, text, contract.json_schema)


def enforce(ref: ComponentRef, text: str, gate: ContractGate) -> None:
    match gate:
        case ContractGate.FULL:
            check_contract(ref, text)
        case ContractGate.PERMISSIONS:
            check_permissions(ref)
        case ContractGate.NONE:
            return


def _check_schema(cid: str, text: str, schema: dict[str, Any]) -> None:
    """Shallow structural check: parseable, right top-level type, required keys present.

    Not JSON Schema validation. `jsonschema` is not a dependency and M1 does not
    need it; the point here is to catch a component that stopped being JSON.
    """
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{cid} carries a json_schema but is not JSON: {exc}") from exc
    expected = schema.get("type")
    if expected is not None and not _type_ok(value, str(expected)):
        raise ContractError(f"{cid} should be a JSON {expected}")
    required = schema.get("required")
    if isinstance(required, list) and isinstance(value, dict):
        missing = [k for k in required if k not in value]
        if missing:
            raise ContractError(f"{cid} is missing required key(s): {', '.join(missing)}")


def _type_ok(value: Any, expected: str) -> bool:
    table: dict[str, type | tuple[type, ...]] = {
        "object": dict,
        "array": list,
        "string": str,
        "number": (int, float),
        "integer": int,
        "boolean": bool,
    }
    if expected == "null":
        return value is None
    wanted = table.get(expected)
    return wanted is None or isinstance(value, wanted)


def summarize(patch: ComponentPatch) -> str:
    """One line for a commit message, so candidate history reads in `git log`."""
    kinds = ",".join(sorted({op.kind.value for op in patch.ops}))
    tail = f" ({patch.reason})" if patch.reason else ""
    return f"{patch.component_id}: {kinds}{tail}"
