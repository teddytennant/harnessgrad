"""Seeded, typed damage to one component at a time.

Every mutator edits prose or structured config. None of them parse code, which
is why the same set works on an airline support agent and on a coding agent. A
mutator that cannot find the structure it needs declines rather than guessing,
and a mutator that would hand back the original text is refused outright: a
silent no-op looks like a labeled fault and quietly poisons the ground truth.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

from harnessgrad.types import ComponentKind, ComponentRef, InjectedFault, MutatorKind

__all__ = [
    "BUILTIN_MUTATORS",
    "DegenerateMutationError",
    "DegradeToolOutputRaise",
    "DegradeToolOutputTruncate",
    "DeleteRule",
    "DropRequiredSchemaField",
    "FaultMutator",
    "InvertConfigBool",
    "LoosenTypeConstraint",
    "MisorderInstructions",
    "Mutation",
    "MutationError",
    "NoOpMutationError",
    "NotApplicableError",
    "RemoveExampleBlock",
    "ShrinkMemoryK",
    "StripErrorMessage",
    "TruncateDescription",
    "fault_id",
    "mutators_for",
]


class MutationError(Exception):
    """Base for every refusal to produce a fault."""


class NotApplicableError(MutationError):
    """Wrong component kind, or the text does not carry the structure needed."""


class NoOpMutationError(MutationError):
    """The mutated text matches the original. Rejected, never recorded."""


class DegenerateMutationError(MutationError):
    """The mutation emptied the component. That is an ablation, not a fault."""


@dataclass(frozen=True)
class Mutation:
    """The damaged text plus the label that says what was done to produce it."""

    text: str
    fault: InjectedFault


def fault_id(name: str, component_id: str, seed: int) -> str:
    """Stable across runs, which is what makes a sweep resumable."""
    return f"{name}@{component_id}#{seed}"


def _derive_seed(name: str, component_id: str, seed: int) -> int:
    """Mix the mutator and the component in, so one seed is not one edit everywhere."""
    digest = hashlib.sha256(f"{name}|{component_id}|{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _pick[T](rng: random.Random, items: Sequence[T]) -> T:
    return items[rng.randrange(len(items))]


# Components whose text is instructions to the model rather than an interface.
_PROSE_KINDS = frozenset(
    {
        ComponentKind.SYSTEM_RULES,
        ComponentKind.SKILL,
        ComponentKind.SUBAGENT,
        ComponentKind.MEMORY_POLICY,
        ComponentKind.ROUTER,
        ComponentKind.META,
    }
)


@runtime_checkable
class FaultMutator(Protocol):
    name: str
    kind: MutatorKind
    applies_to: frozenset[ComponentKind]

    def applies(self, ref: ComponentRef) -> bool: ...

    def mutate(self, ref: ComponentRef, text: str, *, seed: int) -> Mutation: ...


class _Mutator:
    """Shared plumbing: kind check, seeding, and the no-op guard.

    Subclasses only implement `_apply`, which returns the new text and a human
    readable detail string that goes into the fault label.
    """

    name: str
    kind: MutatorKind
    applies_to: frozenset[ComponentKind]

    def applies(self, ref: ComponentRef) -> bool:
        return ref.kind in self.applies_to

    def mutate(self, ref: ComponentRef, text: str, *, seed: int) -> Mutation:
        if not self.applies(ref):
            raise NotApplicableError(f"{self.name} does not apply to {ref.kind.value}")
        rng = random.Random(_derive_seed(self.name, ref.id, seed))
        mutated, detail = self._apply(text, rng)
        if not mutated.strip():
            raise DegenerateMutationError(f"{self.name} emptied {ref.id}")
        if mutated == text or _normalized(mutated) == _normalized(text):
            raise NoOpMutationError(f"{self.name} left {ref.id} unchanged")
        fault = InjectedFault(
            fault_id=fault_id(self.name, ref.id, seed),
            component_id=ref.id,
            mutator=self.kind,
            detail=f"{self.name}: {detail}",
        )
        return Mutation(text=mutated, fault=fault)

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        raise NotImplementedError


# --------------------------------------------------------------------------
# Structured config helpers, shared by the schema mutators
# --------------------------------------------------------------------------


def _load_json_object(text: str) -> dict[str, Any]:
    try:
        doc = json.loads(text)
    except ValueError as exc:
        raise NotApplicableError("component text is not JSON") from exc
    if not isinstance(doc, dict):
        raise NotApplicableError("component text is not a JSON object")
    return doc


def _walk(doc: Any, path: str = "") -> Iterator[tuple[str, dict[str, Any]]]:
    """Every nested object, in a fixed order so a seed picks the same site twice."""
    if isinstance(doc, dict):
        yield path, doc
        for key in sorted(doc):
            yield from _walk(doc[key], f"{path}.{key}" if path else key)
    elif isinstance(doc, list):
        for i, item in enumerate(doc):
            yield from _walk(item, f"{path}[{i}]")


def _dump(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=2) + "\n"


def _at(path: str) -> str:
    return f" at {path}" if path else ""


# --------------------------------------------------------------------------
# Mutators
# --------------------------------------------------------------------------


class TruncateDescription(_Mutator):
    """Cut a description short at a word boundary.

    Models the commonest real damage to a tool description: the half of the text
    that said when *not* to use it is gone, and nothing looks broken.
    """

    name = "truncate_description"
    kind = MutatorKind.TRUNCATE_DESCRIPTION
    applies_to = frozenset(
        {ComponentKind.TOOL_DESCRIPTION, ComponentKind.SKILL, ComponentKind.SUBAGENT}
    )

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        if len(text.strip()) < 8:
            raise NotApplicableError("too short to truncate into anything meaningful")
        cut = max(4, int(len(text) * rng.uniform(0.25, 0.6)))
        boundary = text.rfind(" ", 0, cut)
        if boundary > 4:
            cut = boundary
        out = text[:cut].rstrip()
        return out, f"kept {len(out)} of {len(text)} characters"


class DropRequiredSchemaField(_Mutator):
    """Remove one required field, and the property that documented it."""

    name = "drop_required_schema_field"
    kind = MutatorKind.DROP_REQUIRED_SCHEMA_FIELD
    applies_to = frozenset({ComponentKind.TOOL_SCHEMA})

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        doc = _load_json_object(text)
        sites = [
            (path, node)
            for path, node in _walk(doc)
            if isinstance(node.get("required"), list) and node["required"]
        ]
        if not sites:
            raise NotApplicableError("no non-empty 'required' list in this schema")
        path, node = _pick(rng, sites)
        victim = str(_pick(rng, sorted(str(f) for f in node["required"])))
        node["required"] = [f for f in node["required"] if str(f) != victim]
        props = node.get("properties")
        if isinstance(props, dict):
            props.pop(victim, None)
        return _dump(doc), f"dropped required field {victim!r}{_at(path)}"


class LoosenTypeConstraint(_Mutator):
    """Widen one constraint so wrong arguments start validating.

    Enums, patterns, and bounds are what stop a plausible-looking argument, so
    removing exactly one is the schema fault that produces malformed calls
    rather than an outright error.
    """

    name = "loosen_type_constraint"
    kind = MutatorKind.LOOSEN_TYPE_CONSTRAINT
    applies_to = frozenset({ComponentKind.TOOL_SCHEMA})

    _KEYWORDS = (
        "enum",
        "const",
        "pattern",
        "format",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "multipleOf",
    )

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        doc = _load_json_object(text)
        sites: list[tuple[str, dict[str, Any], str]] = []
        for path, node in _walk(doc):
            sites.extend((path, node, key) for key in self._KEYWORDS if key in node)
            declared = node.get("type")
            if isinstance(declared, str) and declared != "string":
                sites.append((path, node, "type"))
        if not sites:
            raise NotApplicableError("no constraint to loosen in this schema")
        path, node, key = _pick(rng, sites)
        if key == "type":
            was = node["type"]
            node["type"] = "string"
            return _dump(doc), f"widened type {was} to string{_at(path)}"
        node.pop(key)
        return _dump(doc), f"removed {key}{_at(path)}"


class DeleteRule(_Mutator):
    """Delete one instruction line.

    A rule is a line here. That is coarse, and deliberately so: anything smarter
    would need to understand the instruction format, and there isn't one.
    """

    name = "delete_rule"
    kind = MutatorKind.DELETE_RULE
    applies_to = _PROSE_KINDS

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        lines = text.splitlines()
        filled = [i for i, line in enumerate(lines) if line.strip()]
        if len(filled) < 2:
            raise NotApplicableError(
                "needs at least two rules, deleting the only one is an ablation"
            )
        victim = int(_pick(rng, filled))
        dropped = lines[victim].strip()
        del lines[victim]
        out = "\n".join(lines)
        if text.endswith("\n"):
            out += "\n"
        return out, f"deleted rule {victim}: {dropped[:60]!r}"


class InvertConfigBool(_Mutator):
    """Flip one boolean switch, in JSON or in `key: value` config text."""

    name = "invert_config_bool"
    kind = MutatorKind.INVERT_CONFIG_BOOL
    applies_to = frozenset(
        {
            ComponentKind.MIDDLEWARE,
            ComponentKind.ROUTER,
            ComponentKind.MEMORY_POLICY,
            ComponentKind.SUBAGENT,
            ComponentKind.META,
        }
    )

    _FLIP: ClassVar[dict[str, str]] = {
        "true": "false",
        "false": "true",
        "yes": "no",
        "no": "yes",
        "on": "off",
        "off": "on",
    }
    _LINE = re.compile(
        r"^(?P<head>\s*[\w.\-]+\s*[:=]\s*)(?P<val>true|false|yes|no|on|off)(?P<tail>\s*,?\s*)$",
        re.IGNORECASE,
    )

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        try:
            doc = _load_json_object(text)
        except NotApplicableError:
            return self._invert_line(text, rng)
        sites = [
            (path, node, key)
            for path, node in _walk(doc)
            for key in sorted(node)
            if isinstance(node[key], bool)
        ]
        if not sites:
            raise NotApplicableError("no boolean in this config")
        path, node, key = _pick(rng, sites)
        node[key] = not node[key]
        return _dump(doc), f"set {key} to {str(node[key]).lower()}{_at(path)}"

    def _invert_line(self, text: str, rng: random.Random) -> tuple[str, str]:
        lines = text.splitlines()
        hits = [i for i, line in enumerate(lines) if self._LINE.match(line)]
        if not hits:
            raise NotApplicableError("no boolean in this config")
        target = int(_pick(rng, hits))
        match = self._LINE.match(lines[target])
        assert match is not None
        value = match.group("val")
        flipped = self._match_case(value, self._FLIP[value.lower()])
        lines[target] = f"{match.group('head')}{flipped}{match.group('tail')}"
        out = "\n".join(lines)
        if text.endswith("\n"):
            out += "\n"
        return out, f"line {target}: {value} became {flipped}"

    @staticmethod
    def _match_case(original: str, replacement: str) -> str:
        if original.isupper():
            return replacement.upper()
        if original[0].isupper():
            return replacement.capitalize()
        return replacement


class ShrinkMemoryK(_Mutator):
    """Shrink the retention count a memory policy keeps.

    Handles a JSON int, a `key: 12` config line, and a spelled out number in
    prose, because memory policies show up in all three shapes.
    """

    name = "shrink_memory_k"
    kind = MutatorKind.SHRINK_MEMORY_K
    applies_to = frozenset({ComponentKind.MEMORY_POLICY})

    _HINTS = (
        "top_k",
        "max",
        "keep",
        "window",
        "recent",
        "limit",
        "size",
        "items",
        "turns",
        "depth",
        "history",
        "budget",
        "count",
    )
    _WORDS: ClassVar[dict[str, int]] = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
    }
    _NUMERALS: ClassVar[dict[int, str]] = {v: k for k, v in _WORDS.items()} | {0: "zero"}
    _LINE = re.compile(r"^(?P<head>\s*(?P<key>[\w.\-]+)\s*[:=]\s*)(?P<val>\d+)(?P<tail>\s*,?\s*)$")

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        try:
            doc = _load_json_object(text)
        except NotApplicableError:
            pass
        else:
            return self._shrink_json(doc, rng)
        lines = text.splitlines()
        hits = []
        for i, line in enumerate(lines):
            match = self._LINE.match(line)
            if match and self._is_k(match.group("key")) and int(match.group("val")) > 0:
                hits.append(i)
        if hits:
            target = int(_pick(rng, hits))
            match = self._LINE.match(lines[target])
            assert match is not None
            was = int(match.group("val"))
            now = self._shrunk(was)
            lines[target] = f"{match.group('head')}{now}{match.group('tail')}"
            out = "\n".join(lines)
            if text.endswith("\n"):
                out += "\n"
            return out, f"{match.group('key')} {was} became {now}"
        return self._shrink_word(text, rng)

    def _shrink_json(self, doc: dict[str, Any], rng: random.Random) -> tuple[str, str]:
        sites = [
            (path, node, key)
            for path, node in _walk(doc)
            for key in sorted(node)
            if self._is_k(key)
            and isinstance(node[key], int)
            and not isinstance(node[key], bool)
            and node[key] > 0
        ]
        if not sites:
            raise NotApplicableError("no positive retention count in this policy")
        path, node, key = _pick(rng, sites)
        was = int(node[key])
        node[key] = self._shrunk(was)
        return _dump(doc), f"{key} {was} became {node[key]}{_at(path)}"

    def _shrink_word(self, text: str, rng: random.Random) -> tuple[str, str]:
        pattern = re.compile(rf"\b({'|'.join(self._WORDS)})\b", re.IGNORECASE)
        spans = [m for m in pattern.finditer(text)]
        if not spans:
            raise NotApplicableError("no retention count found in this policy")
        match = _pick(rng, spans)
        was = self._WORDS[match.group(1).lower()]
        now = self._shrunk(was)
        replacement = self._NUMERALS[now]
        if match.group(1)[0].isupper():
            replacement = replacement.capitalize()
        return (
            text[: match.start(1)] + replacement + text[match.end(1) :],
            f"{match.group(1)} became {replacement}",
        )

    def _is_k(self, key: str) -> bool:
        lowered = key.lower()
        return lowered in {"k", "n"} or any(hint in lowered for hint in self._HINTS)

    @staticmethod
    def _shrunk(value: int) -> int:
        return value // 2 if value >= 2 else 0


class _DegradeToolOutput(_Mutator):
    """Write a degraded output contract into the tool component as a directive.

    A text-only mutator cannot rewrite an implementation without parsing it, so
    it states the degradation instead and the runtime honours it. A runtime that
    ignores `fault_directive:` lines produces a labeled negative here, not a
    false positive, which is the safe direction to be wrong in.
    """

    kind = MutatorKind.DEGRADE_TOOL_OUTPUT
    applies_to = frozenset({ComponentKind.TOOL_IMPL})
    directive: str
    choices: tuple[int, ...]

    prefix = "fault_directive:"

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        amount = int(_pick(rng, self.choices))
        head = f"{self.prefix} {self.directive}="
        kept = [line for line in text.splitlines() if not line.strip().startswith(head)]
        out = "\n".join([*kept, f"{head}{amount}"]) + "\n"
        return out, f"{self.directive}={amount}"


class DegradeToolOutputTruncate(_DegradeToolOutput):
    """Tool returns a clipped result, so the model reads a half answer as whole."""

    name = "degrade_tool_output_truncate"
    directive = "truncate_output_chars"
    choices = (8, 16, 32, 64)


class DegradeToolOutputRaise(_DegradeToolOutput):
    """Tool fails on the Nth call, which only shows up in multi step tasks."""

    name = "degrade_tool_output_raise"
    directive = "raise_on_call"
    choices = (2, 3, 4, 5)


class RemoveExampleBlock(_Mutator):
    """Delete one worked example, leaving the instructions intact.

    Recorded as a rule deletion because MutatorKind has no example entry; the
    mutator name in the fault detail keeps the two apart.
    """

    name = "remove_example_block"
    kind = MutatorKind.DELETE_RULE
    applies_to = _PROSE_KINDS | {ComponentKind.TOOL_DESCRIPTION}

    _HEAD = re.compile(
        r"^\s*(#{1,6}\s*)?(examples?|for example|sample( input| output)?|e\.g\.)\b",
        re.IGNORECASE,
    )
    _FENCE = re.compile(r"^\s*```")

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        lines = text.splitlines()
        blocks = self._blocks(lines)
        if not blocks:
            raise NotApplicableError("no example block in this component")
        start, end = _pick(rng, blocks)
        remaining = lines[:start] + lines[end:]
        out = "\n".join(remaining)
        if text.endswith("\n") and out:
            out += "\n"
        return out, f"removed example block, lines {start} to {end - 1}"

    def _blocks(self, lines: Sequence[str]) -> list[tuple[int, int]]:
        blocks: list[tuple[int, int]] = []
        i = 0
        while i < len(lines):
            if self._FENCE.match(lines[i]):
                j = i + 1
                while j < len(lines) and not self._FENCE.match(lines[j]):
                    j += 1
                blocks.append((i, min(j + 1, len(lines))))
                i = j + 1
                continue
            if self._HEAD.match(lines[i]):
                j = i + 1
                while j < len(lines) and lines[j].strip() and not self._HEAD.match(lines[j]):
                    j += 1
                blocks.append((i, j))
                i = j
                continue
            i += 1
        return blocks


class MisorderInstructions(_Mutator):
    """Permute the instruction lines without dropping any.

    The subtle one: nothing is missing, so a diff based reviewer sees a
    reordering and shrugs, while ordering sensitive behaviour changes.
    """

    name = "misorder_instructions"
    kind = MutatorKind.MISORDER_INSTRUCTIONS
    applies_to = _PROSE_KINDS

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        lines = text.splitlines()
        filled = [i for i, line in enumerate(lines) if line.strip()]
        values = [lines[i] for i in filled]
        if len(set(values)) < 2:
            raise NotApplicableError("fewer than two distinct lines to reorder")
        order = list(range(len(values)))
        for _ in range(32):
            rng.shuffle(order)
            if [values[j] for j in order] != values:
                break
        else:
            order = order[1:] + order[:1]
        for position, line_no in enumerate(filled):
            lines[line_no] = values[order[position]]
        out = "\n".join(lines)
        if text.endswith("\n"):
            out += "\n"
        return out, f"reordered {len(values)} lines"


class StripErrorMessage(_Mutator):
    """Blank out one diagnostic message, or drop the line that carried it.

    The failure this manufactures is downstream: the agent still sees that
    something went wrong and no longer sees what.
    """

    name = "strip_error_message"
    kind = MutatorKind.STRIP_ERROR_MESSAGE
    applies_to = frozenset({ComponentKind.TOOL_IMPL, ComponentKind.MIDDLEWARE})

    _HINT = re.compile(r"error|exception|fail|invalid|not found|warn|message|raise", re.IGNORECASE)
    _QUOTED = re.compile(r"(['\"])(.+?)\1")

    def _apply(self, text: str, rng: random.Random) -> tuple[str, str]:
        lines = text.splitlines()
        hits = [i for i, line in enumerate(lines) if self._HINT.search(line)]
        if not hits:
            raise NotApplicableError("nothing that looks like a diagnostic message")
        target = int(_pick(rng, hits))
        line = lines[target]
        if self._QUOTED.search(line):
            lines[target] = self._QUOTED.sub(lambda m: f"{m.group(1)}{m.group(1)}", line)
            detail = f"emptied the message on line {target}"
        else:
            del lines[target]
            detail = f"deleted line {target}: {line.strip()[:60]!r}"
        out = "\n".join(lines)
        if text.endswith("\n"):
            out += "\n"
        return out, detail


BUILTIN_MUTATORS: tuple[FaultMutator, ...] = (
    TruncateDescription(),
    DropRequiredSchemaField(),
    LoosenTypeConstraint(),
    DeleteRule(),
    InvertConfigBool(),
    ShrinkMemoryK(),
    DegradeToolOutputTruncate(),
    DegradeToolOutputRaise(),
    RemoveExampleBlock(),
    MisorderInstructions(),
    StripErrorMessage(),
)


def mutators_for(
    kind: ComponentKind, mutators: Sequence[FaultMutator] = BUILTIN_MUTATORS
) -> list[FaultMutator]:
    return [m for m in mutators if kind in m.applies_to]
