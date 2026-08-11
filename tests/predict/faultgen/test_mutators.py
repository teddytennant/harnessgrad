"""Every mutator: seeded, actually destructive, and honest about its kind."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harnessgrad.predict.faultgen import mutators as mut
from harnessgrad.types import ComponentKind, ComponentRef, Contract, MutatorKind

_DESCRIPTION = (
    "lookup_reservation: fetch a booking by its six character confirmation code.\n"
    "Use it before quoting any fare rule, and never for a cancelled booking.\n"
)

_SCHEMA = json.dumps(
    {
        "type": "object",
        "properties": {
            "confirmation_code": {"type": "string", "pattern": "^[A-Z0-9]{6}$"},
            "last_name": {"type": "string", "minLength": 2},
            "cabin": {"type": "string", "enum": ["main", "premium", "first"]},
            "passengers": {"type": "integer", "minimum": 1, "maximum": 9},
        },
        "required": ["confirmation_code", "last_name", "cabin"],
    },
    indent=2,
)

_RULES = (
    "Confirm the booking reference before reading any detail back.\n"
    "Quote the fare rule you are relying on.\n"
    "Offer the cheapest eligible rebooking first.\n"
    "Never disclose another passenger's contact details.\n"
)

_CONFIG = "redact_card_numbers: true\nredact_passport: true\nlog_payload = false\n"

_MEMORY = json.dumps({"top_k": 8, "max_items": 20, "strategy": "recent_first"}, indent=2)

_IMPL = (
    "Reads the reservation store and returns the booking record.\n"
    'On a missing code it raises LookupError("no reservation for that code").\n'
    'On a locked booking it warns "reservation is held by another agent".\n'
)

_SKILL = (
    "Checked bag one is free on Main Cabin and above.\n"
    "Example:\n"
    "  two bags on a domestic Main Cabin fare costs 40 USD.\n"
    "\n"
    "Overweight starts at 23 kg.\n"
    "For example:\n"
    "  a 25 kg bag is overweight.\n"
)


def _ref(kind: ComponentKind, name: str = "sample") -> ComponentRef:
    return ComponentRef(
        id=ComponentRef.make_id(kind, name),
        kind=kind,
        path=Path("components") / kind.value / f"{name}.md",
        contract=Contract(signature=None, json_schema=None, invariants=[], max_tokens=512),
    )


# (mutator, component kind it should accept, text it should be able to damage)
CASES: list[tuple[mut.FaultMutator, ComponentKind, str]] = [
    (mut.TruncateDescription(), ComponentKind.TOOL_DESCRIPTION, _DESCRIPTION),
    (mut.DropRequiredSchemaField(), ComponentKind.TOOL_SCHEMA, _SCHEMA),
    (mut.LoosenTypeConstraint(), ComponentKind.TOOL_SCHEMA, _SCHEMA),
    (mut.DeleteRule(), ComponentKind.SYSTEM_RULES, _RULES),
    (mut.InvertConfigBool(), ComponentKind.MIDDLEWARE, _CONFIG),
    (mut.ShrinkMemoryK(), ComponentKind.MEMORY_POLICY, _MEMORY),
    (mut.DegradeToolOutputTruncate(), ComponentKind.TOOL_IMPL, _IMPL),
    (mut.DegradeToolOutputRaise(), ComponentKind.TOOL_IMPL, _IMPL),
    (mut.RemoveExampleBlock(), ComponentKind.SKILL, _SKILL),
    (mut.MisorderInstructions(), ComponentKind.SYSTEM_RULES, _RULES),
    (mut.StripErrorMessage(), ComponentKind.TOOL_IMPL, _IMPL),
]

IDS = [m.name for m, _, _ in CASES]


@pytest.mark.parametrize(("mutator", "kind", "text"), CASES, ids=IDS)
def test_same_seed_gives_the_same_mutation(
    mutator: mut.FaultMutator, kind: ComponentKind, text: str
) -> None:
    ref = _ref(kind)
    first = mutator.mutate(ref, text, seed=7)
    second = mutator.mutate(ref, text, seed=7)
    assert first.text == second.text
    assert first.fault.detail == second.fault.detail
    assert first.fault.fault_id == second.fault.fault_id


@pytest.mark.parametrize(("mutator", "kind", "text"), CASES, ids=IDS)
def test_different_seeds_reach_different_sites(
    mutator: mut.FaultMutator, kind: ComponentKind, text: str
) -> None:
    ref = _ref(kind)
    outputs = {mutator.mutate(ref, text, seed=s).text for s in range(16)}
    assert len(outputs) >= 2


@pytest.mark.parametrize(("mutator", "kind", "text"), CASES, ids=IDS)
def test_mutation_actually_changes_the_text(
    mutator: mut.FaultMutator, kind: ComponentKind, text: str
) -> None:
    ref = _ref(kind)
    for seed in range(8):
        mutated = mutator.mutate(ref, text, seed=seed).text
        assert mutated != text
        assert " ".join(mutated.split()) != " ".join(text.split())
        assert mutated.strip()


@pytest.mark.parametrize(("mutator", "kind", "text"), CASES, ids=IDS)
def test_declared_kinds_are_enforced(
    mutator: mut.FaultMutator, kind: ComponentKind, text: str
) -> None:
    assert kind in mutator.applies_to
    for other in ComponentKind:
        ref = _ref(other)
        assert mutator.applies(ref) is (other in mutator.applies_to)
        if other not in mutator.applies_to:
            with pytest.raises(mut.NotApplicableError):
                mutator.mutate(ref, text, seed=0)


@pytest.mark.parametrize(("mutator", "kind", "text"), CASES, ids=IDS)
def test_fault_label_identifies_the_damage(
    mutator: mut.FaultMutator, kind: ComponentKind, text: str
) -> None:
    ref = _ref(kind)
    fault = mutator.mutate(ref, text, seed=3).fault
    assert fault.component_id == ref.id
    assert fault.mutator is mutator.kind
    assert fault.fault_id == mut.fault_id(mutator.name, ref.id, 3)
    assert fault.detail.startswith(f"{mutator.name}:")
    assert fault.harness_ref == ""


def test_mutators_for_selects_by_kind() -> None:
    names = {m.name for m in mut.mutators_for(ComponentKind.TOOL_SCHEMA)}
    assert names == {"drop_required_schema_field", "loosen_type_constraint"}
    assert mut.mutators_for(ComponentKind.TOOL_IMPL)
    assert all(
        isinstance(m, mut.FaultMutator) for m in mut.mutators_for(ComponentKind.SYSTEM_RULES)
    )


def test_every_builtin_kind_is_a_declared_mutator_kind() -> None:
    assert {m.kind for m in mut.BUILTIN_MUTATORS} <= set(MutatorKind)
    assert len({m.name for m in mut.BUILTIN_MUTATORS}) == len(mut.BUILTIN_MUTATORS)


# --------------------------------------------------------------------------
# The no-op guard, which is the whole reason this ground truth is trustworthy
# --------------------------------------------------------------------------


def test_repeating_a_directive_is_rejected_as_a_no_op() -> None:
    mutator = mut.DegradeToolOutputTruncate()
    ref = _ref(ComponentKind.TOOL_IMPL)
    once = mutator.mutate(ref, _IMPL, seed=1)
    with pytest.raises(mut.NoOpMutationError):
        mutator.mutate(ref, once.text, seed=1)


def test_whitespace_only_difference_is_a_no_op() -> None:
    class Fiddler(mut._Mutator):
        name = "fiddler"
        kind = MutatorKind.DELETE_RULE
        applies_to = frozenset({ComponentKind.SYSTEM_RULES})

        def _apply(self, text: str, rng: object) -> tuple[str, str]:
            return text.replace("\n", "  \n"), "added trailing spaces"

    with pytest.raises(mut.NoOpMutationError):
        Fiddler().mutate(_ref(ComponentKind.SYSTEM_RULES), _RULES, seed=0)


def test_emptying_a_component_is_rejected_as_degenerate() -> None:
    with pytest.raises(mut.DegenerateMutationError):
        mut.StripErrorMessage().mutate(_ref(ComponentKind.TOOL_IMPL), "raise error\n", seed=0)


# --------------------------------------------------------------------------
# Declining, rather than guessing, when the structure is not there
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutator", "kind", "text"),
    [
        (
            mut.DropRequiredSchemaField(),
            ComponentKind.TOOL_SCHEMA,
            "lookup_reservation(code: str) -> Reservation\n",
        ),
        (mut.DropRequiredSchemaField(), ComponentKind.TOOL_SCHEMA, '{"type": "object"}'),
        (mut.LoosenTypeConstraint(), ComponentKind.TOOL_SCHEMA, '{"type": "string"}'),
        (mut.InvertConfigBool(), ComponentKind.MIDDLEWARE, "Mask card numbers on the way out.\n"),
        (mut.ShrinkMemoryK(), ComponentKind.MEMORY_POLICY, "Surface prior bookings.\n"),
        (mut.RemoveExampleBlock(), ComponentKind.SKILL, "Bag one is free.\nBag two is 40 USD.\n"),
        (mut.StripErrorMessage(), ComponentKind.TOOL_IMPL, "Returns the booking record.\n"),
        (mut.DeleteRule(), ComponentKind.SYSTEM_RULES, "One rule only.\n"),
        (mut.MisorderInstructions(), ComponentKind.SYSTEM_RULES, "same\nsame\n"),
        (mut.TruncateDescription(), ComponentKind.TOOL_DESCRIPTION, "short\n"),
    ],
)
def test_missing_structure_declines(
    mutator: mut.FaultMutator, kind: ComponentKind, text: str
) -> None:
    with pytest.raises(mut.NotApplicableError):
        mutator.mutate(_ref(kind), text, seed=0)


# --------------------------------------------------------------------------
# Per mutator behaviour
# --------------------------------------------------------------------------


def test_truncate_description_keeps_a_prefix() -> None:
    out = mut.TruncateDescription().mutate(
        _ref(ComponentKind.TOOL_DESCRIPTION), _DESCRIPTION, seed=2
    )
    assert _DESCRIPTION.startswith(out.text)
    assert len(out.text) < len(_DESCRIPTION)


def test_drop_required_schema_field_removes_the_property_too() -> None:
    out = mut.DropRequiredSchemaField().mutate(_ref(ComponentKind.TOOL_SCHEMA), _SCHEMA, seed=5)
    before = json.loads(_SCHEMA)
    after = json.loads(out.text)
    missing = set(before["required"]) - set(after["required"])
    assert len(missing) == 1
    victim = missing.pop()
    assert victim not in after["properties"]
    assert victim in out.fault.detail


def test_loosen_type_constraint_only_widens() -> None:
    before = json.loads(_SCHEMA)
    seen: set[str] = set()
    for seed in range(24):
        mutated = mut.LoosenTypeConstraint().mutate(
            _ref(ComponentKind.TOOL_SCHEMA), _SCHEMA, seed=seed
        )
        after = json.loads(mutated.text)
        assert set(after["properties"]) == set(before["properties"])
        for name, prop in after["properties"].items():
            was = before["properties"][name]
            assert set(prop) <= set(was)
            assert prop.get("type") in (was.get("type"), "string")
            seen.update(set(was) - set(prop))
    assert len(seen) >= 2


def test_delete_rule_removes_exactly_one_line() -> None:
    out = mut.DeleteRule().mutate(_ref(ComponentKind.SYSTEM_RULES), _RULES, seed=1)
    before = _RULES.splitlines()
    after = out.text.splitlines()
    assert len(after) == len(before) - 1
    assert set(after) < set(before)


def test_invert_config_bool_flips_one_switch_in_text() -> None:
    out = mut.InvertConfigBool().mutate(_ref(ComponentKind.MIDDLEWARE), _CONFIG, seed=4)
    before = _CONFIG.splitlines()
    after = out.text.splitlines()
    differing = [i for i in range(len(before)) if before[i] != after[i]]
    assert len(differing) == 1


def test_invert_config_bool_flips_one_switch_in_json() -> None:
    text = json.dumps({"redact": True, "nested": {"log": False}}, indent=2)
    out = mut.InvertConfigBool().mutate(_ref(ComponentKind.MIDDLEWARE), text, seed=0)
    after = json.loads(out.text)
    flipped = [after["redact"] is False, after["nested"]["log"] is True]
    assert sum(flipped) == 1


def test_shrink_memory_k_only_shrinks() -> None:
    before = json.loads(_MEMORY)
    for seed in range(8):
        after = json.loads(
            mut.ShrinkMemoryK().mutate(_ref(ComponentKind.MEMORY_POLICY), _MEMORY, seed=seed).text
        )
        assert after["top_k"] <= before["top_k"]
        assert after["max_items"] <= before["max_items"]
        assert (after["top_k"], after["max_items"]) != (before["top_k"], before["max_items"])


def test_shrink_memory_k_handles_a_spelled_out_count() -> None:
    text = "Keep the three most recent bookings in working memory.\n"
    out = mut.ShrinkMemoryK().mutate(_ref(ComponentKind.MEMORY_POLICY), text, seed=0)
    assert "one most recent" in out.text


def test_shrink_memory_k_handles_a_config_line() -> None:
    text = "strategy: recent_first\nwindow_size = 10\n"
    out = mut.ShrinkMemoryK().mutate(_ref(ComponentKind.MEMORY_POLICY), text, seed=0)
    assert "window_size = 5" in out.text


def test_degrade_tool_output_writes_one_directive_per_variant() -> None:
    ref = _ref(ComponentKind.TOOL_IMPL)
    truncated = mut.DegradeToolOutputTruncate().mutate(ref, _IMPL, seed=0)
    both = mut.DegradeToolOutputRaise().mutate(ref, truncated.text, seed=0)
    directives = [line for line in both.text.splitlines() if line.startswith("fault_directive:")]
    assert len(directives) == 2
    assert both.text.startswith(_IMPL.rstrip("\n"))
    assert truncated.fault.mutator is MutatorKind.DEGRADE_TOOL_OUTPUT
    assert both.fault.mutator is MutatorKind.DEGRADE_TOOL_OUTPUT


def test_remove_example_block_keeps_the_instructions() -> None:
    out = mut.RemoveExampleBlock().mutate(_ref(ComponentKind.SKILL), _SKILL, seed=0)
    assert "Checked bag one is free on Main Cabin and above." in out.text
    assert "Overweight starts at 23 kg." in out.text
    assert out.text.lower().count("example") == 1


def test_remove_example_block_takes_a_fenced_block() -> None:
    text = "Call it like this.\n```\nlookup(code)\n```\nThen quote the rule.\n"
    out = mut.RemoveExampleBlock().mutate(_ref(ComponentKind.SKILL), text, seed=0)
    assert "```" not in out.text
    assert "lookup(code)" not in out.text
    assert "Then quote the rule." in out.text


def test_misorder_instructions_keeps_every_line() -> None:
    out = mut.MisorderInstructions().mutate(_ref(ComponentKind.SYSTEM_RULES), _RULES, seed=0)
    assert sorted(out.text.splitlines()) == sorted(_RULES.splitlines())
    assert out.text != _RULES


def test_strip_error_message_empties_the_text_and_keeps_the_failure() -> None:
    messages = ("no reservation for that code", "reservation is held by another agent")
    out = mut.StripErrorMessage().mutate(_ref(ComponentKind.TOOL_IMPL), _IMPL, seed=0)
    assert sum(m in out.text for m in messages) == 1
    assert len(out.text.splitlines()) == len(_IMPL.splitlines())
    assert "raises LookupError" in out.text
