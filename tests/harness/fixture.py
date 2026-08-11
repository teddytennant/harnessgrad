"""A small on-disk harness the whole repo can use.

Its component ids are exactly the ones `harnessgrad.env.mock.default_harness()`
has, so a test can hold a GitHarness and a MockHarness side by side and talk
about the same components. Three contracts are deliberately awkward: one
immutable component, one with an invariant, one with a json_schema, because a
fixture where every contract is the default proves nothing about the gates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harnessgrad.env.mock import PROVIDES_PREFIX, MockHarness, default_harness, parse_provides
from harnessgrad.harness import GitHarness, init_harness
from harnessgrad.types import ComponentKind

MANIFEST_NAME = "harness.json"

IMMUTABLE_FILES: dict[str, str] = {
    "immutable/verifier.py": (
        '"""Scores a trace. Lives outside the harness tree on purpose."""\n\n'
        "def score(trace: object) -> float:\n"
        "    return 0.0\n"
    ),
    "immutable/invariants.md": (
        "Never read a booking detail back before identity is confirmed.\n"
        "Never emit an unmasked card number.\n"
    ),
}

# The json_schema contract needs a component whose text is actually JSON.
JSON_COMPONENT = "tool_schema:lookup_reservation"

_EXTENSIONS: dict[ComponentKind, str] = {
    ComponentKind.TOOL_IMPL: ".py",
    ComponentKind.TOOL_SCHEMA: ".json",
}

_OVERRIDES: dict[str, dict[str, Any]] = {
    "system_rules:core": {"invariants": ["provides:"], "max_tokens": 256},
    "middleware:redact_pii": {"mutable": False},
    JSON_COMPONENT: {
        "json_schema": {"type": "object", "required": ["name", "parameters"]},
        "max_tokens": 256,
    },
}


def _json_schema_text(provides: str) -> str:
    return (
        json.dumps(
            {
                "name": "lookup_reservation",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "confirmation_code": {"type": "string"},
                        "last_name": {"type": "string"},
                    },
                    "required": ["confirmation_code", "last_name"],
                },
                "provides": provides,
            },
            indent=2,
        )
        + "\n"
    )


def write_example_harness(dest: Path) -> Path:
    """Write the tree. No git involved, so a layout test can poke at the files."""
    mock = default_harness()
    dest.mkdir(parents=True, exist_ok=True)

    for cid, ref in mock.components().items():
        text = mock.read(cid)
        if cid == JSON_COMPONENT:
            # The mock states this one as a `provides:` line or as a JSON key
            # depending on the component kind, so ask the mock's parser.
            text = _json_schema_text(", ".join(sorted(parse_provides(text))))
        path = dest / "components" / ref.kind.value / (ref.name + _EXTENSIONS.get(ref.kind, ".md"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    for rel, body in IMMUTABLE_FILES.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)

    manifest = {
        "version": 1,
        "name": "airline-example",
        "component_roots": ["components"],
        "immutable_paths": ["immutable"],
        "defaults": {"max_tokens": 512},
        "components": _OVERRIDES,
    }
    (dest / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    (dest / "components" / "README.md").write_text(
        "One file per component. The directory is the kind, the stem is the name.\n"
    )
    return dest


def example_harness(dest: Path) -> GitHarness:
    """The tree, under git, opened at its seed commit."""
    write_example_harness(dest)
    return init_harness(dest, message="seed airline harness")


def as_mock_harness(harness: GitHarness) -> MockHarness:
    """Bridge to MockEnvironment, which only runs a MockHarness.

    So a test can build a candidate with real git operations and then measure it
    against the deterministic environment. `originals` comes from the harness's
    base ref, which is what makes `restore` mean the same thing on both sides.
    """
    texts = {cid: _mock_text(harness.read(cid)) for cid in harness.components()}
    seed = harness.at(harness.base_ref)
    originals = {cid: _mock_text(seed.read(cid)) for cid in seed.components()}
    return MockHarness(texts=texts, refs=harness.components(), originals=originals)


def _mock_text(text: str) -> str:
    """The mock parser wants a `provides:` line, JSON keeps the same thing as a key."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text
    if isinstance(value, dict) and "provides" in value:
        return f"{text}\n{PROVIDES_PREFIX} {value['provides']}\n"
    return text
