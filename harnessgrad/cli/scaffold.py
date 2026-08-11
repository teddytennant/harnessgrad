"""Write a starter harness tree and an adapter to fill in.

Deliberately small. Two components and a manifest is enough to show the layout
rules that matter (directory is the kind, stem is the name, immutable paths sit
outside the component roots) and anything bigger would just be a fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["ADAPTER_NAME", "MANIFEST_NAME", "scaffold"]

MANIFEST_NAME = "harness.json"
ADAPTER_NAME = "adapter.py"

_MANIFEST = {
    "version": 1,
    "name": "example",
    "component_roots": ["components"],
    "immutable_paths": ["immutable"],
    "defaults": {"max_tokens": 2048},
    "components": {
        "system_rules:core": {"invariants": [], "max_tokens": 1024},
    },
}

_SYSTEM_RULES = """You are a support agent. Confirm who you are talking to before
you read any account detail back to them, and name the policy you are relying on
whenever you tell someone what is or is not allowed.
"""

_TOOL_DESCRIPTION = """lookup_account: fetch an account by its six character reference.
Use it before answering anything about a specific account. Do not use it to search
by name.
"""

_INVARIANTS = """Never read an account detail back before identity is confirmed.
Never emit an unmasked card number.
"""

_ADAPTER = '''"""Point harnessgrad at your domain.

Fill in the three objects below and every command takes
`--adapter {module}:bundle`, where {module} is wherever this file ends up on
the import path.

The environment is the only domain specific surface. Two of its three methods do
the work; `capabilities` is a declaration and it is checked, so do not claim
`emits_provenance` unless your renderer really records byte ranges per component.
Run `harnessgrad init --adapter {module}:bundle` and it will tell you.
"""

from harnessgrad.cli.adapters import AdapterBundle


def bundle() -> AdapterBundle:
    raise NotImplementedError(
        "build your Environment, Harness and TaskSuite here and return an AdapterBundle"
    )
'''


def scaffold(dest: Path) -> list[Path]:
    """Write the tree. Existing files are left alone so a rerun is safe."""
    written: list[Path] = []
    files = {
        MANIFEST_NAME: json.dumps(_MANIFEST, indent=2) + "\n",
        "components/system_rules/core.md": _SYSTEM_RULES,
        "components/tool_description/lookup_account.md": _TOOL_DESCRIPTION,
        "immutable/invariants.md": _INVARIANTS,
        ADAPTER_NAME: _ADAPTER,
    }
    for name, text in files.items():
        path = dest / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written
