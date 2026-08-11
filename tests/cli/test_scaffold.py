from __future__ import annotations

from pathlib import Path

from harnessgrad.cli.scaffold import scaffold
from harnessgrad.harness import init_harness, load_manifest_from_dir


def test_the_scaffold_is_a_harness_the_loader_accepts(tmp_path: Path) -> None:
    scaffold(tmp_path)
    _, manifest = load_manifest_from_dir(tmp_path)
    assert manifest.name == "example"
    harness = init_harness(tmp_path)
    assert set(harness.components()) == {
        "system_rules:core",
        "tool_description:lookup_account",
    }
    assert harness.read("system_rules:core").startswith("You are a support agent")


def test_immutable_paths_are_outside_the_component_roots(tmp_path: Path) -> None:
    scaffold(tmp_path)
    harness = init_harness(tmp_path)
    assert set(harness.checksum_immutables()) == {"immutable/invariants.md"}


def test_rerunning_leaves_edits_alone(tmp_path: Path) -> None:
    scaffold(tmp_path)
    (tmp_path / "components" / "system_rules" / "core.md").write_text("mine", encoding="utf-8")
    assert scaffold(tmp_path) == []
    assert (tmp_path / "components" / "system_rules" / "core.md").read_text(encoding="utf-8") == (
        "mine"
    )
