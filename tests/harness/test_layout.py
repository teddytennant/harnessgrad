from __future__ import annotations

import json
from pathlib import Path

import pytest

from harnessgrad.harness import (
    ComponentSpec,
    HarnessManifest,
    ImmutabilityError,
    LayoutError,
    ManifestError,
    discover,
    immutable_files,
    is_immutable,
    parse_manifest,
    walk_files,
)
from harnessgrad.harness.layout import (
    DEFAULT_MAX_TOKENS,
    ContractSpec,
    find_manifest,
    load_manifest_from_dir,
    matches,
)
from harnessgrad.types import ComponentKind
from tests.harness.fixture import write_example_harness


def manifest(**kw: object) -> HarnessManifest:
    return HarnessManifest.model_validate({"name": "t", **kw})


def test_kind_and_name_come_from_the_path() -> None:
    refs = discover(manifest(), ["components/system_rules/core.md"])
    ref = refs["system_rules:core"]
    assert ref.kind is ComponentKind.SYSTEM_RULES
    assert ref.name == "core"
    assert ref.path == Path("components/system_rules/core.md")


def test_extension_is_free_but_the_stem_is_the_name() -> None:
    refs = discover(
        manifest(),
        ["components/tool_impl/lookup.py", "components/tool_schema/lookup.json"],
    )
    assert set(refs) == {"tool_impl:lookup", "tool_schema:lookup"}


def test_loose_files_and_dotfiles_are_not_components() -> None:
    refs = discover(
        manifest(),
        [
            "components/README.md",
            "components/.gitkeep",
            "components/skill/.hidden.md",
            "components/skill/refunds.md",
        ],
    )
    assert set(refs) == {"skill:refunds"}


def test_a_directory_that_is_not_a_kind_fails_loudly() -> None:
    with pytest.raises(LayoutError, match="not a component kind"):
        discover(manifest(), ["components/system_prompt/core.md"])


def test_nesting_deeper_than_kind_and_name_fails() -> None:
    with pytest.raises(LayoutError, match="nested too deep"):
        discover(manifest(), ["components/skill/refunds/body.md"])


def test_two_files_claiming_one_id_fails() -> None:
    with pytest.raises(LayoutError, match="claimed by both"):
        discover(manifest(), ["components/skill/refunds.md", "components/skill/refunds.txt"])


def test_manifest_can_declare_a_component_off_the_convention() -> None:
    m = manifest(components={"meta:diagnoser": {"path": "prompts/diagnoser.txt"}})
    refs = discover(m, ["prompts/diagnoser.txt"])
    assert refs["meta:diagnoser"].path == Path("prompts/diagnoser.txt")


def test_manifest_path_must_exist() -> None:
    m = manifest(components={"meta:diagnoser": {"path": "prompts/missing.txt"}})
    with pytest.raises(ManifestError, match="does not exist"):
        discover(m, ["prompts/diagnoser.txt"])


def test_manifest_entry_without_a_file_fails() -> None:
    with pytest.raises(ManifestError, match="no file"):
        discover(manifest(components={"skill:ghost": {}}), [])


def test_manifest_path_disagreeing_with_disk_fails() -> None:
    m = manifest(components={"skill:refunds": {"path": "elsewhere/refunds.md"}})
    with pytest.raises(ManifestError, match="on disk"):
        discover(m, ["components/skill/refunds.md", "elsewhere/refunds.md"])


def test_manifest_kind_contradicting_the_id_fails() -> None:
    m = manifest(components={"skill:refunds": {"kind": "meta"}})
    with pytest.raises(ManifestError, match="contradicts"):
        discover(m, ["components/skill/refunds.md"])


def test_unknown_kind_in_a_manifest_key_fails() -> None:
    m = manifest(components={"vibes:refunds": {"path": "a.md"}})
    with pytest.raises(ManifestError, match="unknown kind"):
        discover(m, ["a.md"])


def test_escaping_the_harness_root_fails() -> None:
    m = manifest(components={"skill:x": {"path": "../outside.md"}})
    with pytest.raises(ManifestError, match="stay inside"):
        discover(m, ["../outside.md"])


def test_a_component_under_an_immutable_path_is_refused() -> None:
    m = manifest(
        immutable_paths=["components/middleware"],
        component_roots=["components"],
    )
    with pytest.raises(ImmutabilityError, match="immutable"):
        discover(m, ["components/middleware/redact.md"])


def test_contract_defaults_layer_under_per_component_overrides() -> None:
    m = manifest(
        defaults={"max_tokens": 100, "mutable": True},
        components={"skill:refunds": {"max_tokens": 40, "mutable": False}},
    )
    refs = discover(m, ["components/skill/refunds.md", "components/skill/bags.md"])
    assert refs["skill:refunds"].contract.max_tokens == 40
    assert refs["skill:refunds"].contract.mutable is False
    assert refs["skill:bags"].contract.max_tokens == 100
    assert refs["skill:bags"].contract.mutable is True


def test_max_tokens_falls_back_to_the_package_default() -> None:
    refs = discover(manifest(), ["components/skill/bags.md"])
    assert refs["skill:bags"].contract.max_tokens == DEFAULT_MAX_TOKENS


def test_writable_paths_default_to_the_components_own_file() -> None:
    refs = discover(manifest(), ["components/skill/bags.md"])
    assert refs["skill:bags"].contract.writable_paths == ["components/skill/bags.md"]


def test_a_directory_pattern_covers_everything_under_it() -> None:
    assert matches("immutable", "immutable/verifier.py")
    assert matches("immutable/**", "immutable/deep/verifier.py")
    assert matches("components/skill/*.md", "components/skill/bags.md")
    assert not matches("immutable", "immutables.py")
    assert not matches("components/*.md", "components/skill/bags.md")


def test_immutable_helpers_agree() -> None:
    m = manifest(immutable_paths=["immutable", "invariants.md"])
    files = ["immutable/v.py", "invariants.md", "components/skill/bags.md"]
    assert immutable_files(m, files) == ["immutable/v.py", "invariants.md"]
    assert is_immutable(m, "immutable/v.py")
    assert not is_immutable(m, "components/skill/bags.md")


def test_toml_wins_over_json() -> None:
    assert find_manifest(["harness.json", "harness.toml"]) == "harness.toml"
    assert find_manifest(["harness.json"]) == "harness.json"
    with pytest.raises(ManifestError, match="no manifest"):
        find_manifest(["README.md"])


def test_toml_and_json_manifests_parse_the_same() -> None:
    from_toml = parse_manifest(
        'name = "airline"\nimmutable_paths = ["immutable"]\n', filename="harness.toml"
    )
    from_json = parse_manifest(
        json.dumps({"name": "airline", "immutable_paths": ["immutable"]}),
        filename="harness.json",
    )
    assert from_toml == from_json


def test_a_broken_manifest_says_which_file() -> None:
    with pytest.raises(ManifestError, match=r"harness\.json does not parse"):
        parse_manifest("{oops", filename="harness.json")
    with pytest.raises(ManifestError, match="not a valid manifest"):
        parse_manifest("{}", filename="harness.json")
    with pytest.raises(ManifestError, match="Extra inputs are not permitted"):
        parse_manifest('{"name": "a", "surprise": 1}', filename="harness.json")


def test_specs_reject_unknown_keys() -> None:
    with pytest.raises(ValueError, match="extra"):
        ContractSpec.model_validate({"maxTokens": 4})
    with pytest.raises(ValueError, match="extra"):
        ComponentSpec.model_validate({"kind": "skill", "pathh": "a.md"})


def test_walk_files_is_relative_and_skips_git(tmp_path: Path) -> None:
    root = write_example_harness(tmp_path / "h")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("noise\n")
    files = walk_files(root)
    assert "harness.json" in files
    assert "components/system_rules/core.md" in files
    assert not any(f.startswith(".git/") for f in files)


def test_the_example_fixture_discovers_thirteen_components(tmp_path: Path) -> None:
    root = write_example_harness(tmp_path / "h")
    filename, m = load_manifest_from_dir(root)
    refs = discover(m, walk_files(root))
    assert filename == "harness.json"
    assert len(refs) == 13
    assert refs["middleware:redact_pii"].contract.mutable is False
    assert refs["system_rules:core"].contract.invariants == ["provides:"]
