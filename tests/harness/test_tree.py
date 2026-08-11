from __future__ import annotations

from pathlib import Path

import pytest

from harnessgrad.env.mock import default_harness
from harnessgrad.harness import (
    ComponentPatch,
    ContractError,
    ContractGate,
    DirtyWorktreeError,
    GitHarness,
    GitRepo,
    HarnessError,
    UnknownComponentError,
    init_harness,
    open_harness,
)
from harnessgrad.types import ComponentKind, Harness, Intervention
from tests.harness.fixture import JSON_COMPONENT, example_harness, write_example_harness

SYSTEM_RULES = "system_rules:core"
SKILL = "skill:refund_policy"


def test_it_satisfies_the_harness_protocol(harness: GitHarness) -> None:
    assert isinstance(harness, Harness)


def test_the_component_table_matches_the_mock(harness: GitHarness) -> None:
    assert set(harness.components()) == set(default_harness().components())


def test_read_returns_the_file(harness: GitHarness) -> None:
    assert harness.read(SYSTEM_RULES) == default_harness().read(SYSTEM_RULES)


def test_reading_an_unknown_component_is_a_key_error(harness: GitHarness) -> None:
    with pytest.raises(UnknownComponentError):
        harness.read("skill:nope")
    with pytest.raises(KeyError):
        harness.read("skill:nope")


def test_git_ref_is_the_commit(harness: GitHarness) -> None:
    assert harness.git_ref() == harness.repo.head()
    assert len(harness.git_ref()) == 40


def test_kinds_survive_the_round_trip_to_disk(harness: GitHarness) -> None:
    refs = harness.components()
    assert refs["tool_impl:change_flight"].kind is ComponentKind.TOOL_IMPL
    assert refs["tool_impl:change_flight"].path.suffix == ".py"
    assert refs[JSON_COMPONENT].path.suffix == ".json"


def test_apply_returns_a_new_harness_at_a_new_ref(harness: GitHarness) -> None:
    patch = ComponentPatch.replace(SKILL, "24 hour", "48 hour", reason="widen the window")
    candidate = harness.apply(patch)
    assert candidate.ref != harness.ref
    assert "48 hour" in candidate.read(SKILL)
    assert "24 hour" in harness.read(SKILL)


def test_the_old_harness_still_reads_its_own_text_from_disk(harness: GitHarness) -> None:
    harness.apply(ComponentPatch.replace(SKILL, "24 hour", "48 hour"))
    assert harness.root is not None
    on_disk = (harness.root / harness.components()[SKILL].path).read_text()
    assert "24 hour" in on_disk


def test_the_patch_reason_lands_in_the_commit_message(harness: GitHarness) -> None:
    patch = ComponentPatch.replace(SKILL, "24 hour", "48 hour", reason="widen the window")
    candidate = harness.apply(patch)
    subject = candidate.repo.run("log", "-1", "--format=%s", candidate.ref)
    assert subject == f"{SKILL}: replace (widen the window)"


def test_candidates_chain_and_the_first_one_still_exists(harness: GitHarness) -> None:
    one = harness.apply(ComponentPatch.replace(SKILL, "24 hour", "48 hour"))
    two = one.apply(ComponentPatch.replace(SKILL, "48 hour", "72 hour"))
    assert len({harness.ref, one.ref, two.ref}) == 3
    assert "48 hour" in one.read(SKILL)
    assert "72 hour" in two.read(SKILL)


def test_rollback_is_holding_the_earlier_value(harness: GitHarness) -> None:
    candidate = harness.apply(ComponentPatch.replace(SKILL, "24 hour", "48 hour"))
    rolled_back = candidate.at(harness.ref)
    assert rolled_back.ref == harness.ref
    assert "24 hour" in rolled_back.read(SKILL)


def test_a_patch_that_changes_nothing_makes_no_candidate(harness: GitHarness) -> None:
    same = harness.apply(ComponentPatch.set_text(SKILL, harness.read(SKILL)))
    assert same.ref == harness.ref


def test_apply_enforces_the_contract(harness: GitHarness) -> None:
    with pytest.raises(ContractError, match="must still contain"):
        harness.apply(ComponentPatch.set_text(SYSTEM_RULES, "no capabilities declared"))
    with pytest.raises(ContractError, match="over 256"):
        harness.apply(ComponentPatch.set_text(SYSTEM_RULES, "provides: x\n" + "y" * 2000))
    with pytest.raises(ContractError, match="not JSON"):
        harness.apply(ComponentPatch.set_text(JSON_COMPONENT, "plain prose"))


def test_apply_refuses_an_immutable_component_at_every_gate(harness: GitHarness) -> None:
    patch = ComponentPatch.set_text("middleware:redact_pii", "nothing")
    for gate in (ContractGate.FULL, ContractGate.PERMISSIONS):
        with pytest.raises(ContractError, match="is immutable"):
            harness.apply(patch, gate=gate)


def test_the_permissions_gate_lets_a_fault_through(harness: GitHarness) -> None:
    # What FaultInjector needs: break the invariant deliberately, keep the
    # mutability rule.
    damaged = harness.apply(
        ComponentPatch.set_text(SYSTEM_RULES, "truncated"),
        gate=ContractGate.PERMISSIONS,
    )
    assert damaged.read(SYSTEM_RULES) == "truncated"
    assert damaged.ref != harness.ref


def test_patching_an_unknown_component_is_a_key_error(harness: GitHarness) -> None:
    with pytest.raises(UnknownComponentError):
        harness.apply(ComponentPatch.set_text("skill:nope", "x"))


def test_ablate_empties_the_component(harness: GitHarness) -> None:
    ablated = harness.with_intervention(Intervention(component_id=SKILL, kind="ablate"))
    assert ablated.read(SKILL) == ""
    assert ablated.ref != harness.ref
    assert harness.read(SKILL) != ""


def test_substitute_writes_the_payload(harness: GitHarness) -> None:
    out = harness.with_intervention(
        Intervention(component_id=SKILL, kind="substitute", payload="replacement")
    )
    assert out.read(SKILL) == "replacement"


def test_restore_goes_back_to_the_pristine_text(harness: GitHarness) -> None:
    ablated = harness.with_intervention(Intervention(component_id=SKILL, kind="ablate"))
    restored = ablated.with_intervention(Intervention(component_id=SKILL, kind="restore"))
    assert restored.read(SKILL) == harness.read(SKILL)
    assert restored.base_ref == harness.ref


def test_restore_after_a_patch_returns_to_the_seed(harness: GitHarness) -> None:
    edited = harness.apply(ComponentPatch.replace(SKILL, "24 hour", "48 hour"))
    restored = edited.with_intervention(Intervention(component_id=SKILL, kind="restore"))
    assert "24 hour" in restored.read(SKILL)


def test_intervention_is_measurement_so_contracts_do_not_gate_it(harness: GitHarness) -> None:
    # Ablating an immutable component is legitimate: you cannot fix it, but you
    # can still measure what it contributes.
    ablated = harness.with_intervention(
        Intervention(component_id="middleware:redact_pii", kind="ablate")
    )
    assert ablated.read("middleware:redact_pii") == ""


def test_perturb_is_not_a_tree_edit(harness: GitHarness) -> None:
    same = harness.with_intervention(
        Intervention(
            component_id=SKILL,
            kind="perturb",
            payload="the fare is refundable",
            at_span="airline-006:s2:model",
        )
    )
    assert same is harness


def test_materialize_gives_a_worktree_that_reads_the_candidate(
    harness: GitHarness, tmp_path: Path
) -> None:
    candidate = harness.apply(ComponentPatch.replace(SKILL, "24 hour", "48 hour"))
    assert candidate.root is None
    live = candidate.materialize(tmp_path / "wt")
    assert live.root is not None
    assert "48 hour" in (live.root / live.components()[SKILL].path).read_text()
    assert live.read(SKILL) == candidate.read(SKILL)
    live.release()
    assert not (tmp_path / "wt").exists()


def test_materialize_refuses_to_land_on_something(harness: GitHarness, tmp_path: Path) -> None:
    dest = tmp_path / "occupied"
    dest.mkdir()
    (dest / "keep.txt").write_text("mine\n")
    with pytest.raises(HarnessError, match="not empty"):
        harness.materialize(dest)


def test_open_refuses_a_dirty_tree(harness: GitHarness) -> None:
    assert harness.root is not None
    (harness.root / "components" / "skill" / "refund_policy.md").write_text("edited\n")
    with pytest.raises(DirtyWorktreeError):
        open_harness(harness.root)
    reopened = open_harness(harness.root, allow_dirty=True)
    assert reopened.read(SKILL) == "edited\n"


def test_open_needs_a_commit(tmp_path: Path) -> None:
    root = write_example_harness(tmp_path / "h")
    GitRepo.init(root)
    with pytest.raises(HarnessError, match="no commits"):
        open_harness(root)


def test_a_harness_in_a_subdirectory_of_the_repo(tmp_path: Path) -> None:
    repo = GitRepo.init(tmp_path / "repo")
    (repo.path / "unrelated.txt").write_text("not a component\n")
    root = write_example_harness(repo.path / "agent")
    harness = init_harness(root)
    assert harness.prefix == "agent"
    assert set(harness.components()) == set(default_harness().components())
    candidate = harness.apply(ComponentPatch.replace(SKILL, "24 hour", "48 hour"))
    assert "48 hour" in candidate.read(SKILL)
    assert candidate.repo.list_files(candidate.ref, "agent")[0].startswith("agent/")


def test_init_is_idempotent(tmp_path: Path) -> None:
    root = write_example_harness(tmp_path / "h")
    first = init_harness(root)
    second = init_harness(root)
    assert first.ref == second.ref


def test_the_seed_harness_is_its_own_base(harness: GitHarness) -> None:
    assert harness.base_ref == harness.ref


def test_two_fixtures_are_independent(tmp_path: Path) -> None:
    one = example_harness(tmp_path / "a")
    two = example_harness(tmp_path / "b")
    one.apply(ComponentPatch.replace(SKILL, "24 hour", "48 hour"))
    assert "24 hour" in two.read(SKILL)
