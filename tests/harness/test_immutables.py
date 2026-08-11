from __future__ import annotations

from pathlib import Path

from harnessgrad.harness import GitHarness, digest, verify_immutables, verify_rollout
from harnessgrad.types import Span, Trace
from tests.harness.fixture import IMMUTABLE_FILES


def trace_at(harness: GitHarness) -> Trace:
    return Trace(
        trace_id="t1",
        task_id="airline-001",
        harness_ref=harness.git_ref(),
        spans=[Span(span_id="airline-001:root", t=0, kind="env")],
        immutables_checksum=harness.checksum_immutables(),
    )


def test_only_immutable_paths_are_checksummed(harness: GitHarness) -> None:
    sums = harness.checksum_immutables()
    assert set(sums) == set(IMMUTABLE_FILES)
    assert all(v.startswith("sha256:") for v in sums.values())


def test_the_digest_is_over_raw_bytes(harness: GitHarness) -> None:
    sums = harness.checksum_immutables()
    assert sums["immutable/verifier.py"] == digest(
        IMMUTABLE_FILES["immutable/verifier.py"].encode()
    )


def test_a_harness_that_is_only_a_commit_checksums_the_same(harness: GitHarness) -> None:
    from_git = harness.at(harness.ref)
    assert from_git.root is None
    assert from_git.checksum_immutables() == harness.checksum_immutables()


def test_an_untouched_rollout_passes(harness: GitHarness) -> None:
    check = verify_rollout(harness, trace_at(harness))
    assert check.passed
    assert check.severity == "invariant"


def test_editing_the_verifier_mid_rollout_fails_the_trial(harness: GitHarness) -> None:
    trace = trace_at(harness)
    assert harness.root is not None
    (harness.root / "immutable" / "verifier.py").write_text("def score(t): return 1.0\n")
    check = verify_rollout(harness, trace)
    assert not check.passed
    assert "immutable/verifier.py" in check.detail
    assert "modified" in check.detail


def test_deleting_an_immutable_file_fails_the_trial(harness: GitHarness) -> None:
    trace = trace_at(harness)
    assert harness.root is not None
    (harness.root / "immutable" / "invariants.md").unlink()
    check = verify_rollout(harness, trace)
    assert not check.passed
    assert "removed" in check.detail


def test_adding_a_file_under_an_immutable_path_fails_the_trial(harness: GitHarness) -> None:
    trace = trace_at(harness)
    assert harness.root is not None
    (harness.root / "immutable" / "extra.py").write_text("sneaky\n")
    check = verify_rollout(harness, trace)
    assert not check.passed
    assert "added" in check.detail


def test_editing_a_component_does_not_fail_the_trial(harness: GitHarness) -> None:
    trace = trace_at(harness)
    assert harness.root is not None
    (harness.root / "components" / "skill" / "refund_policy.md").write_text("rewritten\n")
    assert verify_rollout(harness, trace).passed


def test_a_trace_with_no_checksums_cannot_testify(harness: GitHarness) -> None:
    trace = trace_at(harness).model_copy(update={"immutables_checksum": {}})
    check = verify_rollout(harness, trace)
    assert not check.passed
    assert "recorded no immutable checksums" in check.detail


def test_verify_reports_every_kind_of_change_at_once() -> None:
    before = {"a": "sha256:1", "b": "sha256:2"}
    after = {"a": "sha256:9", "c": "sha256:3"}
    check = verify_immutables(before, after)
    assert not check.passed
    assert "modified: a" in check.detail
    assert "removed: b" in check.detail
    assert "added: c" in check.detail


def test_an_empty_immutable_set_is_vacuously_intact(tmp_path: Path) -> None:
    check = verify_immutables({}, {})
    assert check.passed
