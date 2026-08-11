from __future__ import annotations

import os
import stat
from pathlib import Path

from harnessgrad.ledger import Ledger
from harnessgrad.ledger.audit import (
    audit_partitions,
    format_audit,
    mount_for,
    path_facts,
    read_mounts,
)
from harnessgrad.ledger.partition import PRIVATE_DB_NAME, ensure_private_root
from harnessgrad.types import Check

# The deployed layout runs the loop as one uid and owns the private root as
# another. Passing a foreign euid reproduces that here without needing root.
OTHER_UID = 424242


def named(report_checks: list[Check], name: str) -> bool:
    return next(bool(c.passed) for c in report_checks if c.name == name)


def test_private_root_is_created_at_0700(tmp_path: Path) -> None:
    root = ensure_private_root(tmp_path / "private")
    assert stat.S_IMODE(root.stat().st_mode) == 0o700


def test_ensure_private_root_tightens_an_existing_loose_directory(tmp_path: Path) -> None:
    root = tmp_path / "private"
    root.mkdir()
    os.chmod(root, 0o755)
    ensure_private_root(root)
    assert stat.S_IMODE(root.stat().st_mode) == 0o700


def test_every_private_file_is_owner_only(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", private_access=True) as led:
        private_root = led.private_root
    modes: list[int] = []
    for dirpath, dirnames, filenames in os.walk(private_root):
        modes.extend(stat.S_IMODE((Path(dirpath) / d).stat().st_mode) for d in dirnames)
        modes.extend(stat.S_IMODE((Path(dirpath) / f).stat().st_mode) for f in filenames)
    assert modes, "the private partition should have produced files"
    assert all(m & 0o077 == 0 for m in modes)


def test_audit_passes_when_the_private_root_belongs_to_another_uid(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", private_access=True) as led:
        report = led.audit(euid=OTHER_UID)
    assert report.isolated
    assert named(report.checks, "private_root_owned_by_another_uid")
    assert named(report.checks, "private_root_mode_0700")
    assert named(report.checks, "private_root_unreadable_by_process")
    assert not report.hard_failures()


def test_audit_fails_when_the_loop_owns_the_private_root(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", private_access=True) as led:
        report = led.audit()
    assert not report.isolated
    failed = {c.name for c in report.hard_failures()}
    assert "private_root_owned_by_another_uid" in failed
    assert "private_root_unreadable_by_process" in failed


def test_audit_fails_when_the_mode_is_loosened(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", private_access=True) as led:
        os.chmod(led.private_root, 0o755)
        report = led.audit(euid=OTHER_UID)
        os.chmod(led.private_root, 0o700)
    failed = {c.name for c in report.hard_failures()}
    assert "private_root_mode_0700" in failed
    assert "private_root_closed_to_group_and_world" in failed


def test_audit_fails_when_the_private_db_is_group_readable(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", private_access=True) as led:
        os.chmod(led.private_root / PRIVATE_DB_NAME, 0o640)
        report = led.audit(euid=OTHER_UID)
    assert "private_db_closed_to_group_and_world" in {c.name for c in report.hard_failures()}


def test_audit_fails_when_the_private_root_is_nested_in_the_public_one(tmp_path: Path) -> None:
    public = tmp_path / "pub"
    with Ledger(public, public / "private", private_access=True) as led:
        report = led.audit(euid=OTHER_UID)
    assert "private_root_outside_public_root" in {c.name for c in report.hard_failures()}


def test_audit_reports_a_missing_private_root(tmp_path: Path) -> None:
    report = audit_partitions(tmp_path / "pub", tmp_path / "gone", euid=OTHER_UID)
    assert not report.isolated
    assert "private_root_exists" in {c.name for c in report.hard_failures()}
    assert any("has not been created yet" in n for n in report.notes)


def test_root_gets_a_note_because_mode_bits_do_not_bind_it(tmp_path: Path) -> None:
    ensure_private_root(tmp_path / "private")
    report = audit_partitions(tmp_path / "pub", tmp_path / "private", euid=0)
    assert any("euid is 0" in n for n in report.notes)


def test_mounts_are_parsed_from_configuration(tmp_path: Path) -> None:
    mounts_file = tmp_path / "mounts"
    mounts_file.write_text(
        "/dev/sda1 / ext4 rw,relatime 0 0\n"
        f"private-vol {tmp_path}/private ext4 ro,nosuid,nodev,noexec 0 0\n"
    )
    mounts = read_mounts(mounts_file)
    assert [m.mount_point for m in mounts] == ["/", f"{tmp_path}/private"]
    assert mounts[1].read_only
    assert mounts[1].nosuid

    private = ensure_private_root(tmp_path / "private")
    assert mount_for(private, mounts) is not None
    facts = path_facts(private, mounts)
    assert facts.mount is not None
    assert facts.mount.device == "private-vol"


def test_longest_matching_mount_point_wins(tmp_path: Path) -> None:
    mounts_file = tmp_path / "mounts"
    mounts_file.write_text(
        f"root-vol {tmp_path} ext4 rw 0 0\ndeep-vol {tmp_path}/a/b ext4 rw 0 0\n"
    )
    mounts = read_mounts(mounts_file)
    target = tmp_path / "a" / "b" / "c"
    target.mkdir(parents=True)
    found = mount_for(target, mounts)
    assert found is not None
    assert found.device == "deep-vol"


def test_separate_mount_is_advisory_not_a_hard_failure(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", private_access=True) as led:
        report = led.audit(euid=OTHER_UID)
    shared = next(c for c in report.checks if c.name == "partitions_on_separate_mounts")
    assert shared.severity == "soft"
    assert not shared.passed
    assert report.isolated


def test_two_roots_that_do_not_exist_are_not_two_mounts(tmp_path: Path) -> None:
    # Both stat calls fail, both device ids stay -1, and the old version read
    # that as separate mounts and printed a passing advisory line.
    report = audit_partitions(tmp_path / "pub", tmp_path / "gone", euid=OTHER_UID)
    assert "partitions_on_separate_mounts" not in {c.name for c in report.checks}
    assert any("not compared for a shared device" in n for n in report.notes)


def test_the_mount_comparison_runs_once_both_roots_are_there(tmp_path: Path) -> None:
    (tmp_path / "pub").mkdir()
    ensure_private_root(tmp_path / "private")
    report = audit_partitions(tmp_path / "pub", tmp_path / "private", euid=OTHER_UID)
    shared = next(c for c in report.checks if c.name == "partitions_on_separate_mounts")
    assert not shared.passed
    assert "share a device" in shared.detail


def test_unreadable_mounts_file_is_not_fatal(tmp_path: Path) -> None:
    assert read_mounts(tmp_path / "nope") == []
    report = audit_partitions(
        tmp_path / "pub", tmp_path / "private", mounts_path=tmp_path / "nope", euid=OTHER_UID
    )
    assert any("empty or unreadable" in n for n in report.notes)


def test_format_audit_names_every_check(tmp_path: Path) -> None:
    with Ledger(tmp_path / "pub", private_access=True) as led:
        report = led.audit(euid=OTHER_UID)
    text = format_audit(report)
    assert all(c.name in text for c in report.checks)
    assert text.endswith("isolated: yes")
