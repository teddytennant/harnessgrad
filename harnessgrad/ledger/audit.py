"""Evidence that the loop process cannot read the test partition.

The argument is made from what the kernel will enforce, not from what the code
promises: file modes, owning uid, and the mount the partition sits on. Reading
the source and concluding "nothing calls the private store" is exactly the kind
of proof that stops being true after one refactor.

`euid` and `mounts_path` are injectable so the deployed layout, where the private
root belongs to a second uid, can be checked without the test suite needing root.
"""

from __future__ import annotations

import os
import stat
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.types import Check

__all__ = [
    "AuditReport",
    "MountInfo",
    "PathFacts",
    "audit_partitions",
    "format_audit",
    "mount_for",
    "path_facts",
    "read_mounts",
    "readable_by",
]

_PROC_MOUNTS = Path("/proc/mounts")


class MountInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mount_point: str
    device: str
    fstype: str
    options: list[str] = Field(default_factory=list)

    @property
    def read_only(self) -> bool:
        return "ro" in self.options

    @property
    def nosuid(self) -> bool:
        return "nosuid" in self.options


class PathFacts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    exists: bool
    is_dir: bool = False
    mode: str = ""
    uid: int = -1
    gid: int = -1
    device_id: int = -1
    readable_by_process: bool = False
    mount: MountInfo | None = None

    @property
    def mode_bits(self) -> int:
        return int(self.mode, 8) if self.mode else 0

    @property
    def group_or_world_accessible(self) -> bool:
        return bool(self.mode_bits & 0o077)


class AuditReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    process_euid: int
    process_egid: int
    public: PathFacts
    private: PathFacts
    private_db: PathFacts
    checks: list[Check] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def isolated(self) -> bool:
        """True only when every hard check holds. Advisory checks do not gate."""
        return all(c.passed for c in self.checks if c.severity == "invariant")

    def failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def hard_failures(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == "invariant"]


def read_mounts(mounts_path: Path = _PROC_MOUNTS) -> list[MountInfo]:
    """Parse /proc/mounts. An unreadable or absent file yields nothing, not an error."""
    try:
        text = mounts_path.read_text()
    except OSError:
        return []
    out: list[MountInfo] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        out.append(
            MountInfo(
                device=parts[0],
                # The kernel escapes spaces and tabs in this field.
                mount_point=parts[1].replace("\\040", " ").replace("\\011", "\t"),
                fstype=parts[2],
                options=parts[3].split(","),
            )
        )
    return out


def mount_for(path: Path, mounts: list[MountInfo]) -> MountInfo | None:
    """Longest mount point that is a prefix of the path wins, as the kernel does it."""
    target = path.resolve()
    best: MountInfo | None = None
    for mount in mounts:
        point = Path(mount.mount_point)
        if (target == point or point in target.parents) and (
            best is None or len(mount.mount_point) > len(best.mount_point)
        ):
            best = mount
    return best


def path_facts(path: Path, mounts: list[MountInfo]) -> PathFacts:
    if not path.exists():
        return PathFacts(path=str(path), exists=False)
    info = path.stat()
    return PathFacts(
        path=str(path),
        exists=True,
        is_dir=path.is_dir(),
        mode=format(stat.S_IMODE(info.st_mode), "03o"),
        uid=info.st_uid,
        gid=info.st_gid,
        device_id=info.st_dev,
        readable_by_process=os.access(path, os.R_OK),
        mount=mount_for(path, mounts),
    )


def _check(name: str, passed: bool, detail: str, hard: bool = True) -> Check:
    return Check(name=name, passed=passed, detail=detail, severity="invariant" if hard else "soft")


def readable_by(facts: PathFacts, euid: int, egid: int) -> bool:
    """What the mode bits alone say about a given uid.

    Used when the audit is asked about a uid that is not the running process, so
    the deployed two-uid layout can be checked from here. It reads mode bits only:
    supplementary groups and POSIX ACLs are not modelled, so treat a pass as
    necessary rather than sufficient on a host that uses either.
    """
    if euid == 0:
        return True
    bits = facts.mode_bits
    if facts.uid == euid:
        return bool(bits & 0o400)
    if facts.gid == egid:
        return bool(bits & 0o040)
    return bool(bits & 0o004)


def _contains(outer: Path, inner: Path) -> bool:
    outer_r, inner_r = outer.resolve(), inner.resolve()
    return outer_r == inner_r or outer_r in inner_r.parents


def audit_partitions(
    public_root: Path | str,
    private_root: Path | str,
    *,
    private_db_name: str = "private.duckdb",
    mounts_path: Path = _PROC_MOUNTS,
    euid: int | None = None,
    egid: int | None = None,
) -> AuditReport:
    """Structured evidence for `harnessgrad gate --audit`.

    The hard checks are the ones a kernel enforces against this process. The
    single most common way a private split leaks is that the loop runs as the
    partition's own uid, and that is checked first because 0700 is worth nothing
    against its owner.
    """
    public = Path(public_root)
    private = Path(private_root)
    modelled = euid is not None
    proc_euid = os.geteuid() if euid is None else euid
    proc_egid = os.getegid() if egid is None else egid

    mounts = read_mounts(mounts_path)
    public_facts = path_facts(public, mounts)
    private_facts = path_facts(private, mounts)
    private_db_facts = path_facts(private / private_db_name, mounts)

    checks: list[Check] = []
    notes: list[str] = []

    checks.append(
        _check(
            "private_root_exists",
            private_facts.exists and private_facts.is_dir,
            f"{private} is a directory" if private_facts.exists else f"{private} is missing",
        )
    )

    checks.append(
        _check(
            "private_root_outside_public_root",
            not _contains(public, private),
            f"{private} is not under {public}"
            if not _contains(public, private)
            else f"{private} sits inside the public root, so a public glob reaches it",
        )
    )

    if private_facts.exists:
        checks.append(
            _check(
                "private_root_mode_0700",
                private_facts.mode == "700",
                f"mode is {private_facts.mode}"
                + ("" if private_facts.mode == "700" else ", expected 700"),
            )
        )
        checks.append(
            _check(
                "private_root_closed_to_group_and_world",
                not private_facts.group_or_world_accessible,
                f"mode {private_facts.mode} leaves group or other bits set"
                if private_facts.group_or_world_accessible
                else "no group or other bits set",
            )
        )
        distinct_uid = private_facts.uid != proc_euid
        checks.append(
            _check(
                "private_root_owned_by_another_uid",
                distinct_uid,
                f"owned by uid {private_facts.uid}, process euid is {proc_euid}"
                if distinct_uid
                else (
                    f"process euid {proc_euid} owns the private root, "
                    "so 0700 does not exclude it; run the loop as a separate uid"
                ),
            )
        )
        readable = (
            readable_by(private_facts, proc_euid, proc_egid)
            if modelled
            else private_facts.readable_by_process
        )
        checks.append(
            _check(
                "private_root_unreadable_by_process",
                not readable,
                f"mode {private_facts.mode} denies uid {proc_euid} read access"
                if not readable
                else f"uid {proc_euid} can read the private root",
            )
        )
        if modelled:
            notes.append(
                f"readability was computed for uid {proc_euid} from mode bits, "
                "which does not account for supplementary groups or ACLs"
            )
        if proc_euid == 0:
            notes.append(
                "process euid is 0, and root bypasses mode bits, so the permission "
                "checks below cannot constrain it"
            )

    if private_db_facts.exists:
        checks.append(
            _check(
                "private_db_closed_to_group_and_world",
                not private_db_facts.group_or_world_accessible,
                f"mode {private_db_facts.mode} on the private database file",
            )
        )
    else:
        notes.append(f"{private / private_db_name} has not been created yet")

    if public_facts.exists and private_facts.exists:
        same_device = public_facts.device_id == private_facts.device_id
        checks.append(
            _check(
                "partitions_on_separate_mounts",
                not same_device,
                "public and private roots share a device, so a mount-level guard "
                "cannot separate them"
                if same_device
                else "public and private roots are on different devices",
                hard=False,
            )
        )
    else:
        # Two device ids that were never read are not two different devices.
        absent = ", ".join(f.path for f in (public_facts, private_facts) if not f.exists)
        notes.append(f"the roots were not compared for a shared device, {absent} is missing")

    if private_facts.mount is not None:
        checks.append(
            _check(
                "private_mount_nosuid",
                private_facts.mount.nosuid,
                f"options are {','.join(private_facts.mount.options)}",
                hard=False,
            )
        )
    else:
        notes.append("no mount information available, so mount options were not checked")

    if not mounts:
        notes.append(f"{mounts_path} was empty or unreadable")

    return AuditReport(
        process_euid=proc_euid,
        process_egid=proc_egid,
        public=public_facts,
        private=private_facts,
        private_db=private_db_facts,
        checks=checks,
        notes=notes,
    )


def _facts_line(label: str, facts: PathFacts) -> str:
    return f"{label}  {facts.path} mode={facts.mode or '-'} uid={facts.uid}"


def format_audit(report: AuditReport) -> str:
    """Plain text for the CLI. One line per check, verdict last."""
    lines = [
        _facts_line("public ", report.public),
        _facts_line("private", report.private),
        f"process  euid={report.process_euid} egid={report.process_egid}",
        "",
    ]
    for check in report.checks:
        mark = "ok  " if check.passed else "FAIL"
        tag = "" if check.severity == "invariant" else " (advisory)"
        lines.append(f"{mark} {check.name}{tag}: {check.detail}")
    for note in report.notes:
        lines.append(f"note {note}")
    lines.append("")
    lines.append("isolated: yes" if report.isolated else "isolated: no")
    return "\n".join(lines)
