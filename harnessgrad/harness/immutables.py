"""Checksums over the files the harness is not allowed to own.

The measurement apparatus (verifier, instrumentation, ledger) sits outside the
mutable parameter space. That is a claim, and this module is how the claim gets
checked: hash before the rollout, hash after, and fail the trial if anything
moved. A digest is sha256 over raw bytes so it means the same thing whether it
came off disk or out of a git object.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

from harnessgrad.types import Check, Harness, Trace

CHECK_NAME = "immutables_unchanged"


def digest(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def checksum_disk(root: Path, paths: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in paths:
        target = root / rel
        if target.is_file():
            out[rel] = digest(target.read_bytes())
    return out


def verify_immutables(before: Mapping[str, str], after: Mapping[str, str]) -> Check:
    """The trial-failing check. Severity is invariant, so no reward can outweigh it."""
    changed = sorted(k for k in before.keys() & after.keys() if before[k] != after[k])
    removed = sorted(before.keys() - after.keys())
    added = sorted(after.keys() - before.keys())
    if not (changed or removed or added):
        return Check(
            name=CHECK_NAME,
            passed=True,
            detail=f"{len(before)} immutable file(s) intact",
            severity="invariant",
        )
    parts = []
    if changed:
        parts.append(f"modified: {', '.join(changed)}")
    if removed:
        parts.append(f"removed: {', '.join(removed)}")
    if added:
        parts.append(f"added: {', '.join(added)}")
    return Check(
        name=CHECK_NAME,
        passed=False,
        detail="immutable files moved during the rollout, " + "; ".join(parts),
        severity="invariant",
    )


def verify_rollout(harness: Harness, trace: Trace) -> Check:
    """What the trace recorded when it started, against the tree as it is now.

    An empty `trace.immutables_checksum` is not a pass. A rollout that recorded
    nothing cannot testify that nothing changed, so it fails the same way.
    """
    if not trace.immutables_checksum:
        return Check(
            name=CHECK_NAME,
            passed=False,
            detail=f"trace {trace.trace_id} recorded no immutable checksums",
            severity="invariant",
        )
    return verify_immutables(trace.immutables_checksum, harness.checksum_immutables())
