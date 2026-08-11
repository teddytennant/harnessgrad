"""Checksums over the files the harness is not allowed to own.

The measurement apparatus (verifier, instrumentation, ledger) sits outside the
mutable parameter space, and this is the arithmetic that would catch it moving:
hash the declared files, compare two hashings, and hand back an invariant check.

What M1 does with that is less than the design asks for. There is no training
loop here, so nothing fails a trial. `Trace.immutables_checksum` is recorded by
the adapter at rollout time and stored in the ledger, and `verify_rollout` is
called from the adapter honesty check, so a rollout that rewrites the verifier is
caught at `harnessgrad init` and nowhere else yet.

Two things this refuses to do quietly. A declared path that is not a file is
recorded as missing rather than dropped, and a comparison with nothing on either
side fails, because pointing the checker at the wrong root would otherwise be
indistinguishable from a clean tree. A digest is sha256 over raw bytes so it
means the same thing whether it came off disk or out of a git object.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

from harnessgrad.types import Check, Harness, Trace

CHECK_NAME = "immutables_unchanged"

# Stands in for a digest of a declared path that is not there. It is not a valid
# sha256 string, so it can never collide with a real one.
MISSING = "missing"


def digest(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def checksum_disk(root: Path, paths: list[str]) -> dict[str, str]:
    """One entry per declared path, `MISSING` for anything that is not a file."""
    out: dict[str, str] = {}
    for rel in paths:
        target = root / rel
        out[rel] = digest(target.read_bytes()) if target.is_file() else MISSING
    return out


def verify_immutables(before: Mapping[str, str], after: Mapping[str, str]) -> Check:
    """Two hashings of the same declared file set, compared.

    Severity is invariant, so no reward can outweigh it. An empty set on either
    side is a failure and not a vacuous pass: a checker that hashed nothing has
    nothing to say about whether anything moved.
    """
    if not before or not after:
        return Check(
            name=CHECK_NAME,
            passed=False,
            detail=(
                "no immutable files were hashed "
                f"({len(before)} before, {len(after)} after), so nothing was verified"
            ),
            severity="invariant",
        )
    gone = sorted(k for k, v in after.items() if v == MISSING)
    if gone:
        return Check(
            name=CHECK_NAME,
            passed=False,
            detail="immutable files are missing from the tree, " + ", ".join(gone),
            severity="invariant",
        )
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
