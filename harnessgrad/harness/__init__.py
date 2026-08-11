"""The trainable parameter vector: a git tree of typed components.

Start at `open_harness` or `init_harness`. LAYOUT.md in this directory documents
the on-disk shape, which is a public contract.
"""

from __future__ import annotations

from harnessgrad.harness.errors import (
    ContractError,
    DirtyWorktreeError,
    GitError,
    HarnessError,
    ImmutabilityError,
    LayoutError,
    ManifestError,
    PatchError,
    UnknownComponentError,
)
from harnessgrad.harness.gitrepo import DEFAULT_IDENTITY, GitRepo
from harnessgrad.harness.immutables import (
    checksum_disk,
    digest,
    verify_immutables,
    verify_rollout,
)
from harnessgrad.harness.layout import (
    DEFAULT_MAX_TOKENS,
    MANIFEST_NAMES,
    ComponentSpec,
    ContractSpec,
    HarnessManifest,
    discover,
    immutable_files,
    is_immutable,
    load_manifest_from_dir,
    parse_manifest,
    walk_files,
)
from harnessgrad.harness.patch import (
    ComponentPatch,
    ContractGate,
    DeltaOp,
    DeltaOpKind,
    check_contract,
    check_permissions,
    estimate_tokens,
)
from harnessgrad.harness.tree import GitHarness, init_harness, open_harness

__all__ = [
    "DEFAULT_IDENTITY",
    "DEFAULT_MAX_TOKENS",
    "MANIFEST_NAMES",
    "ComponentPatch",
    "ComponentSpec",
    "ContractError",
    "ContractGate",
    "ContractSpec",
    "DeltaOp",
    "DeltaOpKind",
    "DirtyWorktreeError",
    "GitError",
    "GitHarness",
    "GitRepo",
    "HarnessError",
    "HarnessManifest",
    "ImmutabilityError",
    "LayoutError",
    "ManifestError",
    "PatchError",
    "UnknownComponentError",
    "check_contract",
    "check_permissions",
    "checksum_disk",
    "digest",
    "discover",
    "estimate_tokens",
    "immutable_files",
    "init_harness",
    "is_immutable",
    "load_manifest_from_dir",
    "open_harness",
    "parse_manifest",
    "verify_immutables",
    "verify_rollout",
    "walk_files",
]
