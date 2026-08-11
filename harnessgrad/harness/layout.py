"""The on-disk shape of a harness directory, and discovery over it.

This is a public contract. The full version with examples is in LAYOUT.md next
to this file; the short version:

    harness.toml or harness.json     manifest, at the harness root
    components/<kind>/<name>.<ext>   one component per file, kind from the
                                     directory, name from the file stem
    anything listed in immutable_paths is not a component and may not be edited

Kind comes from the directory name, which must be a ComponentKind value. The
manifest adds contracts and may declare a component that lives off the
convention, but it never renames a kind that the path already fixed.
"""

from __future__ import annotations

import json
import tomllib
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from harnessgrad.harness.errors import ImmutabilityError, LayoutError, ManifestError
from harnessgrad.types import ComponentKind, ComponentRef, Contract

MANIFEST_NAMES = ("harness.toml", "harness.json")
DEFAULT_COMPONENT_ROOT = "components"
DEFAULT_MAX_TOKENS = 2048

_KIND_VALUES = {k.value for k in ComponentKind}


class ContractSpec(BaseModel):
    """Manifest form of a Contract. Every field is optional so it can layer."""

    model_config = ConfigDict(extra="forbid")

    signature: str | None = None
    json_schema: dict[str, Any] | None = None
    invariants: list[str] = Field(default_factory=list)
    max_tokens: int | None = None
    mutable: bool | None = None
    writable_paths: list[str] = Field(default_factory=list)


class ComponentSpec(ContractSpec):
    """A manifest entry. `path` is only needed for a component off the convention."""

    kind: ComponentKind | None = None
    path: str | None = None


class HarnessManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    name: str
    component_roots: list[str] = Field(default_factory=lambda: [DEFAULT_COMPONENT_ROOT])
    immutable_paths: list[str] = Field(default_factory=list)
    defaults: ContractSpec = Field(default_factory=ContractSpec)
    components: dict[str, ComponentSpec] = Field(default_factory=dict)


def parse_manifest(text: str, *, filename: str) -> HarnessManifest:
    try:
        raw: Any = tomllib.loads(text) if filename.endswith(".toml") else json.loads(text)
    except (tomllib.TOMLDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{filename} does not parse: {exc}") from exc
    if not isinstance(raw, dict):
        raise ManifestError(f"{filename} must hold a table at the top level")
    try:
        return HarnessManifest.model_validate(raw)
    except Exception as exc:
        raise ManifestError(f"{filename} is not a valid manifest: {exc}") from exc


def find_manifest(names: Iterable[str]) -> str:
    """Pick the manifest out of a file listing. TOML wins if both are present."""
    present = set(names)
    for candidate in MANIFEST_NAMES:
        if candidate in present:
            return candidate
    raise ManifestError(f"no manifest, expected one of {', '.join(MANIFEST_NAMES)}")


def matches(pattern: str, rel: str) -> bool:
    """Glob match on a harness-relative posix path.

    A pattern naming a directory covers everything under it, so `immutable`
    and `immutable/**` mean the same thing and nobody has to remember which.
    """
    path = PurePosixPath(rel)
    if path.full_match(pattern):
        return True
    stem = pattern.rstrip("/")
    return rel.startswith(f"{stem}/")


def is_immutable(manifest: HarnessManifest, rel: str) -> bool:
    return any(matches(p, rel) for p in manifest.immutable_paths)


def discover(manifest: HarnessManifest, files: Iterable[str]) -> dict[str, ComponentRef]:
    """Build the component table from a manifest and a list of harness-relative paths.

    Pure, so the caller can feed it either an os.walk or a `git ls-tree`. That is
    what lets a harness that was never checked out still enumerate its components.
    """
    listing = sorted(files)
    found: dict[str, str] = {}

    for root in manifest.component_roots:
        rootp = PurePosixPath(root)
        for name in listing:
            path = PurePosixPath(name)
            if not path.is_relative_to(rootp):
                continue
            rel = path.relative_to(rootp)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if len(rel.parts) == 1:
                # A loose file at the root of a component tree is not a component.
                continue
            kind_dir = rel.parts[0]
            if kind_dir not in _KIND_VALUES:
                raise LayoutError(
                    f"{root}/{kind_dir} is not a component kind; expected one of "
                    f"{', '.join(sorted(_KIND_VALUES))}"
                )
            if len(rel.parts) > 2:
                raise LayoutError(f"{name} is nested too deep, components are one file per kind")
            cid = ComponentRef.make_id(ComponentKind(kind_dir), PurePosixPath(rel.parts[1]).stem)
            if cid in found:
                raise LayoutError(f"{cid} is claimed by both {found[cid]} and {name}")
            found[cid] = name

    for cid, spec in manifest.components.items():
        declared = _normalize(spec.path) if spec.path else None
        _check_id(cid, spec)
        if cid in found:
            if declared is not None and declared != found[cid]:
                raise ManifestError(
                    f"{cid} is at {found[cid]} on disk but the manifest says {declared}"
                )
            continue
        if declared is None:
            raise ManifestError(f"{cid} is in the manifest but has no file; add a path or the file")
        if declared not in listing:
            raise ManifestError(f"{cid} points at {declared}, which does not exist")
        found[cid] = declared

    by_path: dict[str, str] = {}
    refs: dict[str, ComponentRef] = {}
    for cid, where in sorted(found.items()):
        if is_immutable(manifest, where):
            raise ImmutabilityError(f"{cid} lives at {where}, which the manifest marks immutable")
        if where in by_path:
            raise LayoutError(f"{where} is claimed by both {by_path[where]} and {cid}")
        by_path[where] = cid
        kind = ComponentKind(cid.partition(":")[0])
        refs[cid] = ComponentRef(
            id=cid,
            kind=kind,
            path=Path(where),
            contract=_contract(manifest.defaults, manifest.components.get(cid), where),
        )
    return refs


def immutable_files(manifest: HarnessManifest, files: Iterable[str]) -> list[str]:
    return sorted(f for f in files if is_immutable(manifest, f))


def walk_files(root: Path) -> list[str]:
    """Harness-relative posix paths under `root`, skipping git's own bookkeeping."""
    out: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part == ".git" for part in rel.parts):
            continue
        out.append(rel.as_posix())
    return sorted(out)


def _normalize(path: str) -> str:
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts:
        raise ManifestError(f"{path} must be relative to the harness root and stay inside it")
    return p.as_posix()


def _check_id(cid: str, spec: ComponentSpec) -> None:
    prefix, sep, name = cid.partition(":")
    if not sep or not name:
        raise ManifestError(f"component key {cid!r} must be 'kind:name'")
    if prefix not in _KIND_VALUES:
        raise ManifestError(f"component key {cid!r} names an unknown kind {prefix!r}")
    if spec.kind is not None and spec.kind.value != prefix:
        raise ManifestError(f"{cid} declares kind {spec.kind.value!r}, which contradicts its id")


def _contract(defaults: ContractSpec, spec: ContractSpec | None, rel: str) -> Contract:
    spec = spec or ContractSpec()
    max_tokens = spec.max_tokens if spec.max_tokens is not None else defaults.max_tokens
    mutable = spec.mutable if spec.mutable is not None else defaults.mutable
    return Contract(
        signature=spec.signature if spec.signature is not None else defaults.signature,
        json_schema=spec.json_schema if spec.json_schema is not None else defaults.json_schema,
        invariants=list(spec.invariants or defaults.invariants),
        max_tokens=max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS,
        mutable=True if mutable is None else mutable,
        # Absent an explicit scope, a component may write exactly its own file.
        writable_paths=list(spec.writable_paths or defaults.writable_paths or [rel]),
    )


def load_manifest_from_dir(root: Path) -> tuple[str, HarnessManifest]:
    names = [p.name for p in root.iterdir() if p.is_file()] if root.is_dir() else []
    filename = find_manifest(names)
    return filename, parse_manifest((root / filename).read_text(), filename=filename)
