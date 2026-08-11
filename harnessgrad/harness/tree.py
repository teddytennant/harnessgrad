"""The harness itself: a git tree of components, addressed by commit sha.

A GitHarness is a value, not a place. It holds a repo, a commit, and the
component table read at that commit, and every operation that changes anything
returns a different GitHarness at a different sha. Nothing mutates in place, so
rollback is just holding on to the earlier value.

`root` is the one piece of state that is a place: a checked out worktree. It is
optional, because a harness that only exists as a commit can still list, read,
and patch its components. An environment that needs real files calls
`materialize` and gets a worktree back.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

from harnessgrad.harness.errors import (
    DirtyWorktreeError,
    GitError,
    HarnessError,
    UnknownComponentError,
)
from harnessgrad.harness.gitrepo import DEFAULT_IDENTITY, GitRepo
from harnessgrad.harness.immutables import checksum_disk, digest
from harnessgrad.harness.layout import (
    HarnessManifest,
    discover,
    find_manifest,
    immutable_files,
    parse_manifest,
    walk_files,
)
from harnessgrad.harness.patch import ComponentPatch, ContractGate, enforce, summarize
from harnessgrad.types import ComponentRef, Intervention


@dataclass(frozen=True)
class GitHarness:
    repo: GitRepo
    ref: str
    manifest: HarnessManifest
    refs: Mapping[str, ComponentRef]
    prefix: str = ""
    root: Path | None = None
    base_ref: str = ""
    _files: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if not self.base_ref:
            # A harness with no ancestor is its own pristine version, which is
            # what `restore` has to mean on a seed harness.
            object.__setattr__(self, "base_ref", self.ref)

    # -- Harness protocol --------------------------------------------------

    def components(self) -> dict[str, ComponentRef]:
        return dict(self.refs)

    def read(self, cid: str) -> str:
        return self.read_bytes(cid).decode()

    def git_ref(self) -> str:
        return self.ref

    def checksum_immutables(self) -> dict[str, str]:
        """sha256 per immutable file. Reads the worktree when there is one.

        Reading the worktree is the point: a rollout damages files on disk, not
        in git, so hashing the commit would report success no matter what.
        """
        if self.root is not None:
            # Re-walk rather than reuse the load-time listing, so a file that
            # appeared under an immutable path since then still shows up.
            return checksum_disk(self.root, immutable_files(self.manifest, walk_files(self.root)))
        paths = immutable_files(self.manifest, self._files)
        return {rel: digest(self.repo.cat_blob(self.ref, self._git_path(rel))) for rel in paths}

    def with_intervention(self, intervention: Intervention) -> GitHarness:
        """Ablate, substitute, or restore one component, as a new commit.

        Contracts do not gate this. An intervention is a measurement that will
        never be accepted as a candidate, and refusing to ablate an immutable
        component would only hide what it contributes. `apply` is the gated path.
        """
        cid = intervention.component_id
        if intervention.kind == "perturb":
            # Not a tree edit. It rides in ReplayPlan.injections.
            return self
        ref = self._require(cid)
        match intervention.kind:
            case "ablate":
                text = ""
            case "substitute":
                text = intervention.payload or ""
            case "restore":
                text = self.repo.cat_blob(self.base_ref, self._git_path(ref.path)).decode()
        return self._write(
            ref,
            text,
            gate=ContractGate.NONE,
            message=f"{intervention.kind} {cid}",
        )

    # -- candidates --------------------------------------------------------

    def apply(
        self,
        patch: ComponentPatch,
        *,
        gate: ContractGate = ContractGate.FULL,
        message: str | None = None,
    ) -> GitHarness:
        """A new harness at a new commit, with `patch` applied to one component.

        A patch that changes nothing returns this same harness, so a new sha
        always means the content actually moved.
        """
        ref = self._require(patch.component_id)
        text = patch.apply_to(self.read(patch.component_id))
        return self._write(ref, text, gate=gate, message=message or summarize(patch))

    def at(self, ref: str) -> GitHarness:
        """The same repo at another commit. This is what rollback is."""
        sha = self.repo.run("rev-parse", "--verify", f"{ref}^{{commit}}")
        return _load(self.repo, sha, self.prefix, root=None, base_ref=self.base_ref)

    def materialize(self, dest: Path) -> GitHarness:
        """Check this commit out into a fresh worktree and return the harness on it."""
        if dest.exists() and any(dest.iterdir()):
            raise HarnessError(f"{dest} already exists and is not empty")
        self.repo.add_worktree(dest, self.ref)
        root = dest / self.prefix if self.prefix else dest
        return replace(self, root=root)

    def release(self) -> None:
        """Drop the worktree this harness was materialized into."""
        if self.root is None:
            return
        depth = len(PurePosixPath(self.prefix).parts) if self.prefix else 0
        top = self.root
        for _ in range(depth):
            top = top.parent
        self.repo.remove_worktree(top)

    # -- internals ---------------------------------------------------------

    def read_bytes(self, cid: str) -> bytes:
        ref = self._require(cid)
        rel = ref.path.as_posix()
        if self.root is not None:
            return (self.root / ref.path).read_bytes()
        return self.repo.cat_blob(self.ref, self._git_path(rel))

    def _require(self, cid: str) -> ComponentRef:
        try:
            return self.refs[cid]
        except KeyError:
            raise UnknownComponentError(cid) from None

    def _git_path(self, rel: str | Path) -> str:
        posix = PurePosixPath(rel).as_posix()
        return f"{self.prefix}/{posix}" if self.prefix else posix

    def _write(
        self, ref: ComponentRef, text: str, *, gate: ContractGate, message: str
    ) -> GitHarness:
        enforce(ref, text, gate)
        if text == self.read(ref.id):
            return self
        sha = self.repo.commit_changes(self.ref, {self._git_path(ref.path): text.encode()}, message)
        # The manifest is not a component, so the table carries over unchanged.
        return replace(self, ref=sha, root=None)


def open_harness(
    path: Path,
    *,
    identity: tuple[str, str] = DEFAULT_IDENTITY,
    allow_dirty: bool = False,
) -> GitHarness:
    """Open an existing harness directory inside an existing git repo.

    Refuses a dirty tree by default: the harness would report a commit sha that
    does not describe the files anyone is about to run.
    """
    path = path.resolve()
    repo = GitRepo.discover(path, identity=identity)
    if not repo.has_commits():
        raise HarnessError(f"{repo.path} has no commits; call init_harness first")
    prefix = _prefix_of(repo, path)
    if not allow_dirty and repo.is_dirty(str(path)):
        raise DirtyWorktreeError(f"{path} has uncommitted changes")
    return _load(repo, repo.head(), prefix, root=path)


def init_harness(
    path: Path,
    *,
    identity: tuple[str, str] = DEFAULT_IDENTITY,
    message: str = "seed harness",
) -> GitHarness:
    """Put a harness directory under git if it is not already, then open it."""
    path = path.resolve()
    try:
        repo = GitRepo.discover(path, identity=identity)
    except GitError:
        repo = GitRepo.init(path, identity=identity)
    if repo.is_dirty(str(path)) or not repo.has_commits():
        repo.commit_all(message)
    return open_harness(path, identity=identity)


def _prefix_of(repo: GitRepo, path: Path) -> str:
    top = repo.toplevel().resolve()
    if path == top:
        return ""
    return path.relative_to(top).as_posix()


def _load(
    repo: GitRepo,
    ref: str,
    prefix: str,
    *,
    root: Path | None,
    base_ref: str = "",
) -> GitHarness:
    tracked = repo.list_files(ref, prefix)
    files = tuple(_strip(prefix, f) for f in tracked)
    if root is not None:
        # The worktree is authoritative when we have one, so an untracked
        # component is discovered rather than silently ignored.
        files = tuple(sorted(set(files) | set(walk_files(root))))
    name = find_manifest(files)
    if root is not None:
        text = (root / name).read_text()
    else:
        text = repo.cat_blob(ref, f"{prefix}/{name}" if prefix else name).decode()
    manifest = parse_manifest(text, filename=name)
    return GitHarness(
        repo=repo,
        ref=ref,
        manifest=manifest,
        refs=discover(manifest, files),
        prefix=prefix,
        root=root,
        base_ref=base_ref or ref,
        _files=files,
    )


def _strip(prefix: str, path: str) -> str:
    if not prefix:
        return path
    head = f"{prefix}/"
    return path[len(head) :] if path.startswith(head) else path
