"""Plain git over subprocess. No versioning layer of our own.

Two things here are worth knowing. Commits are built with plumbing
(`hash-object`, `update-index`, `write-tree`, `commit-tree`) against a throwaway
index, so producing a candidate never touches a working tree and can never leave
one half written. And every new commit gets a ref under `refs/harnessgrad/` so a
candidate sha is not dangling garbage waiting for gc.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from harnessgrad.harness.errors import GitError

# Identity for commits this library makes. Deliberately not the operator's, and
# deliberately not read from global config, so commits work on a bare machine.
DEFAULT_IDENTITY = ("harnessgrad", "harnessgrad@invalid")

CANDIDATE_REF_PREFIX = "refs/harnessgrad/candidates"

# Signing prompts and background gc both turn a fast path into a hang.
_CONFIG = (
    "-c",
    "commit.gpgsign=false",
    "-c",
    "gc.auto=0",
    "-c",
    "core.hooksPath=/dev/null",
)

_DEFAULT_MODE = "100644"


@dataclass(frozen=True)
class GitRepo:
    path: Path
    identity: tuple[str, str] = DEFAULT_IDENTITY

    @staticmethod
    def init(path: Path, identity: tuple[str, str] = DEFAULT_IDENTITY) -> GitRepo:
        path.mkdir(parents=True, exist_ok=True)
        repo = GitRepo(path=path, identity=identity)
        repo.run("init", "-q", "-b", "main")
        return repo

    @staticmethod
    def discover(start: Path, identity: tuple[str, str] = DEFAULT_IDENTITY) -> GitRepo:
        """The repo containing `start`, whether or not `start` is its top level."""
        probe = GitRepo(path=start, identity=identity)
        top = probe.run("rev-parse", "--show-toplevel")
        return GitRepo(path=Path(top), identity=identity)

    # -- process -----------------------------------------------------------

    def run_bytes(
        self,
        *args: str,
        stdin: bytes | None = None,
        env_extra: Mapping[str, str] | None = None,
    ) -> bytes:
        argv = ["git", "-C", str(self.path), *_CONFIG, *args]
        proc = subprocess.run(argv, input=stdin, capture_output=True, env=self._env(env_extra))
        if proc.returncode != 0:
            raise GitError(list(args), proc.returncode, proc.stderr.decode(errors="replace"))
        return proc.stdout

    def run(self, *args: str, stdin: bytes | None = None) -> str:
        return self.run_bytes(*args, stdin=stdin).decode().strip()

    def _env(self, extra: Mapping[str, str] | None) -> dict[str, str]:
        name, email = self.identity
        env = dict(os.environ)
        env.update(
            {
                "GIT_AUTHOR_NAME": name,
                "GIT_AUTHOR_EMAIL": email,
                "GIT_COMMITTER_NAME": name,
                "GIT_COMMITTER_EMAIL": email,
            }
        )
        if extra:
            env.update(extra)
        return env

    # -- reads -------------------------------------------------------------

    def toplevel(self) -> Path:
        return Path(self.run("rev-parse", "--show-toplevel"))

    def head(self) -> str:
        return self.run("rev-parse", "HEAD")

    def has_commits(self) -> bool:
        try:
            self.run("rev-parse", "--verify", "HEAD")
        except GitError:
            return False
        return True

    def is_dirty(self, pathspec: str | None = None) -> bool:
        args = ["status", "--porcelain"]
        if pathspec:
            args += ["--", pathspec]
        return bool(self.run(*args))

    def cat_blob(self, ref: str, path: str) -> bytes:
        return self.run_bytes("cat-file", "blob", f"{ref}:{path}")

    def list_files(self, ref: str, prefix: str = "") -> list[str]:
        args = ["ls-tree", "-r", "--name-only", "-z", ref]
        if prefix:
            args += ["--", prefix]
        out = self.run_bytes(*args).decode()
        return [name for name in out.split("\0") if name]

    def file_mode(self, ref: str, path: str) -> str:
        """Mode of an existing blob, so applying a patch cannot silently unset +x."""
        out = self.run("ls-tree", ref, "--", path)
        return out.split(" ", 1)[0] if out else _DEFAULT_MODE

    # -- writes ------------------------------------------------------------

    def commit_all(self, message: str) -> str:
        self.run("add", "-A")
        self.run("commit", "-q", "--allow-empty", "-m", message)
        return self.head()

    def commit_changes(self, ref: str, changes: Mapping[str, bytes], message: str) -> str:
        """Commit `changes` on top of `ref` without checking anything out.

        Returns the new commit sha. `ref` may be any commit-ish; the result is a
        real commit with `ref` as its only parent.
        """
        if not changes:
            raise ValueError("commit_changes needs at least one path")
        with tempfile.TemporaryDirectory(prefix="harnessgrad-index-") as tmp:
            env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
            self.run_bytes("read-tree", ref, env_extra=env)
            for path, content in sorted(changes.items()):
                blob = self.run("hash-object", "-w", "--stdin", stdin=content)
                mode = self.file_mode(ref, path)
                self.run_bytes(
                    "update-index",
                    "--add",
                    "--cacheinfo",
                    f"{mode},{blob},{path}",
                    env_extra=env,
                )
            tree = self.run_bytes("write-tree", env_extra=env).decode().strip()
        sha = self.run("commit-tree", tree, "-p", ref, "-m", message)
        self.run("update-ref", f"{CANDIDATE_REF_PREFIX}/{sha[:12]}", sha)
        return sha

    # -- worktrees ---------------------------------------------------------

    def add_worktree(self, dest: Path, ref: str) -> Path:
        self.run("worktree", "add", "--detach", "-q", str(dest), ref)
        return dest

    def remove_worktree(self, dest: Path) -> None:
        self.run("worktree", "remove", "--force", str(dest))
