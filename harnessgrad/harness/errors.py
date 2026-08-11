"""Failure modes of the harness layer, kept in one place so callers can catch broadly."""

from __future__ import annotations


class HarnessError(Exception):
    """Base for everything this package raises."""


class GitError(HarnessError):
    """A git subprocess exited non-zero."""

    def __init__(self, args: list[str], returncode: int, stderr: str) -> None:
        super().__init__(f"git {' '.join(args)} exited {returncode}: {stderr.strip()}")
        self.args_list = args
        self.returncode = returncode
        self.stderr = stderr


class ManifestError(HarnessError):
    """The manifest file is missing, unparseable, or says something impossible."""


class LayoutError(HarnessError):
    """The directory tree does not match the documented layout."""


class ImmutabilityError(HarnessError):
    """Something reached for a path the harness is not allowed to own or change."""


class ContractError(HarnessError):
    """A patch would produce text the component's contract forbids."""


class PatchError(HarnessError):
    """A delta op did not apply cleanly."""


class DirtyWorktreeError(HarnessError):
    """The working tree has uncommitted changes, so a commit sha would misdescribe it."""


class UnknownComponentError(HarnessError, KeyError):
    """No such component id. Also a KeyError, because `read` is dict-shaped."""

    def __init__(self, cid: str) -> None:
        super().__init__(cid)
        self.cid = cid

    def __str__(self) -> str:
        return f"unknown component {self.cid!r}"
