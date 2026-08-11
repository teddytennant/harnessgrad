from __future__ import annotations

from pathlib import Path

import pytest

from harnessgrad.harness import GitError, GitRepo


def repo_with_a_file(tmp_path: Path) -> tuple[GitRepo, str]:
    repo = GitRepo.init(tmp_path / "r")
    (repo.path / "a.txt").write_text("one\n")
    sha = repo.commit_all("seed")
    return repo, sha


def test_init_then_commit_gives_a_sha(tmp_path: Path) -> None:
    repo, sha = repo_with_a_file(tmp_path)
    assert len(sha) == 40
    assert repo.head() == sha
    assert repo.has_commits()


def test_discover_finds_the_toplevel_from_a_subdir(tmp_path: Path) -> None:
    repo, _ = repo_with_a_file(tmp_path)
    (repo.path / "sub").mkdir()
    (repo.path / "sub" / "b.txt").write_text("two\n")
    repo.commit_all("sub")
    found = GitRepo.discover(repo.path / "sub")
    assert found.toplevel() == repo.path.resolve()


def test_discover_outside_a_repo_raises(tmp_path: Path) -> None:
    with pytest.raises(GitError):
        GitRepo.discover(tmp_path)


def test_commit_changes_never_touches_the_worktree(tmp_path: Path) -> None:
    repo, sha = repo_with_a_file(tmp_path)
    new = repo.commit_changes(sha, {"a.txt": b"two\n"}, "change a")
    assert new != sha
    assert (repo.path / "a.txt").read_text() == "one\n"
    assert repo.head() == sha
    assert repo.cat_blob(new, "a.txt") == b"two\n"
    assert repo.cat_blob(sha, "a.txt") == b"one\n"


def test_a_candidate_commit_gets_a_ref_so_gc_leaves_it_alone(tmp_path: Path) -> None:
    repo, sha = repo_with_a_file(tmp_path)
    new = repo.commit_changes(sha, {"a.txt": b"two\n"}, "change a")
    refs = repo.run("for-each-ref", "--format=%(objectname)", "refs/harnessgrad")
    assert new in refs.split()


def test_commit_changes_can_add_a_file(tmp_path: Path) -> None:
    repo, sha = repo_with_a_file(tmp_path)
    new = repo.commit_changes(sha, {"dir/b.txt": b"new\n"}, "add b")
    assert repo.list_files(new) == ["a.txt", "dir/b.txt"]
    assert repo.list_files(sha) == ["a.txt"]


def test_commit_changes_keeps_the_file_mode(tmp_path: Path) -> None:
    repo, _ = repo_with_a_file(tmp_path)
    script = repo.path / "run.sh"
    script.write_text("echo hi\n")
    script.chmod(0o755)
    sha = repo.commit_all("add script")
    assert repo.file_mode(sha, "run.sh") == "100755"
    new = repo.commit_changes(sha, {"run.sh": b"echo bye\n"}, "edit script")
    assert repo.file_mode(new, "run.sh") == "100755"


def test_commit_changes_needs_something_to_do(tmp_path: Path) -> None:
    repo, sha = repo_with_a_file(tmp_path)
    with pytest.raises(ValueError, match="at least one path"):
        repo.commit_changes(sha, {}, "nothing")


def test_dirty_is_scoped_to_a_pathspec(tmp_path: Path) -> None:
    repo, _ = repo_with_a_file(tmp_path)
    assert not repo.is_dirty()
    (repo.path / "a.txt").write_text("edited\n")
    assert repo.is_dirty()
    assert repo.is_dirty(str(repo.path / "a.txt"))


def test_list_files_can_be_scoped_to_a_prefix(tmp_path: Path) -> None:
    repo, _ = repo_with_a_file(tmp_path)
    (repo.path / "agent").mkdir()
    (repo.path / "agent" / "c.txt").write_text("three\n")
    sha = repo.commit_all("agent")
    assert repo.list_files(sha, "agent") == ["agent/c.txt"]


def test_worktrees_come_and_go(tmp_path: Path) -> None:
    repo, sha = repo_with_a_file(tmp_path)
    new = repo.commit_changes(sha, {"a.txt": b"two\n"}, "change a")
    dest = tmp_path / "wt"
    repo.add_worktree(dest, new)
    assert (dest / "a.txt").read_text() == "two\n"
    repo.remove_worktree(dest)
    assert not dest.exists()


def test_the_library_identity_is_not_the_operators(tmp_path: Path) -> None:
    repo, sha = repo_with_a_file(tmp_path)
    author = repo.run("log", "-1", "--format=%an <%ae>", sha)
    assert author == "harnessgrad <harnessgrad@invalid>"


def test_a_failing_git_call_carries_its_stderr(tmp_path: Path) -> None:
    repo, _ = repo_with_a_file(tmp_path)
    with pytest.raises(GitError) as excinfo:
        repo.cat_blob("HEAD", "nope.txt")
    assert excinfo.value.returncode != 0
    assert "nope.txt" in str(excinfo.value)
