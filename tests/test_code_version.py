"""Tests for dynamat.code_version.

Validates that:
- A clean checkout is read as its full commit with no uncommitted edits, and
  a new commit is read as a new one, without anyone raising a number.
- Edited and new files under ``src/dynamat`` count as uncommitted edits;
  notebooks, ignored files and the rest of the repository do not.
- A folder git refuses to trust (another owner, or a drive that records
  none) is still read, and so is a linked worktree.
- Outside a checkout, without a commit, or when git fails or hangs, the
  commit is not known (``None``), and a git failure is logged.
- Reading the commit leaves the git index alone.
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import pytest

from dynamat import code_version as cv


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
    ).stdout.strip()


def commit(repo: Path, files: dict[str, str]) -> str:
    """Commit ``files``; return the new commit id."""
    for rel, text in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "change")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A repository laid out like the platform, with one commit."""
    cfg = tmp_path / "gitconfig"
    cfg.write_text(
        "[user]\n\tname = T\n\temail = t@example.com\n[core]\n\tautocrlf = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root = tmp_path / "with a space"
    subprocess.run(["git", "init", str(root)], check=True, capture_output=True)
    commit(root, {
        "src/dynamat/a.py": "1\n", "notebooks/n.ipynb": "{}\n",
        ".gitignore": "__pycache__/\n",
    })
    return root


class TestCommit:

    def test_full_commit_of_a_clean_checkout(self, checkout):
        head = git(checkout, "rev-parse", "HEAD")
        state = cv.read_code_state(checkout)
        assert state == cv.CodeState(commit=head, uncommitted=False)
        assert len(state.commit) == 40
        assert state.short == head[:8]

    def test_a_new_commit_is_read_as_new(self, checkout):
        before = cv.read_code_state(checkout)
        head = commit(checkout, {"src/dynamat/a.py": "2\n"})
        assert cv.read_code_state(checkout).commit == head != before.commit

    def test_linked_worktree(self, checkout, tmp_path):
        # A worktree holds a .git file, not a folder.
        other = tmp_path / "worktree"
        git(checkout, "worktree", "add", "-b", "side", str(other))
        head = commit(other, {"src/dynamat/a.py": "side\n"})
        assert cv.read_code_state(other).commit == head
        assert cv.read_code_state(checkout).commit != head

    def test_a_folder_git_does_not_trust(self, checkout, monkeypatch):
        # Git's own switch for "someone else owns this folder", the answer it
        # also gives on an exFAT drive.
        monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
        refused = subprocess.run(
            ["git", "-C", str(checkout), "status"], capture_output=True, text=True,
        )
        assert "dubious ownership" in refused.stderr
        assert cv.read_code_state(checkout) is not None


class TestUncommittedEdits:

    @pytest.mark.parametrize("rel, edited", [
        ("src/dynamat/a.py", True),
        ("src/dynamat/new_module.py", True),
        ("src/dynamat/new_package/b.py", True),
        ("src/dynamat/__pycache__/a.pyc", False),
        ("notebooks/n.ipynb", False),
        ("scratch.txt", False),
    ])
    def test_only_the_programs_files_count(self, checkout, rel, edited):
        path = checkout / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("edited\n")
        assert cv.read_code_state(checkout).uncommitted is edited

    def test_staged_and_deleted_files_count(self, checkout):
        (checkout / "src/dynamat/a.py").unlink()
        assert cv.read_code_state(checkout).uncommitted
        git(checkout, "add", "-A")
        assert cv.read_code_state(checkout).uncommitted

    def test_committing_the_edit_clears_it(self, checkout):
        (checkout / "src/dynamat/a.py").write_text("edited\n")
        assert cv.read_code_state(checkout).uncommitted
        commit(checkout, {})
        assert not cv.read_code_state(checkout).uncommitted

    def test_reading_leaves_the_index_alone(self, checkout):
        # Same text under another time: a plain `git status` would lock and
        # rewrite the index, in the way of a git command running beside it.
        os.utime(checkout / "src/dynamat/a.py", (1_000_000_000, 1_000_000_000))
        index = (checkout / ".git/index").read_bytes()
        assert not cv.read_code_state(checkout).uncommitted
        assert (checkout / ".git/index").read_bytes() == index


class TestNotKnown:

    def test_installed_inside_another_repository(self, checkout, caplog):
        # site-packages of an environment kept inside some project folder
        inside = checkout / "env/Lib"
        inside.mkdir(parents=True)
        with caplog.at_level(logging.WARNING):
            assert cv.read_code_state(inside) is None
        assert caplog.records == []

    def test_repository_without_a_commit(self, tmp_path, checkout):
        empty = tmp_path / "empty"
        subprocess.run(["git", "init", str(empty)], check=True, capture_output=True)
        assert cv.read_code_state(empty) is None

    def test_git_cannot_read_the_checkout(self, tmp_path, caplog):
        (tmp_path / ".git").write_text("gitdir: nowhere\n")
        with caplog.at_level(logging.WARNING, logger=cv.__name__):
            assert cv.read_code_state(tmp_path) is None
        (record,) = caplog.records
        assert "fatal: " in record.getMessage()  # git's own reason

    @pytest.mark.parametrize("error", [
        FileNotFoundError("git"), subprocess.TimeoutExpired("git", 10),
    ])
    def test_git_missing_or_hanging(self, checkout, monkeypatch, caplog, error):
        def run(*_args, **_kwargs):
            raise error
        monkeypatch.setattr(cv.subprocess, "run", run)
        with caplog.at_level(logging.WARNING, logger=cv.__name__):
            assert cv.read_code_state(checkout) is None
        assert len(caplog.records) == 1
