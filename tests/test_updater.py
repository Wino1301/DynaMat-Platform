"""Tests for the launch-time code update (``dynamat.updater`` + ``dynamat.__main__``).

Every test runs real git on throwaway repositories: ``online`` stands for
GitHub, ``publisher`` pushes to it, and ``user`` is the ``--depth 1`` clone
the README tells users to make.

Validates that:
- a clone that is only behind is fast-forwarded, also from a shallow clone,
  keeping local edits to files the update does not touch
- nothing changes, and the notice says why, for: edits to an incoming file,
  an untracked file in the way, local commits (with and without newer ones
  online), another branch, a running session, a package the environment
  lacks, an unreachable remote, a remote that accepts and never answers
- an install that fails halfway leaves the files as they were (Windows,
  where an open file blocks git)
- the opt-outs work: ``DYNAMAT_NO_UPDATE``, ``auto_update: false``, and any
  argument that is not a plain GUI launch
- a folder that is not a git checkout is left alone
- ``python -m dynamat`` runs the *new* code in the launch that installs it,
  records the new commit on its runs,
  and an update that breaks the app is repaired by the next launch
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

import dynamat
from dynamat import updater
from dynamat.config import Config

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

_PYPROJECT = '[project]\nname = "x"\ndependencies = ["platformdirs>=4.0.0"{}]\n'


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def publish(publisher: Path, files: dict[str, str]) -> str:
    """Commit ``files`` and push them online; return the new commit."""
    for rel, text in files.items():
        path = publisher / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    git(publisher, "add", "-A")
    git(publisher, "commit", "-m", "update")
    git(publisher, "push", "origin", "main")
    return git(publisher, "rev-parse", "HEAD")


@pytest.fixture
def git_env(tmp_path, monkeypatch):
    """Identity and default branch from a throwaway git config."""
    cfg = tmp_path / "gitconfig"
    cfg.write_text(
        "[user]\n\tname = T\n\temail = t@example.com\n"
        "[init]\n\tdefaultBranch = main\n[core]\n\tautocrlf = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("DYNAMAT_NO_UPDATE", raising=False)
    monkeypatch.setattr(Config, "auto_update_setting", classmethod(lambda cls: None))


@pytest.fixture
def repos(tmp_path, git_env):
    """``(publisher, user)`` clones of one online repository."""
    online = tmp_path / "online.git"
    publisher = tmp_path / "publisher"
    user = tmp_path / "user"
    subprocess.run(["git", "init", "--bare", str(online)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(online), str(publisher)], check=True, capture_output=True)
    publish(publisher, {
        ".gitignore": "logs/\n", "pyproject.toml": _PYPROJECT.format(""),
        "a.py": "1\n", "b.py": "1\n", "z.py": "1\n",
    })
    publish(publisher, {"a.py": "2\n"})
    subprocess.run(
        ["git", "clone", "--depth", "1", online.as_uri(), str(user)],
        check=True, capture_output=True,
    )
    return publisher, user


def assert_untouched(user: Path, head: str, result: updater.UpdateResult) -> None:
    assert result.updated is False
    assert git(user, "rev-parse", "HEAD") == head


class TestUpdate:

    def test_up_to_date_says_nothing(self, repos):
        _, user = repos
        assert updater.update_checkout(user) == updater.UpdateResult()

    def test_behind_is_fast_forwarded(self, repos):
        publisher, user = repos
        publish(publisher, {"a.py": "3\n"})
        new = publish(publisher, {"pkg/new.py": "new\n"})
        result = updater.update_checkout(user)
        assert result.updated is True
        assert result.notice.summary == "DynaMat was updated (2 changes)"
        assert result.notice.detail == ""
        assert git(user, "rev-parse", "HEAD") == new
        assert (user / "a.py").read_text() == "3\n"
        assert (user / "pkg/new.py").exists()
        assert updater.update_checkout(user) == updater.UpdateResult()

    def test_unrelated_local_edit_is_kept(self, repos):
        publisher, user = repos
        (user / "b.py").write_text("mine\n")
        publish(publisher, {"a.py": "3\n"})
        assert updater.update_checkout(user).updated is True
        assert (user / "b.py").read_text() == "mine\n"


class TestLeftAlone:

    def test_edit_to_an_incoming_file(self, repos):
        publisher, user = repos
        head = git(user, "rev-parse", "HEAD")
        (user / "a.py").write_text("mine\n")
        publish(publisher, {"a.py": "3\n", "b.py": "3\n"})
        result = updater.update_checkout(user)
        assert_untouched(user, head, result)
        assert "a.py" in result.notice.detail
        assert (user / "a.py").read_text() == "mine\n"
        assert (user / "b.py").read_text() == "1\n"

    def test_untracked_file_in_the_way(self, repos):
        publisher, user = repos
        head = git(user, "rev-parse", "HEAD")
        (user / "new.py").write_text("mine\n")
        publish(publisher, {"new.py": "theirs\n"})
        result = updater.update_checkout(user)
        assert_untouched(user, head, result)
        assert "new.py" in result.notice.detail
        assert (user / "new.py").read_text() == "mine\n"

    def test_unpushed_commits_are_reported(self, repos):
        _, user = repos
        (user / "b.py").write_text("mine\n")
        git(user, "commit", "-am", "local")
        head = git(user, "rev-parse", "HEAD")
        result = updater.update_checkout(user)
        assert_untouched(user, head, result)
        assert result.notice.summary == "1 code commit on this computer not pushed yet"
        assert result.notice.detail == ""

    def test_diverged_is_never_merged(self, repos):
        publisher, user = repos
        (user / "b.py").write_text("mine\n")
        git(user, "commit", "-am", "local")
        head = git(user, "rev-parse", "HEAD")
        publish(publisher, {"a.py": "3\n"})
        publish(publisher, {"a.py": "4\n"})
        result = updater.update_checkout(user)
        assert_untouched(user, head, result)
        assert result.notice.summary == "DynaMat code: 1 to push, 2 to pull"
        assert result.notice.detail

    @pytest.mark.parametrize("checkout", [("-b", "work"), ("--detach",)])
    def test_another_branch_or_a_pinned_release(self, repos, checkout):
        publisher, user = repos
        git(user, "checkout", *checkout)
        head = git(user, "rev-parse", "HEAD")
        publish(publisher, {"a.py": "3\n"})
        result = updater.update_checkout(user)
        assert_untouched(user, head, result)
        assert "not on 'main'" in result.notice.summary

    def test_missing_package_holds_the_update(self, repos):
        publisher, user = repos
        head = git(user, "rev-parse", "HEAD")
        publish(publisher, {
            "pyproject.toml": _PYPROJECT.format(
                ', "no-such-package-xyz>=1", "packaging>=1", '
                '"other-missing; python_version < \'3\'"'
            ),
        })
        result = updater.update_checkout(user)
        assert_untouched(user, head, result)
        assert 'pip install "no-such-package-xyz>=1"' in result.notice.detail
        assert "packaging" not in result.notice.detail
        assert "other-missing" not in result.notice.detail

    def test_satisfied_new_package_does_not(self, repos):
        publisher, user = repos
        publish(publisher, {"pyproject.toml": _PYPROJECT.format(', "packaging>=1"')})
        assert updater.update_checkout(user).updated is True

    def test_unreachable_remote(self, repos, tmp_path):
        _, user = repos
        head = git(user, "rev-parse", "HEAD")
        git(user, "remote", "set-url", "origin", str(tmp_path / "gone.git"))
        result = updater.update_checkout(user)
        assert_untouched(user, head, result)
        assert result.notice == updater.Notice("Could not check for DynaMat updates")

    def test_silent_remote_cannot_hold_the_launch(self, repos, monkeypatch):
        """A server that accepts and never answers costs the timeout, no more."""
        _, user = repos
        monkeypatch.setattr(updater, "_CHECK_TIMEOUT", 2)
        with socket.create_server(("127.0.0.1", 0)) as server:
            port = server.getsockname()[1]
            git(user, "remote", "set-url", "origin", f"http://127.0.0.1:{port}/x.git")
            start = time.monotonic()
            result = updater.update_checkout(user)
            elapsed = time.monotonic() - start
        assert result.notice.summary == "Could not check for DynaMat updates"
        assert 2 <= elapsed < 15

    @pytest.mark.skipif(sys.platform != "win32", reason="an open file blocks git only on Windows")
    def test_half_failed_install_is_undone(self, repos):
        publisher, user = repos
        head = git(user, "rev-parse", "HEAD")
        publish(publisher, {"a.py": "3\n", "c_new.py": "new\n", "z.py": "3\n"})
        with open(user / "z.py"):
            result = updater.update_checkout(user)
        assert_untouched(user, head, result)
        assert result.notice.detail
        assert git(user, "status", "--porcelain") == ""
        assert (user / "a.py").read_text() == "2\n"
        # The point of undoing it: the next launch can install the update.
        assert updater.update_checkout(user).updated is True


class TestSessions:

    _HOLD = (
        "import sys, pathlib; from dynamat import updater;"
        "h = updater.hold_session(pathlib.Path(sys.argv[1]));"
        "print('held', flush=True); sys.stdin.readline()"
    )

    def test_running_session_postpones_the_update(self, repos):
        publisher, user = repos
        head = git(user, "rev-parse", "HEAD")
        publish(publisher, {"a.py": "3\n"})
        other = subprocess.Popen(
            [sys.executable, "-c", self._HOLD, str(user)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        try:
            assert other.stdout.readline().strip() == "held"
            result = updater.update_checkout(user)
            assert_untouched(user, head, result)
            assert "close every DynaMat window" in result.notice.summary
        finally:
            other.kill()  # no clean-up: the mark must die with the process
            other.communicate()
        assert list((user / "logs").glob("session-*.lock"))
        assert updater.update_checkout(user).updated is True
        assert not list((user / "logs").glob("session-*.lock"))

    def test_own_session_does_not_count(self, repos):
        _, user = repos
        with updater.hold_session(user):
            assert updater.other_session_running(user) is False

    def test_no_mark_outside_a_checkout(self, tmp_path):
        assert updater.hold_session(tmp_path) is None
        assert not (tmp_path / "logs").exists()


class TestOptOut:

    @pytest.mark.parametrize("argv, expected", [
        ([], True),
        (["--debug", "--sync"], True),
        (["--no-update"], False),
        (["--debug", "--no-update"], False),
        (["--info"], False),
        (["--nogui"], False),
        (["specimen", "export", "X"], False),
        (["--validate"], False),
    ])
    def test_only_gui_launches_update(self, argv, expected):
        assert updater.is_gui_launch(argv) is expected

    def test_environment(self, repos, monkeypatch):
        publisher, user = repos
        publish(publisher, {"a.py": "3\n"})
        monkeypatch.setenv("DYNAMAT_NO_UPDATE", "1")
        assert updater.update_checkout(user) == updater.UpdateResult()

    @pytest.mark.parametrize("setting, updated", [(False, False), (True, True), (None, True)])
    def test_machine_setting(self, repos, monkeypatch, setting, updated):
        publisher, user = repos
        publish(publisher, {"a.py": "3\n"})
        monkeypatch.setattr(Config, "auto_update_setting", classmethod(lambda cls: setting))
        assert updater.update_checkout(user).updated is updated

    def test_not_a_checkout(self, tmp_path, git_env):
        assert updater.update_checkout(tmp_path) == updater.UpdateResult()


class TestLaunch:
    """``python -m dynamat`` end to end, with a one-line stand-in for the app."""

    _CLI = (
        "from dynamat import __version__, updater\n"
        "def main():\n"
        "    print('app', __version__, updater.launch_notice)\n"
        "    return 0\n"
    )

    @pytest.fixture
    def app(self, repos, tmp_path):
        """``(publisher, launch)`` for a checkout holding the real entry files."""
        publisher, _ = repos
        source = Path(dynamat.__file__).parent
        files = {
            f"src/dynamat/{name}": (source / name).read_text(encoding="utf-8")
            for name in ("__init__.py", "__main__.py", "updater.py")
        }
        files["src/dynamat/__version__.py"] = "__version__ = 'old'\n"
        files["src/dynamat/cli.py"] = self._CLI
        publish(publisher, files)
        user = tmp_path / "app"
        subprocess.run(
            ["git", "clone", "--depth", "1", (tmp_path / "online.git").as_uri(), str(user)],
            check=True, capture_output=True,
        )
        env = {**os.environ, "PYTHONPATH": str(user / "src")}

        def launch(*args: str) -> subprocess.CompletedProcess:
            return subprocess.run(
                [sys.executable, "-m", "dynamat", *args],
                capture_output=True, text=True, env=env, cwd=tmp_path,
            )

        return publisher, launch

    def test_the_updating_launch_runs_the_new_code(self, app):
        publisher, launch = app
        assert "app old None" in launch().stdout
        # Not the length of 'old': Python reuses the compiled file of a source
        # with the same size and modification second, and these launches can
        # fall within one second.  Real updates are never that close.
        publish(publisher, {"src/dynamat/__version__.py": "__version__ = 'newer'\n"})
        assert "app old None" in launch("--no-update").stdout
        out = launch().stdout
        assert "app newer" in out
        assert "DynaMat was updated (1 change)" in out

    def test_runs_record_the_commit_just_installed(self, app):
        # The updater reads ``config`` (for the machine setting) before it
        # updates, so the old version has been read once by then.
        publisher, launch = app
        source = Path(dynamat.__file__).parent
        publish(publisher, {
            "src/dynamat/__version__.py": "__version__ = '0.1.0'\n",
            "src/dynamat/code_version.py":
                (source / "code_version.py").read_text(encoding="utf-8"),
            "src/dynamat/config.py": (
                "from pathlib import Path\n"
                "from .code_version import read_code_state\n"
                "class Config:\n"
                "    CODE = read_code_state(Path(__file__).parents[2])\n"
                "    auto_update_setting = staticmethod(lambda: None)\n"
            ),
            "src/dynamat/cli.py": (
                "from dynamat.config import Config\n"
                "def main():\n"
                "    print('stamp', Config.CODE.commit)\n"
                "    return 0\n"
            ),
            ".gitignore": "logs/\n__pycache__/\n",
        })
        launch()
        new = publish(publisher, {"a.py": "3\n"})
        assert f"stamp {new}\n" in launch().stdout

    def test_a_broken_update_is_repaired_by_the_next_launch(self, app):
        publisher, launch = app
        publish(publisher, {
            "src/dynamat/cli.py": "this is not python\n",
            "src/dynamat/config.py": "neither is this\n",
        })
        assert launch().returncode != 0
        assert launch().returncode != 0  # stays broken until a fix is online
        publish(publisher, {
            "src/dynamat/cli.py": self._CLI, "src/dynamat/config.py": "",
        })
        fixed = launch()
        assert fixed.returncode == 0, fixed.stderr
        assert "app old" in fixed.stdout

    def test_an_updater_error_does_not_block_the_launch(self, app):
        publisher, launch = app
        publish(publisher, {"src/dynamat/updater.py": "launch_notice = None\n"})
        assert launch().returncode == 0
        result = launch()
        assert result.returncode == 0
        assert "could not check for updates" in result.stderr
        assert "app old" in result.stdout
