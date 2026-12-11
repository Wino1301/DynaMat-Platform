"""
Launch-time code update for a git checkout of the platform.

Role
----
Most users run DynaMat from a clone (``pip install -e .``) and do not use
git.  At every GUI launch, before the app is imported,
:func:`update_checkout` asks the ``origin`` remote for a newer ``main`` and
fast-forwards to it, so every machine runs the published code.

It only ever fast-forwards.  Local commits, local edits to the incoming
files, another branch, packages this environment lacks, or another running
session all leave the checkout exactly as it was, and the launch goes on
with the installed version plus a notice.  An offline launch only notes that
it could not check.

It is on by default and does nothing outside a git checkout (wheel install,
Zenodo archive).  Off-switches: ``dynamat --set-update off`` (this machine),
``dynamat --no-update`` (one launch), ``DYNAMAT_NO_UPDATE`` (environment).

Only the standard library is imported at module level; see
:mod:`dynamat.__main__` for why.  That is also why this module does not
build on :class:`dynamat.sync.SyncManager`, which serves the *data*
repository.

Related Modules
---------------
- :mod:`dynamat.__main__` -- the only caller; sets :data:`launch_notice`
- :mod:`dynamat.config` -- the per-machine setting (``auto_update``)
- :mod:`dynamat.gui.main_window` -- shows :data:`launch_notice`
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import IO

#: Checkout root when running from a clone (this file is src/dynamat/updater.py).
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

_REMOTE = "origin"
_BRANCH = "main"

# Seconds allowed for asking the remote what its newest commit is; this is
# the longest an unreachable network can delay a launch.
_CHECK_TIMEOUT = 8
# Seconds allowed for downloading an update that is known to exist.
_DOWNLOAD_TIMEOUT = 180

# Return code of a git call that timed out or could not start.
_NO_RESULT = -1

# Arguments that still open the GUI.  Any other argument is a side command,
# which must be quick and must not change the code it runs on.
_GUI_FLAGS = frozenset({
    "--debug", "--sync", "--no-sync", "--allow-power-throttling",
})

_HOW_TO_STOP = "To stop checking for updates: dynamat --set-update off"


@dataclass(frozen=True)
class Notice:
    """
    What the launch has to tell the user about the code version.

    Attributes
    ----------
    summary : str
        One short line for the status bar and the log.
    detail : str
        What to do about it; empty when nothing needs doing.  The GUI opens
        a message box only when this is set.
    """

    summary: str
    detail: str = ""


@dataclass(frozen=True)
class UpdateResult:
    """
    Outcome of :func:`update_checkout`.

    Attributes
    ----------
    updated : bool
        Whether the files on disk changed.
    notice : Notice or None
        What to tell the user, if anything.
    """

    updated: bool = False
    notice: Notice | None = None


#: Set by :func:`dynamat.__main__.main` before the app loads.
launch_notice: Notice | None = None


@dataclass(frozen=True)
class _Git:
    """Outcome of one git call."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        """Whether git exited with 0."""
        return self.returncode == 0

    @property
    def reason(self) -> str:
        """Git's own explanation, shortened for a message box."""
        return (self.stderr.strip() or self.stdout.strip())[-600:]


# ----------------------------------------------------------------------
# Sessions: never replace the code under a running one
# ----------------------------------------------------------------------

def _lock(handle: IO[str]) -> bool:
    """Take the exclusive OS lock on ``handle``; False when another process has it."""
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def hold_session(root: Path = PROJECT_ROOT) -> IO[str] | None:
    """
    Mark this process as a running session of the checkout.

    The mark is an OS lock on ``logs/session-<pid>.lock``, so it vanishes
    with the process however it ends.  The platform imports many modules
    late; replacing the files under a running session (a seed campaign, for
    example) would mix two versions in it.

    Parameters
    ----------
    root : Path, optional
        Checkout root.

    Returns
    -------
    IO or None
        The locked file, to be kept open for the life of the session;
        ``None`` outside a git checkout.
    """
    if not (root / ".git").exists():
        return None
    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)
    handle = open(log_dir / f"session-{os.getpid()}.lock", "w", encoding="utf-8")
    _lock(handle)
    return handle


def other_session_running(root: Path = PROJECT_ROOT) -> bool:
    """Whether another process holds a session of ``root``; clears dead marks."""
    for path in (root / "logs").glob("session-*.lock"):
        if path.name == f"session-{os.getpid()}.lock":
            continue
        try:
            with open(path, "r+", encoding="utf-8") as handle:
                if not _lock(handle):
                    return True
            path.unlink()
        except FileNotFoundError:
            continue  # its session ended and another launch cleared it
        except OSError:
            return True  # cannot tell: leave the code alone
    return False


# ----------------------------------------------------------------------
# Git
# ----------------------------------------------------------------------

def _kill_tree(proc: subprocess.Popen) -> None:
    """Kill git and the transport helpers it started."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW, check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def _git(root: Path, *args: str, timeout: float | None = None) -> _Git:
    """
    Run ``git -C root args`` without ever prompting.

    Output goes to temporary files, not pipes: a transport helper that
    outlives a killed git keeps a pipe open, and reading it would hang past
    the timeout.
    """
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",     # no login question in the console
        "GCM_INTERACTIVE": "never",     # no login window on Windows
        "GIT_LFS_SKIP_SMUDGE": "1",     # LFS holds test fixtures only
        "LC_ALL": "C",
    }
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(
                ["git", "-C", str(root), *args],
                stdin=subprocess.DEVNULL, stdout=out, stderr=err, env=env,
                start_new_session=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            return _Git(_NO_RESULT, "", str(exc))
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            return _Git(_NO_RESULT, "", f"git {args[0]} timed out")
        out.seek(0)
        err.seek(0)
        return _Git(
            code,
            out.read().decode("utf-8", "replace"),
            err.read().decode("utf-8", "replace"),
        )


def _paths(result: _Git) -> list[str]:
    """Split the output of a ``-z`` git command."""
    return [p for p in result.stdout.split("\0") if p]


def _missing_packages(root: Path, target: str) -> list[str]:
    """
    Requirements that ``target`` adds and this environment does not meet.

    Requirements already listed by the installed version are not judged:
    the app runs with them as they are.
    """
    def requirements(commit: str) -> list[str]:
        shown = _git(root, "show", f"{commit}:pyproject.toml")
        return tomllib.loads(shown.stdout)["project"]["dependencies"]

    current = set(requirements("HEAD"))
    added = [r for r in requirements(target) if r not in current]
    if not added:
        return []

    from packaging.requirements import Requirement  # a matplotlib dependency

    missing = []
    for text in added:
        req = Requirement(text)
        if req.marker is not None and not req.marker.evaluate():
            continue
        try:
            installed = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            missing.append(text)
            continue
        if not req.specifier.contains(installed, prereleases=True):
            missing.append(text)
    return missing


def _install(root: Path, target: str) -> Notice | None:
    """
    Fast-forward the checkout to ``target``.

    Git refuses, changing nothing, when an incoming file has local edits.
    If it fails halfway instead (a file another program holds open), the
    half-written files are put back, because the next launch would
    otherwise take them for the user's edits and never update again.  That
    is done only when the tree had no edits to lose.

    Returns
    -------
    Notice or None
        Why the update was not installed; ``None`` on success.
    """
    added = _paths(_git(
        root, "diff", "--name-only", "--diff-filter=A", "--no-renames", "-z",
        "HEAD", target,
    ))
    in_the_way = [p for p in added if (root / p).exists()]
    status = ("status", "--porcelain", "--untracked-files=no")
    before = _git(root, *status)
    was_clean = before.ok and not before.stdout.strip()

    # No timeout: this step is local, and stopping it halfway does harm.
    merge = _git(root, "merge", "--ff-only", target)
    if merge.ok:
        return None

    if was_clean and not in_the_way and _git(root, *status).stdout.strip():
        _git(root, "reset", "--hard", "HEAD")
        for path in added:
            (root / path).unlink(missing_ok=True)
    return Notice(
        "DynaMat update not installed",
        "A newer version of DynaMat is available, but it could not be "
        "installed. Your files were not changed and the installed version "
        f"keeps working.\n\nGit reported:\n{merge.reason}\n\n"
        f"Folder: {root}",
    )


# ----------------------------------------------------------------------
# Launch
# ----------------------------------------------------------------------

def is_gui_launch(argv: list[str]) -> bool:
    """
    Whether ``argv`` opens the GUI with updating allowed for this launch.

    ``--no-update`` and every side command (``specimen``, ``shpb``,
    ``--info``, ...) give False.
    """
    return all(arg in _GUI_FLAGS for arg in argv)


def _enabled() -> bool:
    """Whether this machine takes updates (the default)."""
    if os.environ.get("DYNAMAT_NO_UPDATE"):
        return False
    try:
        from dynamat.config import Config

        return Config.auto_update_setting() is not False
    except Exception:
        # config itself is broken by the installed version: updating is the
        # way out.
        return True


def _plural(count: int, noun: str) -> str:
    """``1 change`` / ``3 changes``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def update_checkout(root: Path = PROJECT_ROOT) -> UpdateResult:
    """
    Bring a checkout on ``main`` up to date with its remote, if it is safe.

    Parameters
    ----------
    root : Path, optional
        Checkout root.

    Returns
    -------
    UpdateResult
        ``updated`` is True only when the new version is in place.
    """
    if not (root / ".git").exists() or not _enabled():
        return UpdateResult()
    if shutil.which("git") is None:
        return UpdateResult(notice=Notice(
            "DynaMat updates are off: Git not found",
            "DynaMat installs its updates with Git, which was not found on "
            "this computer. Install it from https://git-scm.com and start "
            f"DynaMat again.\n\n{_HOW_TO_STOP}",
        ))

    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if not branch.ok:
        return UpdateResult(notice=Notice(
            "DynaMat updates are off: Git cannot read the program folder",
            f"Git reported:\n{branch.reason}\n\nFolder: {root}\n\n{_HOW_TO_STOP}",
        ))
    if branch.stdout.strip() != _BRANCH:
        # A development branch or a pinned release: a deliberate choice.
        return UpdateResult(notice=Notice(
            f"Not updating: the code is not on '{_BRANCH}'",
        ))

    remote = _git(
        root, "ls-remote", _REMOTE, f"refs/heads/{_BRANCH}", timeout=_CHECK_TIMEOUT,
    )
    if not remote.ok or not remote.stdout.strip():
        # Usually offline.  Said quietly, so a network that always blocks the
        # remote does not leave a machine behind unnoticed.
        return UpdateResult(notice=Notice("Could not check for DynaMat updates"))
    target = remote.stdout.split()[0]

    if not _git(root, "cat-file", "-e", f"{target}^{{commit}}").ok:
        print("Downloading a DynaMat update...", flush=True)
        fetch = _git(root, "fetch", _REMOTE, _BRANCH, timeout=_DOWNLOAD_TIMEOUT)
        if not fetch.ok:
            return UpdateResult(notice=Notice(
                "A DynaMat update could not be downloaded; trying again next launch",
            ))

    counts = _git(root, "rev-list", "--left-right", "--count", f"HEAD...{target}")
    if not counts.ok:
        return UpdateResult(notice=Notice(
            "DynaMat update not installed",
            f"Git reported:\n{counts.reason}\n\nFolder: {root}",
        ))
    ahead, behind = (int(n) for n in counts.stdout.split())

    if behind == 0:
        if ahead == 0:
            return UpdateResult()
        return UpdateResult(notice=Notice(
            f"{_plural(ahead, 'code commit')} on this computer not pushed yet",
        ))
    if ahead:
        return UpdateResult(notice=Notice(
            f"DynaMat code: {ahead} to push, {behind} to pull",
            f"This computer has {_plural(ahead, 'commit')} that were never "
            f"pushed, and {_plural(behind, 'newer commit')} online. DynaMat "
            "does not merge them by itself, so nothing was changed.\n\n"
            f"Merge and push in {root}",
        ))
    if other_session_running(root):
        return UpdateResult(notice=Notice(
            "Update waiting: close every DynaMat window, then start it again",
        ))
    missing = _missing_packages(root, target)
    if missing:
        packages = " ".join(f'"{m}"' for m in missing)
        return UpdateResult(notice=Notice(
            "DynaMat update waiting for new packages",
            "A newer version of DynaMat needs packages this computer does "
            "not have. The installed version keeps working. To get the "
            "update, run this in the terminal you start DynaMat from, then "
            f"start it again:\n\npython -m pip install {packages}",
        ))

    problem = _install(root, target)
    if problem is not None:
        return UpdateResult(notice=problem)
    summary = f"DynaMat was updated ({_plural(behind, 'change')})"
    print(summary, flush=True)
    return UpdateResult(updated=True, notice=Notice(summary))
