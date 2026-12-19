"""
Headless git orchestration for the syncable user-data tree.

Role
----
:class:`SyncManager` wraps the handful of git operations the application
performs against the Gitea-hosted ``dynamat-data`` repository so that the
GUI can keep data in sync without ever exposing git to the user (roadmap
Track 0, "SyncManager (in-app)").  It is deliberately **Qt-free and
fail-soft**: every public method returns a structured :class:`SyncReport`
or :class:`SyncStatus` and never raises on a git, network, or environment
failure — a stalled hub or a missing ``git`` binary degrades to an
``ok=False`` report the caller can surface as a passive indicator rather
than an exception that interrupts lab work.

The repository root is :attr:`Config.USER_DATA_DIR` (the syncable data
tree).  The export-controlled :attr:`Config.RESTRICTED_DATA_DIR` is a
sibling *outside* this tree and is therefore structurally invisible to
every git command here — the sync boundary is the filesystem boundary
(see :mod:`dynamat.config`).

Credential and TLS configuration (the self-signed hub cert, the push
token) live in the machine's ambient git config, established once during
workstation setup (``tools/gitea/README.md``).  This class
shells out to ``git`` and inherits that configuration; it never handles
secrets itself.

Notes
-----
This is the git-orchestration core only.  The opportunistic specimen-ID
confirmation (push-as-atomic-counter) and the sync-time collision
reconciliation dialog described in the roadmap are downstream consumers
that build on :meth:`SyncManager.pull` / :meth:`SyncManager.sync_out`;
they are not implemented here.

Ontology Terms
--------------
None directly.  Operates on specimen *bundle* paths
(``specimens/<DYNML-...>/``) by filename convention, not by ontology
query.

Related Modules
---------------
- :mod:`dynamat.sync.reconcile` — the collision reconciliation this
  module's pull/push cycle feeds
- :mod:`dynamat.config` — ``USER_DATA_DIR`` (the repo root) and the
  restricted sibling outside it
- :mod:`dynamat.gui.sync_ui` — the passive indicator that surfaces a
  failed report rather than raising
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..config import Config

logger = logging.getLogger(__name__)

# Default subprocess timeouts (seconds).  Local inspection commands are
# fast; network operations (pull/push) can move LFS blobs and are given a
# generous ceiling so a normal incremental sync never trips it while a
# genuinely hung connection still eventually returns control.
_LOCAL_TIMEOUT = 30
_NETWORK_TIMEOUT = 600

#: Grace given to a timed-out git tree to die between SIGTERM and
#: SIGKILL, and to be reaped afterwards.
_TERM_GRACE = 5

#: Concurrent git-lfs transfers to configure on the repo.  git-lfs
#: defaults to 8, which suits a few large blobs; this tree is the
#: opposite shape — a calibration run is a couple of dozen objects
#: averaging ~140 KB, so a sync is bound by per-object HTTP round trips
#: rather than bandwidth, and concurrency is the only real lever.
_LFS_CONCURRENT_TRANSFERS = 32

# Return code used when the git binary cannot be launched at all
# (missing executable, OS error) — distinct from any code git itself
# emits, so callers can tell "git absent" from "git ran and failed".
_NO_GIT_RC = 127

# A past folder time (2001-09-09) for the untracked-cache probe: far enough
# back that any change of the folder's time shows at once.
_PROBE_MTIME = 1_000_000_000

# Report messages shared by the push and reconcile paths.
_MSG_HUB_UNREACHABLE = "Could not reach the data hub; changes are saved locally."
_MSG_REBASE_REFUSED = (
    "Saved locally, not sent: the hub has newer changes and this data "
    "folder has uncommitted ones. Restart the app to send them."
)

# Specimen bundles live at ``specimens/<ID>/<ID>_specimen.ttl``; a newly
# added file matching this suffix marks a newly synced specimen.
_SPECIMEN_SUFFIX = "_specimen.ttl"
_SPECIMENS_DIRNAME = "specimens"


def _signal_group(proc: "subprocess.Popen", sig: int) -> bool:
    """
    Send ``sig`` to ``proc``'s whole process group.

    Falls back to signalling the direct child where process groups are
    unavailable (Windows).  Returns ``False`` when there is nothing left
    alive to signal, so callers can stop escalating.
    """
    try:
        os.killpg(os.getpgid(proc.pid), sig)
        return True
    except ProcessLookupError:
        return False
    except (AttributeError, OSError):
        try:
            proc.send_signal(sig)
            return True
        except (ProcessLookupError, ValueError, OSError):
            return False


def _terminate_group(proc: "subprocess.Popen") -> None:
    """
    Tear down a timed-out git and everything it spawned.

    SIGTERM first, so git-lfs can drop the partial blob it was streaming
    rather than leaving it in ``.git/lfs/tmp``; SIGKILL for whatever
    ignores it.  Always reaps, so a killed git never lingers as a
    zombie.  Never raises — this runs on an already-failing path.
    """
    # SIGKILL is POSIX-only; on Windows there is nothing harder than
    # SIGTERM to escalate to, so the second pass is a no-op retry.
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    for sig in (signal.SIGTERM, sigkill):
        if not _signal_group(proc, sig):
            break
        try:
            proc.communicate(timeout=_TERM_GRACE)
            return
        except subprocess.TimeoutExpired:
            continue  # escalate
        except (ValueError, OSError):
            return
    try:
        proc.communicate(timeout=_TERM_GRACE)
    except (subprocess.TimeoutExpired, ValueError, OSError):
        pass


@dataclass(frozen=True)
class _CmdResult:
    """Outcome of one ``git`` invocation (internal)."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.returncode == 0


@dataclass(frozen=True)
class SyncStatus:
    """
    Snapshot of the local repository's sync posture.

    Cheap to compute (local git commands only, no network).  ``ahead`` /
    ``behind`` are measured against the configured upstream and may be
    stale relative to the hub until a fetch/pull runs.

    Attributes
    ----------
    git_available, lfs_available : bool
        Whether the ``git`` binary and the ``git-lfs`` extension are
        installed and runnable.
    is_repo : bool
        Whether :attr:`repo_dir` is inside a git working tree.
    has_remote : bool
        Whether at least one remote is configured.
    branch : str | None
        Current branch name, or ``None`` if not on a branch / not a repo.
    ahead, behind : int
        Commits the local branch is ahead of / behind its upstream
        (``0`` when there is no upstream).
    """

    git_available: bool
    lfs_available: bool
    is_repo: bool
    has_remote: bool
    branch: str | None = None
    ahead: int = 0
    behind: int = 0

    @property
    def ready(self) -> bool:
        """True when a sync could actually run (git + repo + a remote)."""
        return self.git_available and self.is_repo and self.has_remote


@dataclass(frozen=True)
class SyncReport:
    """
    Result of a sync action, shaped for both UI display and logging.

    Attributes
    ----------
    action : str
        Which operation produced this report (``"pull"``, ``"commit"``,
        ``"push"``, ``"sync_out"``).
    ok : bool
        Whether the operation completed as intended.  Fail-soft: a
        ``False`` value is the normal way an offline hub or a rejected
        fast-forward is reported — not an exception.
    message : str
        Human-readable one-liner suitable for a status bar or dialog.
    new_specimens : tuple[str, ...]
        Specimen IDs newly arrived in the working tree as a result of a
        pull (empty for non-pull actions or when nothing new arrived).
    contributors : tuple[tuple[str, int], ...]
        ``(author, commit_count)`` pairs for the commits integrated by a
        pull, sorted by count descending — the "from X" in the launch
        report.
    committed, pushed : bool
        Whether a commit was actually created / a push actually reached
        the remote.
    conflict : bool
        Whether the operation could not complete because local and remote
        history diverged (a non-fast-forward or rebase conflict) — the
        trigger for the reconciliation path.
    detail : str
        Raw git stderr (truncated) retained for logs / debugging; not for
        end-user display.
    """

    action: str
    ok: bool
    message: str
    new_specimens: tuple[str, ...] = ()
    contributors: tuple[tuple[str, int], ...] = ()
    committed: bool = False
    pushed: bool = False
    conflict: bool = False
    detail: str = ""

    @property
    def new_specimen_count(self) -> int:
        """How many specimen bundles this sync brought in."""
        return len(self.new_specimens)


class SyncManager:
    """
    Run pull / commit / push against the syncable data tree, fail-soft.

    Parameters
    ----------
    repo_dir : Path | None, optional
        Git working-tree root.  Defaults to :attr:`Config.USER_DATA_DIR`
        (the syncable data tree).  Injectable for testing.
    remote : str, optional
        Remote name to sync against (default ``"origin"``).
    branch : str, optional
        Branch to track (default ``"main"``).
    network_timeout : int, optional
        Seconds to allow each network git operation (pull/push) before
        giving up.  Defaults to :data:`_NETWORK_TIMEOUT` (generous, for
        CLI/headless bulk transfers); the GUI passes a shorter value so a
        hung hub cannot freeze launch/exit indefinitely.

    Notes
    -----
    The instance resolves the ``git`` executable once at construction via
    :func:`shutil.which`; if git is absent, every method still returns a
    structured report rather than raising.
    """

    def __init__(
        self,
        repo_dir: Path | None = None,
        *,
        remote: str = "origin",
        branch: str = "main",
        network_timeout: int = _NETWORK_TIMEOUT,
    ) -> None:
        self.repo_dir = Path(repo_dir) if repo_dir is not None else Config.USER_DATA_DIR
        self.remote = remote
        self.branch = branch
        self.network_timeout = network_timeout
        self._git = shutil.which("git")

    # -- low-level -----------------------------------------------------

    def _run(self, *args: str, timeout: int = _LOCAL_TIMEOUT) -> _CmdResult:
        """
        Invoke ``git -C <repo_dir> <args>``, capturing output.

        Never raises: a missing binary, OS error, or timeout collapses to
        a :class:`_CmdResult` with returncode :data:`_NO_GIT_RC` and the
        error text in ``stderr``.

        A timeout tears down the whole process group, not just the git
        process itself — see :func:`_terminate_group` for why that
        matters for ``push``.
        """
        if self._git is None:
            return _CmdResult(_NO_GIT_RC, "", "git executable not found on PATH")
        cmd = [self._git, "-C", str(self.repo_dir), *args]
        try:
            # Own process group, so a timeout can take down the whole
            # tree.  ``git push`` spawns ``git-lfs pre-push`` and
            # ``git-remote-https``; killing only the direct child leaves
            # those uploading, reparented to init, where they contend
            # with the next attempt for the same LFS objects and make
            # every retry slower than the last.
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            logger.warning("git could not be launched: %s", exc)
            return _CmdResult(_NO_GIT_RC, "", str(exc))
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _terminate_group(proc)
            logger.warning("git timed out after %ss: %s", timeout, " ".join(args[:2]))
            return _CmdResult(_NO_GIT_RC, "", f"git timed out after {timeout}s")
        return _CmdResult(proc.returncode, stdout, stderr)

    def _head(self) -> str | None:
        """Current HEAD commit SHA, or None if unavailable."""
        res = self._run("rev-parse", "HEAD")
        return res.stdout.strip() if res.ok else None

    # -- status --------------------------------------------------------

    def status(self) -> SyncStatus:
        """
        Compute a local-only snapshot of sync posture.

        Returns
        -------
        SyncStatus
            See the dataclass.  Performs no network access, so
            ``ahead`` / ``behind`` reflect the last fetch.
        """
        git_available = self._git is not None
        if not git_available:
            return SyncStatus(False, False, False, False)

        lfs_available = self._run("lfs", "version").ok
        is_repo = self._run("rev-parse", "--is-inside-work-tree").stdout.strip() == "true"
        if not is_repo:
            return SyncStatus(True, lfs_available, False, False)

        has_remote = bool(self._run("remote").stdout.strip())
        branch_res = self._run("rev-parse", "--abbrev-ref", "HEAD")
        branch = branch_res.stdout.strip() if branch_res.ok else None

        ahead = behind = 0
        counts = self._run("rev-list", "--left-right", "--count", "HEAD...@{u}")
        if counts.ok:
            parts = counts.stdout.split()
            if len(parts) == 2:
                ahead, behind = int(parts[0]), int(parts[1])

        return SyncStatus(
            git_available=True,
            lfs_available=lfs_available,
            is_repo=True,
            has_remote=has_remote,
            branch=branch,
            ahead=ahead,
            behind=behind,
        )

    def is_dirty(self) -> bool:
        """
        Whether the working tree has uncommitted changes.

        Cheap, local-only.  Used by the GUI to decide whether an exit
        sync is worth running (a clean tree with nothing ahead needs no
        push).  Returns ``False`` when the directory is not a git repo.
        """
        res = self._run("status", "--porcelain")
        return bool(res.ok and res.stdout.strip())

    def _fsmonitor_daemon_ok(self) -> bool:
        """
        Whether git's builtin fsmonitor daemon can watch this repo.

        On Windows the builtin daemon only runs on NTFS/ReFS volumes; on
        others (e.g. exFAT) it dies on every spawn, and each ``git
        status`` waits out the doomed spawn before falling back to a
        full working-tree scan — ~40 s on the data repo, past the sync
        manager's local timeout.  Reuses a daemon that is already
        watching, otherwise tries to start one.
        """
        if self._run("fsmonitor--daemon", "status").ok:
            return True
        return self._run("fsmonitor--daemon", "start").ok

    def _untracked_cache_ok(self) -> bool:
        """
        Whether git's untracked cache can be trusted on this volume.

        The cache skips every folder whose modification time has not
        changed.  On exFAT a folder keeps its time when a file is added to
        it, so ``git status`` never reports the new file and a saved test
        looks synced when it is not.  Tries it on a throwaway folder
        inside ``.git`` (same volume, never listed by git): the folder is
        dated back, gets a file, and must change its time.  A folder that
        cannot be probed counts as not trusted.
        """
        try:
            with tempfile.TemporaryDirectory(dir=self.repo_dir / ".git") as probe:
                os.utime(probe, (_PROBE_MTIME, _PROBE_MTIME))
                before = os.stat(probe).st_mtime_ns
                (Path(probe) / "new").touch()
                return os.stat(probe).st_mtime_ns != before
        except OSError as exc:
            logger.debug("Untracked-cache probe failed in %s: %s", self.repo_dir, exc)
            return False

    def configure_fast_status(self) -> bool:
        """
        Enable git's filesystem monitor + untracked cache on the repo.

        Without these, ``git status`` (and so :meth:`is_dirty` and the
        pull/push working-tree checks) re-scans the entire tree on every
        call — and the data repo ignores a multi-GB ``processed/`` tree,
        which made a single status take ~11 s.  ``core.fsmonitor`` (git
        >= 2.37) plus ``core.untrackedCache`` cut that to tens of
        milliseconds by tracking changes incrementally.

        ``core.fsmonitor`` is enabled only when the builtin daemon can
        actually watch the repo (see :meth:`_fsmonitor_daemon_ok`); on
        volumes where it cannot, the key is pinned to ``false`` so git
        stops attempting a daemon spawn on every status.  A ``false``
        value is treated as final and never re-probed — delete the key
        (``git config --unset core.fsmonitor``) after moving the repo to
        a supported volume to opt back in.

        ``core.untrackedCache`` follows :meth:`_untracked_cache_ok`, checked
        on every call (about 0.1 s): ``true`` where a folder's time follows
        its contents, ``false`` elsewhere.  A ``true`` left by an earlier
        version on such a volume is corrected, because there it hides new
        files from :meth:`is_dirty` and the exit save skips them.

        Idempotent and local-only, safe to call on every launch.
        Returns ``True`` when the repo is configured (now or already),
        ``False`` when there is no git or the directory is not a repo.

        Notes
        -----
        Repo-local config only; touches no global config and no secrets.
        A clone that predates this call benefits the next time the app
        runs.
        """
        if self._git is None:
            return False
        if self._run("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
            return False
        wanted = "true" if self._untracked_cache_ok() else "false"
        if self._run("config", "--get", "core.untrackedCache").stdout.strip().lower() != wanted:
            if wanted == "false":
                logger.info(
                    "Folder times do not follow new files on %s; pinning "
                    "core.untrackedCache=false", self.repo_dir,
                )
            self._run("config", "core.untrackedCache", wanted)
        fsmonitor = self._run("config", "--get", "core.fsmonitor").stdout.strip().lower()
        if fsmonitor == "false":
            return True
        if self._fsmonitor_daemon_ok():
            if fsmonitor != "true":
                self._run("config", "core.fsmonitor", "true")
        else:
            logger.info(
                "fsmonitor daemon cannot watch %s (unsupported volume?); "
                "pinning core.fsmonitor=false", self.repo_dir,
            )
            self._run("config", "core.fsmonitor", "false")
        return True

    def configure_lfs_transfers(self) -> bool:
        """
        Raise git-lfs transfer concurrency on the repo.

        See :data:`_LFS_CONCURRENT_TRANSFERS` for why: this tree's blobs
        are many and small, so pushes are latency-bound and the stock
        concurrency of 8 leaves most of the wait in round trips.

        Only ever raises the setting — a repo already configured higher
        (by a user who knows their link) is left alone.  Idempotent,
        local-only, safe to call on every launch.

        Returns
        -------
        bool
            ``True`` when the repo is configured (now or already),
            ``False`` when there is no git or the directory is not a
            repo.

        Notes
        -----
        Repo-local config only; touches no global config and no secrets.
        """
        if self._git is None:
            return False
        if self._run("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
            return False
        current = self._run(
            "config", "--get", "lfs.concurrenttransfers",
        ).stdout.strip()
        try:
            if int(current) >= _LFS_CONCURRENT_TRANSFERS:
                return True
        except ValueError:
            pass  # unset or unparseable — write a known-good value
        self._run(
            "config", "lfs.concurrenttransfers", str(_LFS_CONCURRENT_TRANSFERS),
        )
        return True

    # -- pull ----------------------------------------------------------

    @staticmethod
    def _is_divergence(stderr: str) -> bool:
        """
        Whether a failed ``pull --ff-only`` stderr means diverged history.

        Matches on git's divergence *messages*, not loose tokens: a
        ``git pull --ff-only`` that cannot fast-forward emits
        ``"fatal: Not possible to fast-forward, aborting."`` (always) and,
        unless ``advice.diverging`` is off, the
        ``"Diverging branches can't be fast-forwarded"`` hint.

        The phrases are deliberately specific.  An earlier check keyed on
        the bare token ``"diverge"`` matched neither real message (git
        says "Diverging" / "fast-forward", not "diverge") yet silently
        passed its test because the pytest temp path
        (``…/test_divergence_…/``) contained "divergence" and leaked into
        git's ``From <path>`` line — so in production every divergence was
        misclassified as an offline hub.  Anchoring on
        ``"not possible to fast-forward"`` (a phrase that cannot appear in
        a filesystem path) fixes that.
        """
        err = stderr.lower()
        return (
            "non-fast-forward" in err
            or "not possible to fast-forward" in err
            or "diverging branches" in err
        )

    def pull(self) -> SyncReport:
        """
        Fast-forward the local tree from the hub and report what arrived.

        Runs ``git pull --ff-only``; on success, diffs the integrated
        range to extract newly added specimen IDs and per-author commit
        counts for the launch report.  A non-fast-forward (local and
        remote diverged) returns ``ok=False, conflict=True`` rather than
        attempting an automatic merge — divergence is the human-judged
        reconciliation path.

        Returns
        -------
        SyncReport
            ``action="pull"``.  ``new_specimens`` / ``contributors`` are
            populated only when commits were integrated.
        """
        before = self._head()
        pull_res = self._run("pull", "--ff-only", self.remote, self.branch,
                             timeout=self.network_timeout)
        if not pull_res.ok:
            conflict = self._is_divergence(pull_res.stderr)
            msg = ("Local and hub history diverged — reconciliation needed."
                   if conflict else "Could not reach the data hub; working offline.")
            return SyncReport(
                action="pull", ok=False, message=msg,
                conflict=conflict, detail=pull_res.stderr.strip()[:500],
            )

        after = self._head()
        if not before or not after or before == after:
            return SyncReport(action="pull", ok=True, message="Already up to date.")

        new_specimens, contributors = self._summarize_range(before, after)
        if new_specimens:
            who = ", ".join(a for a, _ in contributors) or "the hub"
            msg = f"{len(new_specimens)} new specimen(s) from {who}."
        else:
            msg = "Synced; no new specimens."
        return SyncReport(
            action="pull", ok=True, message=msg,
            new_specimens=new_specimens, contributors=contributors,
        )

    def _summarize_range(
        self, old: str, new: str
    ) -> tuple[tuple[str, ...], tuple[tuple[str, int], ...]]:
        """
        Extract new specimen IDs and author commit counts for ``old..new``.

        Added specimen bundles are detected by the
        ``specimens/<ID>/<ID>_specimen.ttl`` filename convention; authors
        come from ``git log --format=%an``.
        """
        new_specimens: list[str] = []
        diff = self._run("diff", "--name-status", "--diff-filter=A", old, new)
        if diff.ok:
            for line in diff.stdout.splitlines():
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                path = parts[-1]
                sid = self._specimen_id_from_path(path)
                if sid is not None and sid not in new_specimens:
                    new_specimens.append(sid)

        contributors: tuple[tuple[str, int], ...] = ()
        log = self._run("log", "--format=%an", f"{old}..{new}")
        if log.ok:
            counts = Counter(
                name.strip() for name in log.stdout.splitlines() if name.strip()
            )
            contributors = tuple(counts.most_common())

        return tuple(new_specimens), contributors

    @staticmethod
    def _specimen_id_from_path(path: str) -> str | None:
        """
        Return the specimen ID for a ``specimens/<ID>/<ID>_specimen.ttl``
        path, or ``None`` if the path is not a specimen bundle file.

        The ID is the bundle *folder* — the file's immediate parent — and
        that folder must sit under ``specimens/``.  A ``*_specimen.ttl``
        directly inside ``specimens/`` (no ID folder) is rejected.
        """
        if not path.endswith(_SPECIMEN_SUFFIX):
            return None
        parts = Path(path).parts
        if len(parts) < 2:
            return None
        parent = parts[-2]
        ancestors = parts[:-1]
        if _SPECIMENS_DIRNAME not in ancestors or parent == _SPECIMENS_DIRNAME:
            return None
        return parent

    # -- commit / push -------------------------------------------------

    def commit(self, message: str, paths: list[Path | str] | None = None) -> SyncReport:
        """
        Stage and commit local changes.

        Parameters
        ----------
        message : str
            Commit message.
        paths : list[Path | str] | None, optional
            Specific paths to stage.  ``None`` stages every change in the
            working tree (``git add -A``).  A path that was deleted
            stages its removal; a deleted path git never tracked (an
            ignored ``processed/`` file, a record saved and deleted
            before any commit) is skipped.

        Returns
        -------
        SyncReport
            ``action="commit"``.  ``ok=True`` with ``committed=False`` and
            a "nothing to commit" message when there is nothing staged —
            an empty save is not a failure.
        """
        if paths is None:
            add = self._run("add", "-A")
        else:
            known = [str(p) for p in paths if self._stageable(p)]
            if not known:
                return SyncReport(action="commit", ok=True, message="Nothing to commit.")
            add = self._run("add", "--", *known)
        if not add.ok:
            return SyncReport(
                action="commit", ok=False, message="Could not stage changes.",
                detail=add.stderr.strip()[:500],
            )

        if self._run("diff", "--cached", "--quiet").ok:
            return SyncReport(action="commit", ok=True, message="Nothing to commit.")

        commit = self._run("commit", "-m", message)
        if not commit.ok:
            return SyncReport(
                action="commit", ok=False, message="Commit failed.",
                detail=commit.stderr.strip()[:500],
            )
        return SyncReport(
            action="commit", ok=True, committed=True, message="Saved locally.",
        )

    def _stageable(self, path: Path | str) -> bool:
        """
        Whether ``git add -- path`` has something to match.

        One pathspec that matches nothing makes git refuse the whole
        ``add``, so a delete that lists an untracked file among the
        tracked ones would stage none of them.  So would a path outside
        the repository: a run's kept test copies can be in the restricted
        tree, which is never synced.
        """
        if not (self.repo_dir / path).resolve().is_relative_to(self.repo_dir.resolve()):
            return False
        return (self.repo_dir / path).exists() or bool(
            self._run("ls-files", "--", str(path)).stdout.strip()
        )

    def _rebase_onto_hub(self, action: str) -> SyncReport | None:
        """
        Replay the local commits on the hub tip, when the hub has moved.

        Fetches first and rebases only if the hub holds commits this
        clone lacks: ``git rebase`` refuses a working tree with
        uncommitted changes, and those must not keep finished commits
        from publishing when there is nothing to integrate.

        Parameters
        ----------
        action : str
            ``action`` of the report returned on failure.

        Returns
        -------
        SyncReport or None
            ``None`` when the branch is ready to push; otherwise the
            failure: hub unreachable, overlapping edits
            (``conflict=True``, rebase aborted), or a rebase refused
            because of uncommitted changes.
        """
        fetch = self._run("fetch", self.remote, self.branch,
                          timeout=self.network_timeout)
        if not fetch.ok:
            return SyncReport(
                action=action, ok=False, message=_MSG_HUB_UNREACHABLE,
                detail=fetch.stderr.strip()[:500],
            )
        behind = self._run("rev-list", "--count", "HEAD..FETCH_HEAD")
        if behind.ok and behind.stdout.strip() == "0":
            return None

        rebase = self._run("rebase", "FETCH_HEAD", timeout=self.network_timeout)
        if rebase.ok:
            return None
        if "conflict" in rebase.stderr.lower():
            self._run("rebase", "--abort")
            return SyncReport(
                action=action, ok=False, conflict=True,
                message="Hub and local edits overlap — reconciliation needed.",
                detail=rebase.stderr.strip()[:500],
            )
        return SyncReport(
            action=action, ok=False, message=_MSG_REBASE_REFUSED,
            detail=rebase.stderr.strip()[:500],
        )

    def push(self) -> SyncReport:
        """
        Integrate remote work and publish local commits.

        Rebases onto the hub when it has moved (:meth:`_rebase_onto_hub`),
        then runs ``git push``.  Uncommitted changes elsewhere in the tree
        stay as they are, and hold the push back only when there is hub
        work to integrate.  A rebase that hits a conflict returns
        ``ok=False, conflict=True`` after aborting the partial rebase, so
        the working tree is left clean for the reconciliation path.

        Returns
        -------
        SyncReport
            ``action="push"``.
        """
        failure = self._rebase_onto_hub("push")
        if failure is not None:
            return failure

        push = self._run("push", self.remote, self.branch, timeout=self.network_timeout)
        if not push.ok:
            return SyncReport(
                action="push", ok=False, message=_MSG_HUB_UNREACHABLE,
                detail=push.stderr.strip()[:500],
            )
        return SyncReport(action="push", ok=True, pushed=True, message="Synced to hub.")

    def reconcile(self) -> SyncReport:
        """
        Reconcile a diverged branch: rebase local commits onto the hub,
        then publish them.

        The recovery path for the divergence :meth:`pull` reports when
        both sides committed (local is ``ahead`` *and* ``behind``).
        Replays the local commits on top of the hub tip
        (:meth:`_rebase_onto_hub`) — integrating remote work while
        keeping local commits as a linear history — then ``git push`` to
        republish them.

        Divergence with **overlapping edits** (the same file changed on
        both sides) is *not* auto-merged: the rebase is aborted (working
        tree left clean) and the call returns ``conflict=True`` for the
        human-judged path.  The common case — different users touching
        different bundles — rebases cleanly with no human involvement,
        which is what keeps a fork from stalling everyone's pushes.

        Returns
        -------
        SyncReport
            ``action="reconcile"``.  On a clean rebase, ``new_specimens``
            / ``contributors`` describe what arrived and ``pushed``
            reflects whether the republish reached the hub; ``ok`` is
            ``True`` only when both the rebase and the push succeeded.
            A rebase conflict yields ``ok=False, conflict=True``; an
            unreachable hub yields ``ok=False, conflict=False`` (the
            integrated work is retried by the launch push-if-ahead).
        """
        before = self._head()
        failure = self._rebase_onto_hub("reconcile")
        if failure is not None:
            return failure

        after = self._head()
        new_specimens: tuple[str, ...] = ()
        contributors: tuple[tuple[str, int], ...] = ()
        if before and after and before != after:
            new_specimens, contributors = self._summarize_range(before, after)

        push = self._run("push", self.remote, self.branch, timeout=self.network_timeout)
        if not push.ok:
            return SyncReport(
                action="reconcile", ok=False, new_specimens=new_specimens,
                contributors=contributors,
                message="Reconciled with the hub; will publish your changes when it is reachable.",
                detail=push.stderr.strip()[:500],
            )
        return SyncReport(
            action="reconcile", ok=True, pushed=True,
            new_specimens=new_specimens, contributors=contributors,
            message="Reconciled with the hub.",
        )

    def sync_out(
        self, message: str, paths: list[Path | str] | None = None
    ) -> SyncReport:
        """
        Commit local changes then push them — the save/exit path.

        Convenience wrapper combining :meth:`commit` and :meth:`push`.
        If there is nothing to commit, still attempts a push (to publish
        commits made earlier in the session).  Returns the push report on
        a successful or attempted publish, or the commit report if commit
        itself failed.

        Parameters
        ----------
        message : str
            Commit message for any staged changes.
        paths : list[Path | str] | None, optional
            Paths to stage; ``None`` stages everything.

        Returns
        -------
        SyncReport
            ``action="sync_out"``; carries ``committed`` and ``pushed``
            flags reflecting what actually happened.
        """
        commit = self.commit(message, paths)
        if not commit.ok:
            return SyncReport(
                action="sync_out", ok=False, message=commit.message,
                detail=commit.detail,
            )
        push = self.push()
        return SyncReport(
            action="sync_out",
            ok=push.ok,
            message=push.message,
            committed=commit.committed,
            pushed=push.pushed,
            conflict=push.conflict,
            detail=push.detail,
        )
