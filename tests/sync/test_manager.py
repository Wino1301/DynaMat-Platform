"""
Unit tests for :class:`dynamat.sync.manager.SyncManager`.

Exercises the headless git-orchestration core against real, throwaway git
repositories: a bare "hub" plus one or more working clones, so pull /
commit / push round-trips and the divergence (conflict) path are tested
against actual git behaviour rather than mocks.  The whole module skips
when ``git`` is not on PATH.

Covers
------
- ``status`` posture (not-a-repo, ready, missing-git degradation)
- ``pull`` fast-forward: new-specimen extraction + contributor counts,
  already-up-to-date, offline, divergence
- ``commit`` (including the empty "nothing to commit" save)
- ``push`` / ``sync_out`` round-trip between two clones
- the conflict path leaves the working tree clean (rebase aborted)
- ``reconcile`` clean rebase (integrate + republish), overlapping-edit
  abort, and offline fail-soft
- ``_is_divergence`` fork-vs-offline classification, incl. the
  regression that a repo path containing "divergence" is not misread
- ``_specimen_id_from_path`` filename-convention parsing
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from dynamat.sync import SyncManager, SyncReport, SyncStatus

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git not available on PATH"
)


# -- helpers ----------------------------------------------------------


def _git(cwd: Path, *args: str) -> str:
    """Run a git command for test setup, asserting success."""
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"git {' '.join(args)} failed:\n{proc.stderr}"
    return proc.stdout


def _configure(clone: Path, name: str, email: str) -> None:
    """Give a clone a committer identity and disable signing.

    Written straight into ``.git/config`` rather than shelled out to
    three ``git config`` calls.  Process spawns dominate this module's
    runtime on Windows (~150 ms each), and every clone needs all three
    settings; appending is one file write.  Later blocks win in git's
    config format, so appending is equivalent to setting them.
    """
    config = clone / ".git" / "config"
    config.write_text(
        config.read_text(encoding="utf-8")
        + f"\n[user]\n\tname = {name}\n\temail = {email}\n"
        + "[commit]\n\tgpgsign = false\n",
        encoding="utf-8",
    )


def _write(clone: Path, rel: str, content: str) -> None:
    path = clone / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _specimen(clone: Path, sid: str, content: str = "# specimen\n") -> str:
    """Create a specimen bundle file and return its relative path."""
    rel = f"specimens/{sid}/{sid}_specimen.ttl"
    _write(clone, rel, content)
    return rel


@pytest.fixture(scope="module")
def _hub_template(tmp_path_factory) -> Path:
    """Build the seeded bare hub once for the whole module.

    Constructing it costs eight git subprocesses (init, clone, commit,
    push and the identity writes on the scratch clone), and every test
    needs a *pristine, writable* hub — so this builds the article once
    and :func:`hub` hands out copies.  At 31 tests that is ~250 process
    spawns removed, which on Windows was most of this module's runtime.

    Never mutated: tests only ever touch their own copy.
    """
    root = tmp_path_factory.mktemp("hub_template")
    hub_path = root / "hub.git"
    subprocess.run(["git", "init", "--bare", "-b", "main", str(hub_path)], check=True,
                   capture_output=True)
    # Seed via a scratch clone so the hub has a main branch to clone from.
    seed = root / "seed"
    subprocess.run(["git", "clone", str(hub_path), str(seed)], check=True,
                   capture_output=True)
    _configure(seed, "Seed", "seed@example.com")
    _write(seed, "README.md", "# data\n")
    _write(seed, "specimens/.gitkeep", "")
    _git(seed, "add", "-A")
    _git(seed, "commit", "-m", "seed")
    _git(seed, "push", "-u", "origin", "main")
    return hub_path


@pytest.fixture
def hub(tmp_path: Path, _hub_template: Path) -> Path:
    """A bare 'hub' repo seeded with one commit on main, returns its path.

    A filesystem copy of the module-scoped template — a git repository is
    just files, so the copy is indistinguishable from a freshly built one
    and costs no subprocesses.
    """
    hub_path = tmp_path / "hub.git"
    shutil.copytree(_hub_template, hub_path)
    return hub_path


@pytest.fixture
def clone_factory(tmp_path: Path, hub: Path):
    """Factory making configured clones of the hub.

    Still a real ``git clone`` so ``origin`` is wired by git itself
    against this test's own hub copy; only the three identity settings
    are written directly (see :func:`_configure`).
    """
    made: list[Path] = []

    def _make(label: str, name: str, email: str) -> Path:
        dest = tmp_path / label
        subprocess.run(["git", "clone", str(hub), str(dest)], check=True,
                       capture_output=True)
        _configure(dest, name, email)
        made.append(dest)
        return dest

    return _make


# -- status -----------------------------------------------------------


class TestStatus:
    def test_not_a_repo(self, tmp_path: Path):
        mgr = SyncManager(tmp_path / "plain")
        (tmp_path / "plain").mkdir()
        status = mgr.status()
        assert isinstance(status, SyncStatus)
        assert status.git_available is True
        assert status.is_repo is False
        assert status.ready is False

    def test_ready_clone(self, clone_factory):
        clone = clone_factory("alice", "Alice", "alice@example.com")
        status = SyncManager(clone).status()
        assert status.is_repo is True
        assert status.has_remote is True
        assert status.branch == "main"
        assert status.ready is True

    def test_is_dirty(self, clone_factory):
        clone = clone_factory("alice", "Alice", "alice@example.com")
        mgr = SyncManager(clone)
        assert mgr.is_dirty() is False
        _specimen(clone, "DYNML-TEST-0009")
        assert mgr.is_dirty() is True

    def test_configure_fast_status(self, clone_factory, monkeypatch):
        # Probe mocked: a real daemon would keep watching tmp_path and
        # the answer depends on the test volume's filesystem anyway.
        monkeypatch.setattr(
            SyncManager, "_fsmonitor_daemon_ok", lambda self: True
        )
        monkeypatch.setattr(
            SyncManager, "_untracked_cache_ok", lambda self: True
        )
        clone = clone_factory("alice", "Alice", "alice@example.com")
        mgr = SyncManager(clone)
        assert mgr.configure_fast_status() is True
        assert _git(clone, "config", "--get", "core.fsmonitor").strip() == "true"
        assert _git(clone, "config", "--get", "core.untrackedCache").strip() == "true"
        # idempotent
        assert mgr.configure_fast_status() is True

    def test_configure_fast_status_unsupported_volume(
        self, clone_factory, monkeypatch
    ):
        """Daemon can't run (e.g. exFAT): fsmonitor pinned to false, sticky.

        A ``false`` value must short-circuit later calls without
        re-probing — the probe on a bad volume costs a doomed daemon
        spawn per call.
        """
        probes = []

        def _probe(self):
            probes.append(1)
            return False

        monkeypatch.setattr(SyncManager, "_fsmonitor_daemon_ok", _probe)
        clone = clone_factory("alice", "Alice", "alice@example.com")
        mgr = SyncManager(clone)
        assert mgr.configure_fast_status() is True
        assert _git(clone, "config", "--get", "core.fsmonitor").strip() == "false"
        assert len(probes) == 1
        # false is final: second call neither re-probes nor re-enables
        assert mgr.configure_fast_status() is True
        assert len(probes) == 1
        assert _git(clone, "config", "--get", "core.fsmonitor").strip() == "false"

    def test_configure_fast_status_heals_stale_true(
        self, clone_factory, monkeypatch
    ):
        """A pre-existing ``true`` on a volume without a working daemon
        is downgraded to ``false`` (heals repos configured before the
        probe existed)."""
        monkeypatch.setattr(
            SyncManager, "_fsmonitor_daemon_ok", lambda self: False
        )
        clone = clone_factory("alice", "Alice", "alice@example.com")
        _git(clone, "config", "core.fsmonitor", "true")
        mgr = SyncManager(clone)
        assert mgr.configure_fast_status() is True
        assert _git(clone, "config", "--get", "core.fsmonitor").strip() == "false"

    def test_untracked_cache_off_where_folder_times_stand_still(
        self, clone_factory, monkeypatch
    ):
        """A new test stays visible where a folder keeps its time (exFAT).

        Reproduces 2026-12-15: the cache, switched on by an earlier launch,
        hid nine saved tests from ``is_dirty``.  The volume is played by
        restoring the folder's time after the save.
        """
        monkeypatch.setattr(
            SyncManager, "_fsmonitor_daemon_ok", lambda self: False
        )
        monkeypatch.setattr(
            SyncManager, "_untracked_cache_ok", lambda self: False
        )
        clone = clone_factory("alice", "Alice", "alice@example.com")
        mgr = SyncManager(clone)
        _git(clone, "config", "core.untrackedCache", "true")
        specimens = clone / "specimens"
        old = 1_000_000_000
        os.utime(specimens, (old, old))
        assert mgr.is_dirty() is False  # fills the cache
        _specimen(clone, "DYNML-TEST-0009")
        os.utime(specimens, (old, old))
        assert mgr.is_dirty() is False  # the defect: the new test is hidden

        assert mgr.configure_fast_status() is True
        assert _git(clone, "config", "--get", "core.untrackedCache").strip() == "false"
        assert mgr.is_dirty() is True

    @pytest.mark.parametrize("follows", [True, False])
    def test_untracked_cache_probe(self, clone_factory, monkeypatch, follows):
        """The probe reads whether a new file moves its folder's time."""
        clone = clone_factory("alice", "Alice", "alice@example.com")
        real_touch = Path.touch

        def _touch(self, *args, **kwargs):
            real_touch(self, *args, **kwargs)
            when = 1_500_000_000 if follows else 1_000_000_000
            os.utime(self.parent, (when, when))

        monkeypatch.setattr(Path, "touch", _touch)
        assert SyncManager(clone)._untracked_cache_ok() is follows
        assert _git(clone, "status", "--porcelain").strip() == ""

    def test_untracked_cache_probe_without_git_dir(self, tmp_path):
        assert SyncManager(tmp_path)._untracked_cache_ok() is False

    def test_configure_fast_status_not_a_repo(self, tmp_path):
        (tmp_path / "plain").mkdir()
        assert SyncManager(tmp_path / "plain").configure_fast_status() is False

    def test_configure_lfs_transfers(self, clone_factory):
        from dynamat.sync.manager import _LFS_CONCURRENT_TRANSFERS

        clone = clone_factory("alice", "Alice", "alice@example.com")
        mgr = SyncManager(clone)
        assert mgr.configure_lfs_transfers() is True
        assert _git(
            clone, "config", "--get", "lfs.concurrenttransfers",
        ).strip() == str(_LFS_CONCURRENT_TRANSFERS)
        # idempotent
        assert mgr.configure_lfs_transfers() is True

    def test_configure_lfs_transfers_never_lowers(self, clone_factory):
        """A repo tuned higher by hand keeps its value."""
        from dynamat.sync.manager import _LFS_CONCURRENT_TRANSFERS

        higher = str(_LFS_CONCURRENT_TRANSFERS + 32)
        clone = clone_factory("alice", "Alice", "alice@example.com")
        _git(clone, "config", "lfs.concurrenttransfers", higher)
        assert SyncManager(clone).configure_lfs_transfers() is True
        assert _git(
            clone, "config", "--get", "lfs.concurrenttransfers",
        ).strip() == higher

    def test_configure_lfs_transfers_raises_stock_default(self, clone_factory):
        """The stock 8 is raised — that is the whole point of the call."""
        from dynamat.sync.manager import _LFS_CONCURRENT_TRANSFERS

        clone = clone_factory("alice", "Alice", "alice@example.com")
        _git(clone, "config", "lfs.concurrenttransfers", "8")
        assert SyncManager(clone).configure_lfs_transfers() is True
        assert _git(
            clone, "config", "--get", "lfs.concurrenttransfers",
        ).strip() == str(_LFS_CONCURRENT_TRANSFERS)

    def test_configure_lfs_transfers_not_a_repo(self, tmp_path):
        (tmp_path / "plain").mkdir()
        assert SyncManager(tmp_path / "plain").configure_lfs_transfers() is False

    def test_missing_git_degrades(self, tmp_path: Path):
        mgr = SyncManager(tmp_path)
        mgr._git = None  # simulate git absent
        status = mgr.status()
        assert status.git_available is False
        assert status.ready is False
        # pull must also degrade, not raise
        report = mgr.pull()
        assert report.ok is False


# -- pull -------------------------------------------------------------


class TestPull:
    def test_already_up_to_date(self, clone_factory):
        clone = clone_factory("alice", "Alice", "alice@example.com")
        report = SyncManager(clone).pull()
        assert report.ok is True
        assert report.new_specimen_count == 0

    def test_sees_new_specimen_and_contributor(self, clone_factory):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")

        _specimen(bob, "DYNML-TEST-0001")
        _git(bob, "add", "-A")
        _git(bob, "commit", "-m", "add specimen 1")
        _git(bob, "push", "origin", "main")

        report = SyncManager(alice).pull()
        assert report.ok is True
        assert report.new_specimens == ("DYNML-TEST-0001",)
        assert ("Bob", 1) in report.contributors
        assert "Bob" in report.message

    def test_offline_is_fail_soft_not_conflict(self, clone_factory, tmp_path):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        # Point origin at a non-existent repo to simulate an unreachable hub.
        _git(alice, "remote", "set-url", "origin", str(tmp_path / "nope.git"))
        report = SyncManager(alice).pull()
        assert report.ok is False
        assert report.conflict is False

    def test_divergence_flags_conflict(self, clone_factory):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")

        # Bob advances the hub on a shared file.
        _write(bob, "shared.txt", "bob\n")
        _git(bob, "add", "-A")
        _git(bob, "commit", "-m", "bob edit")
        _git(bob, "push", "origin", "main")

        # Alice commits a divergent change to the same file, then pulls ff-only.
        _write(alice, "shared.txt", "alice\n")
        _git(alice, "add", "-A")
        _git(alice, "commit", "-m", "alice edit")
        report = SyncManager(alice).pull()
        assert report.ok is False
        assert report.conflict is True


# -- commit -----------------------------------------------------------


class TestCommit:
    def test_nothing_to_commit(self, clone_factory):
        clone = clone_factory("alice", "Alice", "alice@example.com")
        report = SyncManager(clone).commit("noop")
        assert report.ok is True
        assert report.committed is False
        assert "Nothing" in report.message

    def test_commit_specific_paths(self, clone_factory):
        clone = clone_factory("alice", "Alice", "alice@example.com")
        rel = _specimen(clone, "DYNML-TEST-0002")
        _write(clone, "other.txt", "untracked\n")
        report = SyncManager(clone).commit("add one", paths=[rel])
        assert report.ok is True
        assert report.committed is True
        # only the specimen was committed; other.txt remains untracked
        porcelain = _git(clone, "status", "--porcelain")
        assert "other.txt" in porcelain
        assert "specimens/" not in porcelain

    def test_deleted_path_is_committed_beside_an_untracked_one(self, clone_factory):
        """An SHPB test delete lists ignored ``processed/`` files too; git
        refuses a whole ``add`` over one pathspec that matches nothing."""
        clone = clone_factory("alice", "Alice", "alice@example.com")
        rel = _specimen(clone, "DYNML-TEST-0004")
        mgr = SyncManager(clone)
        assert mgr.commit("add").committed is True
        (clone / rel).unlink()

        report = mgr.commit("delete", paths=[clone / rel, clone / "processed" / "gone.csv"])
        assert report.ok is True and report.committed is True
        assert _git(clone, "show", "--name-status", "--format=", "HEAD").split() == ["D", rel]

    def test_only_never_tracked_paths_is_nothing_to_commit(self, clone_factory):
        clone = clone_factory("alice", "Alice", "alice@example.com")
        report = SyncManager(clone).commit("delete", paths=[clone / "gone.ttl"])
        assert report.ok is True
        assert report.committed is False


# -- push / sync_out --------------------------------------------------


class TestPushRoundTrip:
    def test_sync_out_publishes_to_other_clone(self, clone_factory):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")

        _specimen(alice, "DYNML-TEST-0003")
        out = SyncManager(alice).sync_out("alice adds 3")
        assert out.ok is True
        assert out.committed is True
        assert out.pushed is True

        report = SyncManager(bob).pull()
        assert report.ok is True
        assert report.new_specimens == ("DYNML-TEST-0003",)
        assert ("Alice", 1) in report.contributors

    def test_claim_scoped_to_one_specimen_folder(self, clone_factory):
        # Opportunistic ID claim: sync_out(paths=[folder]) commits only that
        # specimen's bundle, leaving other new specimens uncommitted.
        alice = clone_factory("alice", "Alice", "alice@example.com")
        folder_a = alice / "specimens" / "DYNML-A356-0001"
        rel_a = _specimen(alice, "DYNML-A356-0001")
        _specimen(alice, "DYNML-A356-0002")  # a second, NOT part of this claim

        out = SyncManager(alice).sync_out("claim 1", paths=[folder_a])
        assert out.ok is True and out.pushed is True
        # specimen 2 remains uncommitted (only specimen 1 was claimed)
        porcelain = _git(alice, "status", "--porcelain")
        assert "DYNML-A356-0002" in porcelain
        assert "DYNML-A356-0001" not in porcelain

    def test_competing_claim_on_same_id_is_contested(self, clone_factory):
        # Two workstations claim the same ID with different content -> the
        # second sees conflict=True ("ID taken"), the badge's contested state.
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")

        _specimen(alice, "DYNML-A356-0001", content="# alice\n")
        assert SyncManager(alice).sync_out("alice claims 1").pushed is True

        _specimen(bob, "DYNML-A356-0001", content="# bob differs\n")
        report = SyncManager(bob).sync_out("bob claims 1")
        assert report.ok is False
        assert report.conflict is True

    def test_push_conflict_aborts_clean(self, clone_factory):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")

        _write(bob, "shared.txt", "bob\n")
        _git(bob, "add", "-A")
        _git(bob, "commit", "-m", "bob edit")
        _git(bob, "push", "origin", "main")

        _write(alice, "shared.txt", "alice\n")
        _git(alice, "add", "-A")
        _git(alice, "commit", "-m", "alice edit")
        report = SyncManager(alice).push()
        assert report.ok is False
        assert report.conflict is True
        # rebase was aborted: tree clean, Alice's commit intact
        assert _git(alice, "status", "--porcelain").strip() == ""
        assert (alice / "shared.txt").read_text() == "alice\n"

    def test_delete_reaches_the_other_clone(self, clone_factory):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")
        rel = _specimen(alice, "DYNML-TEST-0005")
        assert SyncManager(alice).sync_out("add").pushed is True
        assert SyncManager(bob).pull().ok is True

        (alice / rel).unlink()
        assert SyncManager(alice).sync_out("delete", paths=[alice / rel]).pushed is True
        assert SyncManager(bob).pull().ok is True
        assert not (bob / rel).exists()

    def test_uncommitted_change_does_not_hold_a_push_back(self, clone_factory):
        """Until 2026-12-15 a deleted test left uncommitted kept every
        later save local, reported as an unreachable hub."""
        alice = clone_factory("alice", "Alice", "alice@example.com")
        old = _specimen(alice, "DYNML-TEST-0006")
        assert SyncManager(alice).sync_out("add 6").pushed is True
        (alice / old).unlink()  # deleted, not committed

        new = _specimen(alice, "DYNML-TEST-0007")
        report = SyncManager(alice).sync_out("add 7", paths=[new])
        assert report.ok is True and report.pushed is True
        assert _git(alice, "status", "--porcelain").split() == ["D", old]

    def test_hub_work_plus_uncommitted_change_is_named_not_offline(self, clone_factory):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")
        old = _specimen(alice, "DYNML-TEST-0008")
        assert SyncManager(alice).sync_out("add 8").pushed is True
        assert SyncManager(bob).pull().ok is True
        _specimen(bob, "DYNML-TEST-0009")
        assert SyncManager(bob).sync_out("bob adds 9").pushed is True

        _write(alice, old, "# edited, not committed\n")
        new = _specimen(alice, "DYNML-TEST-0010")
        report = SyncManager(alice).sync_out("add 10", paths=[new])
        assert report.ok is False and report.conflict is False
        assert report.committed is True
        assert "uncommitted" in report.message
        assert (alice / old).read_text() == "# edited, not committed\n"

        # What the exit commit and the next launch then do.
        assert SyncManager(alice).commit("Save data changes").committed is True
        assert SyncManager(alice).reconcile().pushed is True


# -- divergence detection (pure, no git) ------------------------------


class TestDivergenceDetection:
    """``_is_divergence`` classifies fork-vs-offline from git stderr."""

    def test_real_ff_only_divergence_message(self):
        # The actual `git pull --ff-only` failure on a forked branch.
        stderr = (
            "From https://hub/data\n"
            " * branch main -> FETCH_HEAD\n"
            "hint: Diverging branches can't be fast-forwarded, you need to either:\n"
            "fatal: Not possible to fast-forward, aborting."
        )
        assert SyncManager._is_divergence(stderr) is True

    def test_offline_message_is_not_divergence(self):
        stderr = "fatal: unable to access 'https://hub/data': Could not resolve host"
        assert SyncManager._is_divergence(stderr) is False

    def test_not_fooled_by_path_containing_divergence(self):
        # Regression: a path with "divergence" in it leaking into git's
        # "From <path>" line must NOT read as a fork.  The old bare-token
        # "diverge" check matched the pytest tmpdir name, masking that in
        # production (path "D:\\dynamat-data") every fork looked offline.
        stderr = (
            "From C:/tmp/test_divergence_flags_conflict0/hub\n"
            "fatal: could not read from remote repository."
        )
        assert SyncManager._is_divergence(stderr) is False


# -- reconcile --------------------------------------------------------


class TestReconcile:
    def test_clean_rebase_integrates_and_publishes(self, clone_factory):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")

        # Bob adds a specimen and pushes.
        _specimen(bob, "DYNML-TEST-0010")
        _git(bob, "add", "-A")
        _git(bob, "commit", "-m", "bob specimen")
        _git(bob, "push", "origin", "main")

        # Alice commits a DIFFERENT specimen => non-overlapping divergence.
        _specimen(alice, "DYNML-TEST-0011")
        _git(alice, "add", "-A")
        _git(alice, "commit", "-m", "alice specimen")

        report = SyncManager(alice).reconcile()
        assert report.ok is True
        assert report.pushed is True
        # Bob's specimen integrated locally; Alice's preserved.
        assert (alice / "specimens" / "DYNML-TEST-0010"
                / "DYNML-TEST-0010_specimen.ttl").exists()
        assert (alice / "specimens" / "DYNML-TEST-0011"
                / "DYNML-TEST-0011_specimen.ttl").exists()
        assert "DYNML-TEST-0010" in report.new_specimens

    def test_overlapping_conflict_aborts_clean(self, clone_factory):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        bob = clone_factory("bob", "Bob", "bob@example.com")

        _write(bob, "shared.txt", "bob\n")
        _git(bob, "add", "-A")
        _git(bob, "commit", "-m", "bob edit")
        _git(bob, "push", "origin", "main")

        _write(alice, "shared.txt", "alice\n")
        _git(alice, "add", "-A")
        _git(alice, "commit", "-m", "alice edit")

        report = SyncManager(alice).reconcile()
        assert report.ok is False
        assert report.conflict is True
        # Aborted cleanly: tree clean, Alice's commit intact.
        assert _git(alice, "status", "--porcelain").strip() == ""
        assert (alice / "shared.txt").read_text() == "alice\n"

    def test_offline_reconcile_is_fail_soft(self, clone_factory, tmp_path):
        alice = clone_factory("alice", "Alice", "alice@example.com")
        _specimen(alice, "DYNML-TEST-0012")
        _git(alice, "add", "-A")
        _git(alice, "commit", "-m", "local only")
        _git(alice, "remote", "set-url", "origin", str(tmp_path / "nope.git"))

        report = SyncManager(alice).reconcile()
        assert report.ok is False
        assert report.conflict is False


# -- path parsing -----------------------------------------------------


class TestSpecimenIdFromPath:
    @pytest.mark.parametrize(
        "path,expected",
        [
            ("specimens/DYNML-A356-0001/DYNML-A356-0001_specimen.ttl", "DYNML-A356-0001"),
            ("specimens/DYNML-SS316-0044/DYNML-SS316-0044_specimen.ttl", "DYNML-SS316-0044"),
            # backslash form (git always emits forward slashes, but be robust)
            ("specimens/DYNML-X-1/DYNML-X-1_specimen.ttl", "DYNML-X-1"),
        ],
    )
    def test_extracts_id(self, path, expected):
        assert SyncManager._specimen_id_from_path(path) == expected

    @pytest.mark.parametrize(
        "path",
        [
            "specimens/DYNML-A356-0001/DYNML-A356-0001_SHPBTest.ttl",  # not a bundle file
            "calibration/foo/bar_specimen.ttl",                        # wrong top dir
            "README.md",
            "specimens/_specimen.ttl",                                  # no ID segment
        ],
    )
    def test_rejects_non_specimen(self, path):
        assert SyncManager._specimen_id_from_path(path) is None
