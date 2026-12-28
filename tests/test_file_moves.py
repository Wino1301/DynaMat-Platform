"""
Tests for :mod:`dynamat.file_moves`.

Validates that:
- a rename, a replace and a move that Windows refuses (``PermissionError``)
  are tried again every pause and succeed once the file is free, each retry
  logged at DEBUG;
- a refusal that lasts past the patience is raised as it came, after the
  patience and not before;
- a rename gives up at once when its target appears meanwhile, but not for
  a case-only rename, whose target is its own source;
- a replace overwrites its target, and keeps trying while the target is
  there; a file move copied before its refusal is completed by the next try;
- a folder move gives up at once once its copy exists, so what is left is
  never moved into the copy;
- any other ``OSError`` is raised at once.

No test sleeps: the module's clock is replaced by one that only counts.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

import pytest

from dynamat import file_moves as FM

_PATIENCE = 1.0
_PAUSE = 0.25  # both exact in binary, so the number of tries is exact
_TRIES = 5  # the first try, then one per pause until the patience is spent


class Clock:
    """A ``time`` stand-in whose ``sleep`` moves ``monotonic`` on at once."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch) -> Clock:
    """The module's clock, with a patience of 1 s and a pause of 0.25 s."""
    fake = Clock()
    monkeypatch.setattr(FM, "time", fake)
    monkeypatch.setattr(FM, "_PATIENCE", _PATIENCE)
    monkeypatch.setattr(FM, "_PAUSE", _PAUSE)
    return fake


# The operation each function does, as the attribute a test refuses.
_OPERATIONS = {
    "rename": (FM.rename_when_free, Path, "rename"),
    "replace": (FM.replace_when_free, os, "replace"),
    "move": (FM.move_when_free, shutil, "move"),
}


@pytest.fixture
def refuse(monkeypatch):
    """Refuse the first *times* calls of an operation; returns the list of all calls."""

    def arrange(kind: str, times: int, before=None) -> list:
        _, owner, name = _OPERATIONS[kind]
        real, calls = getattr(owner, name), []

        def refused(*args):
            calls.append(args)
            if len(calls) <= times:
                if before is not None:
                    before(*args)
                raise PermissionError(13, "Access is denied", str(args[0]))
            return real(*args)

        monkeypatch.setattr(owner, name, refused)
        return calls

    return arrange


def _file(path: Path, text: str = "new") -> Path:
    path.write_text(text, encoding="utf-8")
    return path


class TestARefusalIsTriedAgain:
    @pytest.mark.parametrize("kind", _OPERATIONS)
    def test_succeeds_once_the_file_is_free(self, tmp_path, clock, refuse, caplog, kind):
        function = _OPERATIONS[kind][0]
        source, target = _file(tmp_path / "a.ttl"), tmp_path / "b.ttl"
        calls = refuse(kind, times=3)
        with caplog.at_level(logging.DEBUG, logger=FM.__name__):
            function(source, target)
        assert len(calls) == 4 and clock.sleeps == [_PAUSE] * 3
        assert target.read_text(encoding="utf-8") == "new" and not source.exists()
        retries = [r for r in caplog.records if r.name == FM.__name__]
        assert [r.levelno for r in retries] == [logging.DEBUG] * 3
        assert all("in use, trying again" in r.getMessage() for r in retries)

    @pytest.mark.parametrize("kind", _OPERATIONS)
    def test_a_lasting_refusal_is_raised_after_the_patience(self, tmp_path, clock, monkeypatch, kind):
        function, owner, name = _OPERATIONS[kind]
        source, target = _file(tmp_path / "a.ttl"), tmp_path / "b.ttl"
        refusals: list[PermissionError] = []

        def refused(*args):
            refusals.append(PermissionError(13, "Access is denied", str(args[0])))
            raise refusals[-1]

        monkeypatch.setattr(owner, name, refused)
        with pytest.raises(PermissionError) as raised:
            function(source, target)
        assert raised.value is refusals[-1]  # the refusal itself, not a wrapper
        assert len(refusals) == _TRIES and clock.now == _PATIENCE
        assert source.exists() and not target.exists()


class TestRename:
    def test_gives_up_at_once_when_the_target_appears(self, tmp_path, clock, refuse):
        source, target = _file(tmp_path / "a"), tmp_path / "b"
        calls = refuse("rename", times=10, before=lambda path, to: Path(to).mkdir())
        with pytest.raises(PermissionError):
            FM.rename_when_free(source, target)
        assert len(calls) == 1 and clock.sleeps == []
        assert source.read_text(encoding="utf-8") == "new"

    def test_renames_a_folder(self, tmp_path, clock, refuse):
        source, target = tmp_path / "staging", tmp_path / "kept"
        (source / "processed").mkdir(parents=True)
        _file(source / "processed" / "x.csv")
        calls = refuse("rename", times=1)
        FM.rename_when_free(source, target)
        assert len(calls) == 2 and (target / "processed" / "x.csv").is_file() and not source.exists()

    @pytest.mark.skipif(sys.platform != "win32", reason="a case-insensitive file system")
    def test_a_case_only_rename_waits(self, tmp_path, clock, refuse):
        source = _file(tmp_path / "run_a.ttl")
        calls = refuse("rename", times=2)
        FM.rename_when_free(source, tmp_path / "Run_A.ttl")
        assert len(calls) == 3 and [p.name for p in tmp_path.iterdir()] == ["Run_A.ttl"]

    @pytest.mark.skipif(sys.platform != "win32", reason="other systems replace a file on rename")
    def test_never_replaces_an_existing_target(self, tmp_path, clock):
        source, target = _file(tmp_path / "a"), _file(tmp_path / "b", "old")
        with pytest.raises(FileExistsError):
            FM.rename_when_free(source, target)
        assert target.read_text(encoding="utf-8") == "old" and clock.sleeps == []


class TestReplace:
    def test_overwrites_the_target(self, tmp_path, clock):
        source, target = _file(tmp_path / ".a.tmp"), _file(tmp_path / "a", "old")
        FM.replace_when_free(str(source), target)
        assert target.read_text(encoding="utf-8") == "new" and not source.exists()

    def test_keeps_trying_while_the_target_is_there(self, tmp_path, clock, refuse):
        source, target = _file(tmp_path / ".a.tmp"), _file(tmp_path / "a", "old")
        calls = refuse("replace", times=2)
        FM.replace_when_free(source, target)
        assert len(calls) == 3 and target.read_text(encoding="utf-8") == "new"


class TestMove:
    def test_a_file_copied_before_its_refusal_is_moved_by_the_next_try(self, tmp_path, clock, refuse):
        """``shutil.move`` copied the file, then the delete of the source was refused."""
        source, target = _file(tmp_path / "a.csv"), tmp_path / "out" / "a.csv"
        target.parent.mkdir()
        calls = refuse("move", times=1, before=shutil.copy2)
        FM.move_when_free(source, target)
        assert len(calls) == 2 and target.read_text(encoding="utf-8") == "new" and not source.exists()

    def test_into_a_folder(self, tmp_path, clock):
        source, folder = _file(tmp_path / "a.csv"), tmp_path / "out"
        folder.mkdir()
        FM.move_when_free(source, folder)
        assert (folder / "a.csv").is_file() and not source.exists()

    def test_a_folder_gives_up_once_its_copy_exists(self, tmp_path, clock, refuse):
        """A second try would move what is left of the source into the copy."""
        source, target = tmp_path / "bundle", tmp_path / "slot"
        source.mkdir()
        _file(source / "a.k")
        calls = refuse("move", times=10, before=shutil.copytree)
        with pytest.raises(PermissionError):
            FM.move_when_free(source, target)
        assert len(calls) == 1 and clock.sleeps == []
        assert [p.name for p in target.iterdir()] == ["a.k"]


class TestOtherErrors:
    @pytest.mark.parametrize("kind", _OPERATIONS)
    def test_a_missing_source_is_raised_at_once(self, tmp_path, clock, kind):
        with pytest.raises(FileNotFoundError):
            _OPERATIONS[kind][0](tmp_path / "missing", tmp_path / "b")
        assert clock.sleeps == []

    @pytest.mark.parametrize("kind", _OPERATIONS)
    def test_an_oserror_is_raised_at_once(self, tmp_path, clock, monkeypatch, kind):
        function, owner, name = _OPERATIONS[kind]
        calls = []

        def full(*args):
            calls.append(args)
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(owner, name, full)
        with pytest.raises(OSError, match="No space left"):
            function(_file(tmp_path / "a"), tmp_path / "b")
        assert len(calls) == 1 and clock.sleeps == []
