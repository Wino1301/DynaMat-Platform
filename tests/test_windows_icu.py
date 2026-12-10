"""Tests for ``dynamat._windows_icu``, the conda-on-Windows ICU fix for PyQt6.

Pip's Qt 6.12+ links ``Qt6Core.dll`` against Windows' ``icuuc.dll``; a
conda environment's ``Library\\bin\\icuuc.dll`` shadows it and every PyQt6
import fails with "DLL load failed ... The specified procedure could not
be found" (reproduced 2026-12-10 on fresh envs from ``environment.yml``).

Validates that:
- ``prefer_system_icu`` does nothing off Windows, when no environment
  folder holds an ``icuuc.dll``, or when Windows has no ICU of its own.
- On Windows with a shadowing ``Library\\bin\\icuuc.dll`` it loads
  ``System32\\icuuc.dll`` and returns True.
- Importing ``dynamat.cli`` or ``dynamat.gui`` in a fresh interpreter
  leaves Windows' ICU as the process's ``icuuc.dll`` (only where this
  environment has the shadowing copy, i.e. a conda env on Windows;
  skipped elsewhere, CI included).
- Importing the package ``dynamat`` alone loads no ICU: the package init
  runs before the launch-time code update and must stay off this path.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from dynamat import _windows_icu
from dynamat._windows_icu import prefer_system_icu

_SYSTEM_ICU = Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "icuuc.dll")
_ENV_SHADOWS = any(
    Path(p, "Library", "bin", "icuuc.dll").exists()
    for p in {sys.prefix, sys.base_prefix}
)


def _fake_prefix(tmp_path: Path, monkeypatch, *, with_icu: bool) -> None:
    """Point ``sys.prefix`` / ``sys.base_prefix`` at a temp env folder."""
    if with_icu:
        lib = tmp_path / "Library" / "bin"
        lib.mkdir(parents=True)
        (lib / "icuuc.dll").write_bytes(b"")
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path))


class TestPreferSystemIcu:

    def test_does_nothing_off_windows(self, tmp_path, monkeypatch):
        _fake_prefix(tmp_path, monkeypatch, with_icu=True)
        monkeypatch.setattr(sys, "platform", "linux")
        assert prefer_system_icu() is False

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL search")
    def test_does_nothing_without_a_shadowing_copy(self, tmp_path, monkeypatch):
        _fake_prefix(tmp_path, monkeypatch, with_icu=False)
        assert prefer_system_icu() is False

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL search")
    def test_does_nothing_when_windows_has_no_icu(self, tmp_path, monkeypatch):
        _fake_prefix(tmp_path / "env", monkeypatch, with_icu=True)
        monkeypatch.setenv("SystemRoot", str(tmp_path / "no-windows"))
        assert prefer_system_icu() is False

    @pytest.mark.skipif(
        sys.platform != "win32" or not _SYSTEM_ICU.exists(),
        reason="needs Windows' own ICU (Windows 10 1903+)",
    )
    def test_loads_windows_icu_when_shadowed(self, tmp_path, monkeypatch):
        _fake_prefix(tmp_path, monkeypatch, with_icu=True)
        assert prefer_system_icu() is True

    def test_icu_name_is_the_one_qt_imports(self):
        # Qt6Core.dll imports the unversioned name; conda's libraries import
        # icuuc79.dll etc., which is why loading this name first is safe.
        assert _windows_icu._ICU_DLL == "icuuc.dll"


def _loaded_icu_after(module: str) -> str:
    """Path of the process's ``icuuc.dll`` after importing *module* fresh ('' if none)."""
    code = (
        f"import ctypes, {module}\n"
        "k = ctypes.WinDLL('kernel32')\n"
        "k.GetModuleHandleW.restype = ctypes.c_void_p\n"
        "h = k.GetModuleHandleW('icuuc.dll')\n"
        "buf = ctypes.create_unicode_buffer(260)\n"
        # A NULL handle would name python.exe itself: not loaded means ''.
        "if h:\n"
        "    k.GetModuleFileNameW(ctypes.c_void_p(h), buf, 260)\n"
        "print(buf.value)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


_CONDA_ON_WINDOWS = pytest.mark.skipif(
    sys.platform != "win32" or not _ENV_SHADOWS or not _SYSTEM_ICU.exists(),
    reason="only a conda env on Windows has the shadowing icuuc.dll",
)


@_CONDA_ON_WINDOWS
@pytest.mark.parametrize("module", ["dynamat.cli", "dynamat.gui"])
def test_importing_the_qt_entry_modules_loads_windows_icu(module):
    """After importing a module that leads to PyQt6, icuuc.dll is Windows' own."""
    assert Path(_loaded_icu_after(module)).resolve() == _SYSTEM_ICU.resolve()


@_CONDA_ON_WINDOWS
def test_the_package_init_stays_off_the_update_path():
    """``import dynamat`` loads no ICU: nothing but the updater runs before an update."""
    assert _loaded_icu_after("dynamat") == ""
