"""Tests for ``dynamat.cli``, the command line behind ``dynamat.__main__``.

``cli`` owns argument parsing and the non-GUI side commands
(``--check-ontology``, ``--validate``, ``--info``, ``--nogui``) for the
``python -m dynamat``
/ ``dynamat`` console script.  The GUI bootstrap lives in
:mod:`dynamat.gui.app`; this module's tests focus on the
non-GUI dispatch + the logging-rotation helper.

Validates that:
- ``setup_logging`` creates the ``logs/`` directory, opens
  ``dynamat.log`` for writing, rotates the previous log to
  ``dynamat.log.prev``, sets root log level to DEBUG when
  ``debug=True`` and INFO otherwise, and silences the documented
  noisy loggers (rdflib / PyQt6 / matplotlib / matplotlib.font_manager
  / PIL).
- ``setup_logging`` survives a rotation failure (best-effort —
  never blocks startup on a logging housekeeping error).
- ``check_ontology`` returns True on a successful full-ontology
  load (uses the session ontology to avoid re-instantiating).
- ``check_ontology`` returns False when the ontology import path
  itself raises (covered by patching the constructor).
- ``show_system_info`` writes the documented header + Python +
  platform + PyQt6 version + project-root lines to stdout.
- ``main(["--info"])`` returns 0 without launching the GUI.
- ``main(["--check-ontology"])`` returns 0 on success / 1 on failure.
- ``main(["--validate", ...])`` runs the SHACL shapes over the given
  tree: an empty folder exits 0 with the "No TTL files found" line; a
  typed ``dyn:BoundsQuantityValue`` corridor missing ``qudt:upperBound``
  under a ``dyn:JCParameterBounds`` individual exits 1 with the
  violation under that file; an unparseable file exits 1 as a parse
  error; a ``dyn:forMaterial`` reference to a material typed in another
  file raises no ``sh:class`` violation (and does when that file is not
  scanned); a missing path exits 1. With no paths it scans the existing
  default roots, and exits 0 with a nothing-found line when neither
  exists (the CI case).  The save gate's generated checks run too: a
  width on a cylinder (``gui:specimen_c005``) and a mass stored off its
  ``dyn:hasUnit`` each exit 1, reported under their file.
- ``main(["--nogui"])`` returns 0 with the documented CLI banner.
- Without a loadable PyQt6: importing ``dynamat.cli`` loads no Qt and no
  ``dynamat.gui`` module (fresh interpreter, PyQt6 blocked), so every side
  command still runs; a GUI launch exits 1 with the error and a pointer to
  the README's troubleshooting section on stderr; ``show_system_info``
  prints ``not loadable (...)`` in place of the Qt version.
- ``main()`` catches KeyboardInterrupt and returns 0.
- ``main()`` catches generic exceptions, logs them, and returns 1.
- ``--show-paths`` prints the resolved data locations and any active
  relocation overrides; ``--set-data-dir`` / ``--set-restricted-dir``
  write the machine-local ``paths.json`` (with ``"default"`` reverting
  to the platformdirs location) and short-circuit before
  ``ensure_directories``.
- ``--set-update`` writes ``auto_update`` next to the other settings and
  ``--show-paths`` reports it (on unless the machine chose off).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dynamat import cli as cli_mod
from dynamat import config as config_mod
from dynamat.cli import (
    main,
    set_data_path,
    set_solver_settings_cli,
    set_sync_cli,
    set_update_cli,
    setup_logging,
    show_data_paths,
    show_system_info,
    sync_off_notice,
    check_ontology,
    default_validation_roots,
)
from dynamat.config import Config


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def isolated_log_dir(tmp_path, monkeypatch):
    """Redirect setup_logging's log path to tmp_path."""
    monkeypatch.setattr(cli_mod, "PROJECT_ROOT", tmp_path)
    yield tmp_path
    # Tear down handlers so the next test doesn't inherit them.
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass


# ============================================================================
# setup_logging
# ============================================================================

class TestSetupLogging:

    def test_creates_logs_directory(self, isolated_log_dir):
        log_dir = isolated_log_dir / "logs"
        assert not log_dir.exists()
        setup_logging(debug=False)
        assert log_dir.exists()
        assert log_dir.is_dir()

    def test_writes_per_process_log_file(self, isolated_log_dir):
        setup_logging(debug=False)
        log_path = (
            isolated_log_dir / "logs" / f"dynamat-{os.getpid()}.log"
        )
        assert log_path.exists()

    def test_latest_symlink_points_at_this_process(self, isolated_log_dir):
        """Contract: the symlink is best-effort (source swallows OSError),
        so this only asserts it on platforms that permit symlinks at all
        — probed independently, not via the code under test.  Windows
        denies unprivileged symlink creation unless Developer Mode is on.
        """
        probe_target = isolated_log_dir / "symlink-probe-target"
        probe_target.write_text("x")
        try:
            (isolated_log_dir / "symlink-probe").symlink_to(
                probe_target.name
            )
        except OSError:
            pytest.skip("platform denies symlink creation; "
                        "setup_logging's symlink is documented best-effort")
        setup_logging(debug=False)
        latest = isolated_log_dir / "logs" / "dynamat-latest.log"
        assert latest.is_symlink()
        assert latest.resolve().name == f"dynamat-{os.getpid()}.log"

    def test_a_legacy_dynamat_log_is_left_alone(self, isolated_log_dir):
        """The old fixed-name log is a previous run's data, not ours."""
        log_dir = isolated_log_dir / "logs"
        log_dir.mkdir()
        legacy = log_dir / "dynamat.log"
        legacy.write_text("a previous build's session")
        setup_logging(debug=False)
        assert legacy.read_text() == "a previous build's session"

    def test_debug_flag_sets_debug_level(self, isolated_log_dir):
        # logging.basicConfig is a no-op when handlers already exist
        # (pytest's caplog or a prior test may have configured them).
        # Detach them to make the basicConfig effective.
        root = logging.getLogger()
        for h in list(root.handlers):
            root.removeHandler(h)
        setup_logging(debug=True)
        assert logging.getLogger().level == logging.DEBUG

    def test_default_info_level(self, isolated_log_dir):
        root = logging.getLogger()
        for h in list(root.handlers):
            root.removeHandler(h)
        setup_logging(debug=False)
        assert logging.getLogger().level == logging.INFO

    def test_noisy_loggers_silenced_to_warning(self, isolated_log_dir):
        # Documented: rdflib / PyQt6 / matplotlib / PIL all sit at
        # WARNING regardless of root level.
        setup_logging(debug=True)
        for name in ("rdflib", "PyQt6", "matplotlib",
                     "matplotlib.font_manager", "PIL"):
            assert logging.getLogger(name).level == logging.WARNING, name

    def test_prune_failure_is_best_effort(
        self, isolated_log_dir, monkeypatch,
    ):
        # If unlink raises OSError mid-prune, setup_logging must still
        # complete (documented best-effort housekeeping).
        log_dir = isolated_log_dir / "logs"
        log_dir.mkdir()
        # A log whose PID cannot be running -> a prune candidate.
        (log_dir / "dynamat-999999000.log").write_text("stale")
        calls = [0]

        def _failing_unlink(self, *a, **k):
            calls[0] += 1
            raise OSError("synthetic prune failure")

        monkeypatch.setattr(cli_mod, "_LOG_RETENTION", 0)
        monkeypatch.setattr(Path, "unlink", _failing_unlink)
        setup_logging(debug=False)  # must not raise
        assert calls[0] >= 1


class TestSessionLogPruning:
    """Concurrent sessions must never delete each other's logs.

    The regression this guards: the old fixed-name + ``.prev`` rotation
    had a second launch rename the first session's *live* log and a
    third ``unlink`` it, so a running campaign wrote on into a file
    nobody could find and lost everything on exit.
    """

    def test_live_session_log_is_never_pruned(self, isolated_log_dir):
        log_dir = isolated_log_dir / "logs"
        log_dir.mkdir()
        mine = log_dir / f"dynamat-{os.getpid()}.log"
        mine.write_text("a running session's log")
        cli_mod._prune_session_logs(log_dir, keep=0)
        assert mine.exists(), "a live PID's log must survive any prune"

    def test_dead_session_logs_prune_to_the_retention_limit(
        self, isolated_log_dir,
    ):
        log_dir = isolated_log_dir / "logs"
        log_dir.mkdir()
        made = []
        for i in range(5):
            p = log_dir / f"dynamat-99999{i}00.log"
            p.write_text("stale")
            os.utime(p, (1_700_000_000 + i, 1_700_000_000 + i))
            made.append(p)
        cli_mod._prune_session_logs(log_dir, keep=2)
        surviving = sorted(p.name for p in log_dir.glob("dynamat-*.log"))
        assert len(surviving) == 2
        # The two newest by mtime are the ones kept.
        assert surviving == sorted(p.name for p in made[-2:])

    def test_non_pid_filenames_are_ignored(self, isolated_log_dir):
        log_dir = isolated_log_dir / "logs"
        log_dir.mkdir()
        odd = log_dir / "dynamat-latest.log"
        odd.write_text("not a per-pid log")
        cli_mod._prune_session_logs(log_dir, keep=0)
        assert odd.exists()

    def test_unreadable_pid_errs_toward_keeping(self, monkeypatch):
        """PermissionError means "exists, not yours" — keep the log."""
        def _denied(pid, sig):
            raise PermissionError("not your process")

        monkeypatch.setattr(cli_mod.os, "kill", _denied)
        assert cli_mod._pid_is_live_posix(12345) is True


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only probe")
class TestPidIsLiveWindows:
    """The Windows probe must never route through ``os.kill``.

    The regression this guards (2026-08-13): ``os.kill(pid, 0)`` on
    Windows is ``TerminateProcess``, not a probe — it killed live
    concurrent sessions, and for dead PIDs crashed startup with
    ``SystemError`` (WinError 87) that ``except OSError`` cannot catch.
    """

    def test_own_pid_is_live(self):
        assert cli_mod._pid_is_live_windows(os.getpid()) is True

    def test_exited_process_is_dead(self):
        # Popen keeps a handle open, so the PID stays allocated but the
        # exit code is no longer STILL_ACTIVE — the exact zombie-handle
        # case the probe must classify as dead.
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        assert cli_mod._pid_is_live_windows(proc.pid) is False

    def test_dispatch_uses_windows_probe(self, monkeypatch):
        # os.kill must be unreachable from _pid_is_live on win32.
        def _boom(pid, sig):
            raise AssertionError("os.kill reached on Windows")

        monkeypatch.setattr(cli_mod.os, "kill", _boom)
        assert cli_mod._pid_is_live(os.getpid()) is True


# ============================================================================
# check_ontology
# ============================================================================

class TestCheckOntology:

    def test_returns_true_on_success(self, capsys):
        # Uses real ontology (loaded via OntologyManager()) — small
        # cost but the only way to exercise the success branch
        # without faking out the entire manager.
        result = check_ontology()
        assert result is True
        captured = capsys.readouterr()
        assert "Ontology loaded successfully" in captured.out
        assert "passed" in captured.out.lower()

    def test_returns_false_on_failure(self, capsys, monkeypatch):
        # Patch OntologyManager construction to raise; cli_mod must
        # catch and surface the [FAIL] banner.
        def _raise(*args, **kwargs):
            raise RuntimeError("synthetic load failure")
        monkeypatch.setattr(cli_mod, "OntologyManager", _raise)
        result = check_ontology()
        assert result is False
        captured = capsys.readouterr()
        assert "[FAIL]" in captured.out
        assert "synthetic load failure" in captured.out


# ============================================================================
# show_system_info
# ============================================================================

class TestShowSystemInfo:

    def test_prints_documented_sections(self, capsys):
        show_system_info()
        out = capsys.readouterr().out
        assert "DynaMat Platform - System Information" in out
        assert f"DynaMat version: {Config.VERSION}" in out
        assert "Code commit: " in out
        assert "Python version" in out
        assert "Platform" in out
        assert "PyQt6 version" in out
        assert "Project root" in out
        assert "Ontology directory" in out
        assert "Virtual environment" in out

    def test_reports_qt_that_does_not_load(self, capsys, monkeypatch):
        """A broken PyQt6 is reported in place of the version, not raised."""
        monkeypatch.setitem(sys.modules, "PyQt6.QtCore", None)
        show_system_info()
        out = capsys.readouterr().out
        assert "PyQt6 version: not loadable (" in out
        assert "Project root" in out


# ============================================================================
# main() dispatch
# ============================================================================

class TestMainDispatch:

    def test_info_flag_returns_zero(
        self, capsys, isolated_log_dir, monkeypatch,
    ):
        monkeypatch.setattr(sys, "argv", ["dynamat", "--info"])
        result = main()
        assert result == 0
        # show_system_info's header should land in stdout.
        assert "System Information" in capsys.readouterr().out

    def test_check_ontology_flag_returns_zero_on_success(
        self, capsys, isolated_log_dir, monkeypatch,
    ):
        monkeypatch.setattr(sys, "argv", ["dynamat", "--check-ontology"])
        result = main()
        assert result == 0
        assert "Ontology check passed" in capsys.readouterr().out

    def test_check_ontology_flag_returns_one_on_failure(
        self, capsys, isolated_log_dir, monkeypatch,
    ):
        # Patch the OntologyManager on the module to force the failure
        # branch.
        def _raise(*args, **kwargs):
            raise RuntimeError("synthetic")
        monkeypatch.setattr(cli_mod, "OntologyManager", _raise)
        monkeypatch.setattr(sys, "argv", ["dynamat", "--check-ontology"])
        result = main()
        assert result == 1

    def test_nogui_flag_returns_zero(
        self, capsys, isolated_log_dir, monkeypatch,
    ):
        monkeypatch.setattr(sys, "argv", ["dynamat", "--nogui"])
        result = main()
        assert result == 0
        out = capsys.readouterr().out
        assert "Command Line Mode" in out

    def test_keyboard_interrupt_returns_zero(
        self, isolated_log_dir, monkeypatch,
    ):
        # If the GUI launch raises KeyboardInterrupt (user hit Ctrl+C
        # at a prompt), main returns 0 — the user-initiated exit
        # path.  Patch show_system_info to raise so we don't need
        # the full GUI path.
        def _interrupt():
            raise KeyboardInterrupt()
        monkeypatch.setattr(cli_mod, "show_system_info", _interrupt)
        monkeypatch.setattr(sys, "argv", ["dynamat", "--info"])
        result = main()
        assert result == 0

    def test_unhandled_exception_returns_one(
        self, capsys, isolated_log_dir, monkeypatch,
    ):
        # Generic exceptions during dispatch surface via the top-level
        # try/except and return 1 with the documented error banner.
        def _raise():
            raise RuntimeError("synthetic")
        monkeypatch.setattr(cli_mod, "show_system_info", _raise)
        monkeypatch.setattr(sys, "argv", ["dynamat", "--info"])
        result = main()
        assert result == 1
        out = capsys.readouterr().out
        assert "Error" in out
        assert "synthetic" in out

    def test_gui_launch_without_qt_exits_one_with_help(
        self, capsys, isolated_log_dir, monkeypatch,
    ):
        # A PyQt6 that does not load ("DLL load failed while importing
        # QtGui" in a conda env on Windows, 2026-12-10): the launch must say
        # so and fail, not fall back to a silent command-line banner (exit 0).
        monkeypatch.setitem(sys.modules, "PyQt6.QtWidgets", None)
        monkeypatch.setattr(sys, "argv", ["dynamat"])
        result = main()
        assert result == 1
        err = capsys.readouterr().err
        assert "PyQt6 failed to load" in err
        assert "If the window does not open" in err


class TestSideCommandsWithoutQt:
    """Every side command must run on a machine whose PyQt6 does not load."""

    def test_importing_cli_loads_no_qt(self):
        """``import dynamat.cli`` succeeds with PyQt6 blocked and loads no GUI module."""
        code = (
            "import sys\n"
            "sys.modules['PyQt6'] = None\n"
            "import dynamat.cli\n"
            "gui = sorted(m for m in sys.modules if m.startswith('dynamat.gui'))\n"
            "assert not gui, gui\n"
            "print('ok')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip().endswith("ok")


# ============================================================================
# --validate (SHACL over the data tree)
# ============================================================================

_TTL_PREFIXES = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
"""


def _corridor(lower: float, upper: float | None = None) -> str:
    """A typed dyn:BoundsQuantityValue corridor, optionally without an upper bound."""
    body = f'[ a dyn:BoundsQuantityValue ; qudt:lowerBound "{lower}"^^xsd:double'
    if upper is not None:
        body += f' ; qudt:upperBound "{upper}"^^xsd:double'
    return body + " ]"


class TestValidateDispatch:
    """``--validate`` against the real shapes, on throwaway trees.

    ``OntologyManager`` is patched to the session fixture (a fresh load
    per test is slow) and ``Config.ensure_directories`` to a no-op, so
    no test touches the developer's data tree.
    """

    @pytest.fixture(autouse=True)
    def _isolate(self, monkeypatch, ontology_manager, isolated_log_dir):
        monkeypatch.setattr(cli_mod, "OntologyManager", lambda: ontology_manager)
        monkeypatch.setattr(Config, "ensure_directories", staticmethod(lambda: None))

    def _run(self, monkeypatch, *args: str) -> int:
        monkeypatch.setattr(sys, "argv", ["dynamat", "--validate", *args])
        return main()

    def test_empty_folder_exits_zero(self, tmp_path, monkeypatch, capsys):
        assert self._run(monkeypatch, str(tmp_path)) == 0
        out = capsys.readouterr().out
        assert "No TTL files found under:" in out
        assert "Nothing to validate." in out

    def test_corridor_missing_upper_bound_fails_and_is_attributed(
        self, tmp_path, monkeypatch, capsys,
    ):
        bounds = tmp_path / "individuals" / "bounds.ttl"
        bounds.parent.mkdir()
        bounds.write_text(
            _TTL_PREFIXES
            + "dyn:TestBounds_H6 a dyn:JCParameterBounds ;\n"
            + "    dyn:hasMaterialClass dyn:Metal ;\n"
            + f"    dyn:hasJCYieldStrength {_corridor(100.0)} ;\n"
            + f"    dyn:hasHardeningConstant {_corridor(1.0, 2.0)} ;\n"
            + f"    dyn:hasJCHardeningExponent {_corridor(0.1, 0.9)} ;\n"
            + f"    dyn:hasStrainRateCoefficient {_corridor(0.001, 0.1)} ;\n"
            + f"    dyn:hasThermalSofteningCoefficient {_corridor(0.5, 1.5)} .\n",
            encoding="utf-8",
        )

        assert self._run(monkeypatch, str(tmp_path)) == 1
        out = capsys.readouterr().out
        section = out.split(str(Path("individuals") / "bounds.ttl"), 1)[1]
        assert "Bounds node must have exactly one qudt:upperBound" in section
        assert "[] under dyn:hasJCYieldStrength of dyn:TestBounds_H6" in section
        assert out.rstrip().endswith("Result: FAIL")

    def test_unparseable_file_fails(self, tmp_path, monkeypatch, capsys):
        (tmp_path / "broken.ttl").write_text("dyn:x a {", encoding="utf-8")

        assert self._run(monkeypatch, str(tmp_path)) == 1
        out = capsys.readouterr().out
        assert "broken.ttl" in out
        assert "[Parse error]" in out
        assert "Parse errors:           1" in out

    def test_cross_file_sh_class_reference_resolves(
        self, tmp_path, monkeypatch, capsys,
    ):
        card = tmp_path / "calibration" / "MatX" / "RUN_001" / "card.ttl"
        card.parent.mkdir(parents=True)
        card.write_text(
            _TTL_PREFIXES
            + "dyn:TestCard_H6 a dyn:JCParameterCard ;\n"
            + "    dyn:forMaterial dyn:TestMaterial_H6 .\n",
            encoding="utf-8",
        )
        material = tmp_path / "individuals" / "materials.ttl"
        material.parent.mkdir()
        material.write_text(
            _TTL_PREFIXES
            + "dyn:TestMaterial_H6 a dyn:AluminiumAlloy ;\n"
            + '    dyn:hasMaterialName "Test alloy"^^xsd:string .\n',
            encoding="utf-8",
        )
        class_message = "Value does not have class dyn:Material"

        # The card is incomplete (other required properties fail), but
        # dyn:forMaterial resolves: the material is typed in another
        # file, as a subclass of dyn:Material.
        self._run(monkeypatch, str(tmp_path))
        assert class_message not in capsys.readouterr().out

        # Control: scanning the card alone leaves the reference unresolved.
        self._run(monkeypatch, str(card))
        assert class_message in capsys.readouterr().out

    def test_form_rule_finding_fails_and_is_attributed(
        self, tmp_path, monkeypatch, capsys,
    ):
        """The gate's rule check runs in --validate: a width on a cylinder
        (hidden by gui:specimen_c005) is reported against its file."""
        specimen = tmp_path / "specimens" / "DYNML-X-0001" / "DYNML-X-0001_specimen.ttl"
        specimen.parent.mkdir(parents=True)
        specimen.write_text(
            _TTL_PREFIXES
            + "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
            + "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
            + "dyn:Rule_Probe a dyn:Specimen ;\n"
            + "    dyn:hasShape dyn:CylindricalShape ;\n"
            + "    dyn:hasOriginalWidth [ a qudt:QuantityValue ;\n"
            + '        qudt:numericValue "3.0"^^xsd:double ; qudt:unit unit:MilliM ;\n'
            + "        qudt:hasQuantityKind qkdv:Length ] .\n",
            encoding="utf-8",
        )

        assert self._run(monkeypatch, str(tmp_path)) == 1
        out = capsys.readouterr().out
        section = out.split("DYNML-X-0001_specimen.ttl", 1)[1]
        assert "dyn:hasOriginalWidth is stored, but the form hides it" in section
        assert "gui:specimen_c005" in section

    def test_quantity_value_off_its_storage_unit_fails(
        self, tmp_path, monkeypatch, capsys,
    ):
        """The generated unit shapes run in --validate (dyn:hasUnit is the
        canonical storage unit)."""
        specimen = tmp_path / "specimens" / "DYNML-X-0002" / "DYNML-X-0002_specimen.ttl"
        specimen.parent.mkdir(parents=True)
        specimen.write_text(
            _TTL_PREFIXES
            + "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
            + "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
            + "dyn:Unit_Probe a dyn:Specimen ;\n"
            + "    dyn:hasOriginalMass [ a qudt:QuantityValue ;\n"
            + '        qudt:numericValue "0.01"^^xsd:double ; qudt:unit unit:KiloGM ;\n'
            + "        qudt:hasQuantityKind qkdv:Mass ] .\n",
            encoding="utf-8",
        )

        assert self._run(monkeypatch, str(tmp_path)) == 1
        out = capsys.readouterr().out
        assert ("A qudt:QuantityValue on dyn:hasOriginalMass must be stored in its "
                "storage unit unit:GM") in out

    def test_missing_path_fails(self, tmp_path, monkeypatch, capsys):
        assert self._run(monkeypatch, str(tmp_path / "absent")) == 1
        assert "No such file or folder" in capsys.readouterr().out

    def test_no_paths_scans_existing_default_roots(
        self, tmp_path, monkeypatch, capsys,
    ):
        data = tmp_path / "data"
        data.mkdir()
        monkeypatch.setattr(Config, "USER_DATA_DIR", data)
        monkeypatch.setattr(Config, "RESTRICTED_DATA_DIR", tmp_path / "absent")

        assert default_validation_roots() == [data]
        assert self._run(monkeypatch) == 0
        out = capsys.readouterr().out
        assert str(data) in out
        assert "No TTL files found under:" in out

    def test_no_paths_and_no_tree_on_disk_exits_zero(
        self, tmp_path, monkeypatch, capsys,
    ):
        monkeypatch.setattr(Config, "USER_DATA_DIR", tmp_path / "no-data")
        monkeypatch.setattr(Config, "RESTRICTED_DATA_DIR", tmp_path / "no-restricted")

        assert self._run(monkeypatch) == 0
        assert "Nothing to validate." in capsys.readouterr().out


# ============================================================================
# Path-relocation CLI commands
# ============================================================================

@pytest.fixture
def isolated_pointer(tmp_path, monkeypatch):
    """Redirect the machine-local paths.json to a tmp config dir."""
    cfg_dir = tmp_path / "config"
    pointer = cfg_dir / "paths.json"
    monkeypatch.setattr(config_mod, "_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(config_mod, "_PATHS_FILE", pointer)
    return pointer


class TestDataPathCommands:

    def test_show_paths_no_overrides(self, capsys, isolated_pointer):
        show_data_paths()
        out = capsys.readouterr().out
        assert "DynaMat data locations" in out
        assert "Data tree (syncable)" in out
        assert "Restricted tree" in out
        assert "No overrides set" in out

    def test_show_paths_with_override(self, capsys, isolated_pointer):
        Config.set_path_overrides(data_dir="E:/dynamat-data")
        show_data_paths()
        out = capsys.readouterr().out
        assert "Active overrides" in out
        assert "data_dir" in out

    def test_set_data_dir_writes_override(self, capsys, isolated_pointer):
        set_data_path(data_dir="E:/dynamat-data")
        import json
        assert json.loads(isolated_pointer.read_text())["data_dir"] == str(
            Path("E:/dynamat-data")
        )
        assert "Restart the application" in capsys.readouterr().out

    def test_set_default_reverts(self, capsys, isolated_pointer):
        Config.set_path_overrides(data_dir="E:/d")
        set_data_path(data_dir="default")
        import json
        assert "data_dir" not in json.loads(isolated_pointer.read_text())
        assert "reverted to default" in capsys.readouterr().out

    def test_main_set_data_dir_exits_zero_before_ensure_dirs(
        self, capsys, isolated_log_dir, isolated_pointer, monkeypatch,
    ):
        # The path command must short-circuit before ensure_directories,
        # so patch ensure_directories to fail and confirm it is NOT hit.
        def _boom():
            raise AssertionError("ensure_directories should not run")
        monkeypatch.setattr(Config, "ensure_directories", staticmethod(_boom))
        monkeypatch.setattr(
            sys, "argv", ["dynamat", "--set-data-dir", "E:/d"],
        )
        result = main()
        assert result == 0
        assert "Updated" in capsys.readouterr().out

    def test_set_lsdyna_exe_writes_pointer(self, capsys, isolated_pointer):
        set_solver_settings_cli(lsdyna_exe="C:/ANSYS/lsdyna_dp.exe")
        import json
        assert json.loads(isolated_pointer.read_text())["lsdyna_exe"] == str(
            Path("C:/ANSYS/lsdyna_dp.exe")
        )
        assert "lsdyna_exe ->" in capsys.readouterr().out

    def test_set_lsdyna_exe_default_clears(self, capsys, isolated_pointer):
        set_solver_settings_cli(lsdyna_exe="C:/ANSYS/lsdyna_dp.exe")
        set_solver_settings_cli(lsdyna_exe="default")
        import json
        assert "lsdyna_exe" not in json.loads(isolated_pointer.read_text())
        assert "cleared" in capsys.readouterr().out

    def test_set_solver_settings_preserve_data_dir(self, isolated_pointer):
        # Solver settings must not clobber a sibling data_dir override.
        Config.set_path_overrides(data_dir="E:/dynamat-data")
        set_solver_settings_cli(sim_ncpu=24, sim_memory_gb=80)
        import json
        data = json.loads(isolated_pointer.read_text())
        assert data["data_dir"] == str(Path("E:/dynamat-data"))
        assert data["sim_ncpu"] == 24
        assert data["sim_memory_gb"] == 80

    def test_show_paths_reports_solver_settings(self, capsys, isolated_pointer):
        set_solver_settings_cli(lsdyna_exe="C:/ANSYS/lsdyna_dp.exe")
        show_data_paths()
        out = capsys.readouterr().out
        assert "LS-DYNA solver settings" in out
        assert "lsdyna_exe" in out

    def test_main_set_lsdyna_exe_exits_zero_before_ensure_dirs(
        self, capsys, isolated_log_dir, isolated_pointer, monkeypatch,
    ):
        def _boom():
            raise AssertionError("ensure_directories should not run")
        monkeypatch.setattr(Config, "ensure_directories", staticmethod(_boom))
        monkeypatch.setattr(
            sys, "argv",
            ["dynamat", "--set-lsdyna-exe", "C:/ANSYS/lsdyna_dp.exe"],
        )
        assert main() == 0
        assert "Updated" in capsys.readouterr().out

    def test_main_show_paths_exits_zero(
        self, capsys, isolated_log_dir, isolated_pointer, monkeypatch,
    ):
        monkeypatch.setattr(sys, "argv", ["dynamat", "--show-paths"])
        result = main()
        assert result == 0
        assert "DynaMat data locations" in capsys.readouterr().out


class TestSyncOptIn:
    """``--sync`` / ``--no-sync`` / ``--set-sync`` and the launch notice."""

    @pytest.fixture
    def hub_linked(self, tmp_path, monkeypatch):
        """A data tree that is a git clone with a remote, sync undecided."""
        git_dir = tmp_path / "data" / ".git"
        git_dir.mkdir(parents=True)
        (git_dir / "config").write_text(
            '[remote "origin"]\n\turl = http://hub/x.git\n', encoding="utf-8",
        )
        monkeypatch.setattr(Config, "USER_DATA_DIR", tmp_path / "data")
        monkeypatch.setattr(Config, "SYNC_ENABLED", False)
        monkeypatch.delenv("DYNAMAT_NO_SYNC", raising=False)

    def test_set_sync_on_off_default(self, capsys, isolated_pointer):
        import json
        set_sync_cli("on")
        assert json.loads(isolated_pointer.read_text())["sync_enabled"] is True
        set_sync_cli("off")
        assert json.loads(isolated_pointer.read_text())["sync_enabled"] is False
        set_sync_cli("default")
        assert "sync_enabled" not in json.loads(isolated_pointer.read_text())
        assert "Restart the application" in capsys.readouterr().out

    def test_main_set_sync_exits_zero_before_ensure_dirs(
        self, capsys, isolated_log_dir, isolated_pointer, monkeypatch,
    ):
        def _boom():
            raise AssertionError("ensure_directories should not run")
        monkeypatch.setattr(Config, "ensure_directories", staticmethod(_boom))
        monkeypatch.setattr(sys, "argv", ["dynamat", "--set-sync", "on"])
        assert main() == 0
        assert Config.sync_setting() is True

    def test_show_paths_reports_sync_setting(self, capsys, isolated_pointer):
        show_data_paths()
        assert "sync is off" in capsys.readouterr().out
        set_sync_cli("on")
        show_data_paths()
        assert "sync_enabled = true" in capsys.readouterr().out

    @pytest.mark.parametrize("flag, expected", [("--sync", True), ("--no-sync", False)])
    def test_session_flags_set_the_gate(
        self, flag, expected, isolated_log_dir, monkeypatch,
    ):
        monkeypatch.setattr(Config, "SYNC_ENABLED", not expected)
        monkeypatch.setattr(sys, "argv", ["dynamat", flag, "--nogui"])
        assert main() == 0
        assert Config.SYNC_ENABLED is expected

    def test_sync_and_no_sync_are_mutually_exclusive(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["dynamat", "--sync", "--no-sync"])
        with pytest.raises(SystemExit):
            main()

    def test_notice_fires_for_undecided_hub_linked_tree(
        self, isolated_pointer, hub_linked,
    ):
        notice = sync_off_notice(explicit_off=False)
        assert notice is not None
        assert "--set-sync on" in notice
        assert "\n" not in notice

    def test_notice_silent_when_someone_chose(
        self, isolated_pointer, hub_linked, monkeypatch,
    ):
        # --no-sync this session.
        assert sync_off_notice(explicit_off=True) is None
        # A recorded opt-out on this machine.
        Config.set_sync_enabled(False)
        assert sync_off_notice(explicit_off=False) is None
        Config.set_sync_enabled(None)
        # The environment veto (test suite, CI).
        monkeypatch.setenv("DYNAMAT_NO_SYNC", "1")
        assert sync_off_notice(explicit_off=False) is None
        monkeypatch.delenv("DYNAMAT_NO_SYNC")
        # Sync is actually on.
        monkeypatch.setattr(Config, "SYNC_ENABLED", True)
        assert sync_off_notice(explicit_off=False) is None

    def test_notice_silent_for_plain_local_folder(
        self, isolated_pointer, tmp_path, monkeypatch,
    ):
        monkeypatch.setattr(Config, "USER_DATA_DIR", tmp_path)
        monkeypatch.setattr(Config, "SYNC_ENABLED", False)
        monkeypatch.delenv("DYNAMAT_NO_SYNC", raising=False)
        assert sync_off_notice(explicit_off=False) is None


class TestUpdateSetting:

    def test_set_update_on_off_default(self, capsys, isolated_pointer):
        Config.set_sync_enabled(True)
        assert Config.auto_update_setting() is None
        set_update_cli("off")
        assert Config.auto_update_setting() is False
        set_update_cli("on")
        assert Config.auto_update_setting() is True
        set_update_cli("default")
        assert Config.auto_update_setting() is None
        assert Config.sync_setting() is True  # sibling keys survive

    def test_main_set_update_then_show_paths(self, capsys, isolated_pointer, monkeypatch):
        show_data_paths()
        assert "auto_update = on" in capsys.readouterr().out
        monkeypatch.setattr(sys, "argv", ["dynamat", "--set-update", "off"])
        assert main() == 0
        show_data_paths()
        assert "auto_update = false" in capsys.readouterr().out

    def test_no_update_is_accepted(self, isolated_log_dir, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["dynamat", "--no-update", "--nogui"])
        assert main() == 0


class TestPackratCacheHardening:
    """``dynamat.cli`` claims pyparsing's packrat cache unbounded.

    ``matplotlib._mathtext`` calls ``ParserElement.enablePackrat()`` at
    import time, installing a process-global size-128 ``_FifoCache``.
    rdflib's SPARQL parser shares that cache, and ``_FifoCache.set_``
    evicts via ``cache_pop(next(iter(cache)))`` — an unsynchronised dict
    iteration.  Two threads parsing SPARQL at once (calibration Export
    runs SHACL on a ``ValidationWorker`` QThread while page navigation
    issues ontology SPARQL on the GUI thread) then raise
    ``RuntimeError: dictionary changed size during iteration`` and kill
    the export.

    Importing ``dynamat.cli`` must therefore win the race for the
    cache with ``enable_packrat(None)``, whose ``_UnboundedCache.set_``
    is a bare item assignment with no eviction scan.
    """

    def test_packrat_cache_is_unbounded(self):
        from pyparsing import ParserElement
        from pyparsing.util import _UnboundedCache

        assert ParserElement._packratEnabled is True
        assert isinstance(ParserElement.packrat_cache, _UnboundedCache)
        assert ParserElement.packrat_cache.size is None

    def test_matplotlib_cannot_downgrade_the_cache(self):
        """A later ``enablePackrat()`` is a no-op, not a downgrade."""
        from pyparsing import ParserElement
        from pyparsing.util import _UnboundedCache

        ParserElement.enablePackrat()  # what matplotlib does on import
        assert isinstance(ParserElement.packrat_cache, _UnboundedCache)

    def test_concurrent_sparql_parsing_does_not_raise(self):
        """End-to-end demonstration: four threads parsing SPARQL at once.

        A *supplementary* guard, not the primary one.  This test can only
        fail probabilistically — it needs the bug present **and** the race
        to land — so the deterministic contract lives in the two tests
        above (an ``_UnboundedCache`` with ``size is None`` cannot run an
        eviction scan, and therefore cannot race).

        Sizing measured 2026-08-10 by reinstalling the buggy size-128
        ``_FifoCache`` and counting how often the workload raises:

            passes  detection    cost
                 1       0/8     2.0 s
                 2       1/8     4.4 s
                 6       2/6    10.9 s
                15       0/5    30.0 s   <- the previous sizing

        Detection does not improve with volume, because the unsynchronised
        ``dict`` iteration in ``_FifoCache.set_`` only races while the
        cache is still churning through evictions; once the 40 queries are
        resident the scan stops overlapping.  The old 4 x 15 x 40 sizing
        therefore paid 30 s (82 s under full-suite contention, the
        third-slowest file in the suite) for no more detection than 3
        passes gives.  Kept at 3 as a cheap live demonstration.
        """
        import threading

        from rdflib.plugins.sparql.parser import parseQuery

        DYN = "https://dynamat.utep.edu/ontology#"
        queries = [
            f'PREFIX dyn: <{DYN}>\nSELECT ?this WHERE {{ ?this dyn:p{i} ?v . '
            f'FILTER(!REGEX(?v, "[.](csv|txt)$", "i")) }}'
            for i in range(40)
        ]
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(3):
                    for q in queries:
                        parseQuery(q)
            except BaseException as exc:  # noqa: BLE001 - recorded, re-raised below
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"concurrent SPARQL parse raised: {errors[0]!r}"
