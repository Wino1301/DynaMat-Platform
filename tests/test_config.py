"""Tests for dynamat.config.

Central application configuration: filesystem paths, cache gates,
consensus thresholds, plot backend.  Class-level attributes — read
directly off ``Config`` or off the pre-built ``config`` instance.

Validates that:
- ``__all__`` exposes both ``Config`` (class) and ``config`` (instance).
- ``Config`` and the ``config`` instance return the same values for
  every documented attribute.
- ``ONTOLOGY_DIR`` resolves to the installed-package ontology tree
  (a real directory carrying ``DynaMat_core.ttl``).
- ``QUDT_UNITS_EXTENSION`` (the lab extension of the packaged QUDT unit
  dictionary) sits in ``USER_INDIVIDUALS_DIR``, so it follows a
  ``data_dir`` relocation.
- ``PROJECT_ROOT`` resolves to the repo root (carries ``src/`` +
  ``pyproject.toml``).
- ``USER_DATA_DIR`` and its four subdirectory paths (specimens,
  elastic, individuals, calibration) sit under
  ``USER_DATA_ROOT`` per the documented layout.
- ``VERSION`` is the release number (``__version__``); ``CODE`` is the git
  commit of the running code; the default data folder follows neither.
- ``APP_NAME`` is ``"dynamat"`` (platformdirs application key).
- Numeric / boolean defaults match the documented values:
  ``MIN_CONSENSUS_TESTS=3``, ``CONSENSUS_TRIGGER_INTERVAL=5``,
  ``PLOT_BACKEND="matplotlib"``, ``USE_METADATA_CACHE=True``,
  ``USE_SCHEMA_CACHE=True``.
- ``ensure_directories`` is idempotent and creates the documented
  six target directories under a monkeypatched ``USER_DATA_DIR``.
- The machine-local ``paths.json`` relocation mechanism: missing /
  malformed / non-object pointer files yield no overrides; unknown
  keys and empty values are dropped; ``set_path_overrides`` writes,
  merges, clears (``None``), and leaves omitted keys unchanged;
  ``active_overrides`` / ``pointer_file`` accessors.
- The mount guard ``_verify_relocated_volumes`` is a no-op without an
  override, raises on a relocated-but-unmounted volume, passes on a
  mounted one, and is invoked by ``ensure_directories``.
- The export-control boundary guard ``_check_export_boundary`` rejects
  equal / nested syncable-vs-restricted roots (passes siblings and the
  real defaults), is enforced by ``set_path_overrides`` before any write
  (leaving the pointer unchanged on rejection), and is invoked by
  ``ensure_directories``.
"""

from __future__ import annotations

import json
from pathlib import Path

import platformdirs
import pytest

from dynamat import config as config_mod
from dynamat.__version__ import __version__ as RELEASE
from dynamat.code_version import read_code_state
from dynamat.config import Config, config


@pytest.fixture
def isolated_pointer(tmp_path, monkeypatch):
    """Redirect the machine-local paths.json to a tmp config dir.

    Yields the (not-yet-created) pointer-file Path.  Patches both the
    module-level ``_CONFIG_DIR`` and ``_PATHS_FILE`` so reads and writes
    target the tmp location instead of the real user-config dir.
    """
    cfg_dir = tmp_path / "config"
    pointer = cfg_dir / "paths.json"
    monkeypatch.setattr(config_mod, "_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr(config_mod, "_PATHS_FILE", pointer)
    return pointer


# ============================================================================
# __all__ contract
# ============================================================================

class TestPublicSurface:

    def test_all_exposes_both_class_and_instance(self):
        assert set(config_mod.__all__) == {"Config", "config"}


# ============================================================================
# Class vs instance parity
# ============================================================================

class TestClassInstanceParity:
    """Reading off ``Config`` or off ``config`` returns the same value."""

    @pytest.mark.parametrize("attr", [
        "APP_NAME", "VERSION", "PROJECT_ROOT", "ONTOLOGY_DIR",
        "QUDT_UNITS_EXTENSION", "USER_DATA_ROOT", "USER_DATA_DIR",
        "SPECIMENS_DIR", "ELASTIC_DIR", "USER_INDIVIDUALS_DIR",
        "CALIBRATION_DIR", "MIN_CONSENSUS_TESTS",
        "CONSENSUS_TRIGGER_INTERVAL", "PLOT_BACKEND",
        "USE_METADATA_CACHE", "USE_SCHEMA_CACHE",
    ])
    def test_attribute_matches_class(self, attr):
        assert getattr(config, attr) == getattr(Config, attr)


# ============================================================================
# Path resolution
# ============================================================================

class TestPathResolution:

    def test_project_root_carries_src_dir(self):
        # PROJECT_ROOT is three levels up from config.py — must contain src/.
        assert (Config.PROJECT_ROOT / "src").is_dir()

    def test_project_root_carries_pyproject_toml(self):
        # Sanity: project root has the canonical pyproject.toml.
        assert (Config.PROJECT_ROOT / "pyproject.toml").is_file()

    def test_ontology_dir_is_installed_package_path(self):
        # ONTOLOGY_DIR sits next to config.py in the installed package.
        assert Config.ONTOLOGY_DIR.is_dir()
        # The core TTL anchors the directory.
        assert (Config.ONTOLOGY_DIR / "core" / "DynaMat_core.ttl").is_file()

    def test_qudt_units_extension_lives_in_user_individuals(self):
        # The lab extension is data, not package: it sits beside the
        # user-defined individuals and moves with a data_dir override.
        assert Config.QUDT_UNITS_EXTENSION == (
            Config.USER_INDIVIDUALS_DIR / "qudt_units_extension.ttl"
        )
        assert Config.ONTOLOGY_DIR not in Config.QUDT_UNITS_EXTENSION.parents

    def test_user_data_dir_under_root(self):
        # Contract: USER_DATA_DIR is USER_DATA_ROOT/data UNLESS a
        # machine-local ``data_dir`` override (paths.json) relocates it,
        # in which case it equals the override verbatim.
        overrides = Config._PATH_OVERRIDES
        if "data_dir" in overrides:
            assert Config.USER_DATA_DIR == Path(overrides["data_dir"])
        else:
            assert Config.USER_DATA_DIR == Config.USER_DATA_ROOT / "data"

    def test_user_data_subdir_layout(self):
        # Four named subdirectories documented in the class docstring.
        assert Config.SPECIMENS_DIR == Config.USER_DATA_DIR / "specimens"
        assert Config.ELASTIC_DIR == Config.USER_DATA_DIR / "shpb_elastic"
        assert (
            Config.USER_INDIVIDUALS_DIR == Config.USER_DATA_DIR / "individuals"
        )
        assert Config.CALIBRATION_DIR == Config.USER_DATA_DIR / "calibration"

    def test_all_paths_are_path_objects(self):
        for attr in (
            "PROJECT_ROOT", "ONTOLOGY_DIR", "QUDT_UNITS_EXTENSION",
            "USER_DATA_ROOT", "USER_DATA_DIR", "SPECIMENS_DIR",
            "ELASTIC_DIR", "USER_INDIVIDUALS_DIR", "CALIBRATION_DIR",
        ):
            assert isinstance(getattr(Config, attr), Path)


# ============================================================================
# Versioning
# ============================================================================

class TestVersioning:

    def test_version_is_the_release_number(self):
        assert Config.VERSION == RELEASE

    def test_code_is_the_running_checkout(self):
        # This suite runs from a git checkout.
        assert Config.CODE == read_code_state(Config.PROJECT_ROOT)
        assert Config.CODE is not None

    def test_data_folder_does_not_follow_the_version(self):
        # A folder named after the release would open an empty data folder
        # at the next release.
        assert Config.USER_DATA_ROOT == Path(platformdirs.user_data_dir(
            appname="dynamat", appauthor="", version="0.1.0",
        ))

    def test_app_name_is_dynamat(self):
        assert Config.APP_NAME == "dynamat"


# ============================================================================
# Numeric + boolean defaults
# ============================================================================

class TestDefaults:

    def test_min_consensus_tests_default_3(self):
        assert Config.MIN_CONSENSUS_TESTS == 3

    def test_consensus_trigger_interval_default_5(self):
        assert Config.CONSENSUS_TRIGGER_INTERVAL == 5

    def test_plot_backend_default_matplotlib(self):
        assert Config.PLOT_BACKEND == "matplotlib"

    def test_use_metadata_cache_default_true(self):
        assert Config.USE_METADATA_CACHE is True

    def test_use_schema_cache_default_true(self):
        assert Config.USE_SCHEMA_CACHE is True


# ============================================================================
# ensure_directories
# ============================================================================

class TestEnsureDirectories:

    def test_creates_six_target_dirs(self, monkeypatch, tmp_path):
        # Redirect every target path to tmp_path so the test doesn't
        # mutate the real user-data tree.
        targets = {
            "USER_DATA_DIR": tmp_path / "user_data",
            "SPECIMENS_DIR": tmp_path / "user_data" / "specimens",
            "ELASTIC_DIR": tmp_path / "user_data" / "shpb_elastic",
            "USER_INDIVIDUALS_DIR": tmp_path / "user_data" / "individuals",
            "CALIBRATION_DIR": tmp_path / "user_data" / "calibration",
        }
        for attr, path in targets.items():
            monkeypatch.setattr(Config, attr, path)
            assert not path.exists()

        Config.ensure_directories()

        for path in targets.values():
            assert path.is_dir()

    def test_idempotent(self, monkeypatch, tmp_path):
        targets = {
            "USER_DATA_DIR": tmp_path / "user_data",
            "SPECIMENS_DIR": tmp_path / "user_data" / "specimens",
            "ELASTIC_DIR": tmp_path / "user_data" / "shpb_elastic",
            "USER_INDIVIDUALS_DIR": tmp_path / "user_data" / "individuals",
            "CALIBRATION_DIR": tmp_path / "user_data" / "calibration",
        }
        for attr, path in targets.items():
            monkeypatch.setattr(Config, attr, path)

        Config.ensure_directories()
        # Second call must not raise.
        Config.ensure_directories()

        for path in targets.values():
            assert path.is_dir()


# ============================================================================
# Path-relocation overrides (machine-local paths.json pointer file)
# ============================================================================

class TestPathOverrides:
    """The ``data_dir`` / ``restricted_dir`` relocation mechanism."""

    def test_no_pointer_file_yields_no_overrides(self, isolated_pointer):
        assert not isolated_pointer.exists()
        assert config_mod._load_path_overrides() == {}

    def test_malformed_pointer_ignored(self, isolated_pointer):
        isolated_pointer.parent.mkdir(parents=True)
        isolated_pointer.write_text("{ not json", encoding="utf-8")
        # Corrupt pointer must never block startup — treated as no overrides.
        assert config_mod._load_path_overrides() == {}

    def test_non_object_pointer_ignored(self, isolated_pointer):
        isolated_pointer.parent.mkdir(parents=True)
        isolated_pointer.write_text(json.dumps(["E:/data"]), encoding="utf-8")
        assert config_mod._load_path_overrides() == {}

    def test_unknown_keys_and_empty_values_dropped(self, isolated_pointer):
        isolated_pointer.parent.mkdir(parents=True)
        isolated_pointer.write_text(
            json.dumps({"data_dir": "E:/d", "bogus": "x", "restricted_dir": ""}),
            encoding="utf-8",
        )
        # Only the recognised, non-empty key survives.
        assert config_mod._load_path_overrides() == {"data_dir": "E:/d"}

    def test_set_path_overrides_writes_pointer(self, isolated_pointer):
        returned = Config.set_path_overrides(data_dir="E:/dynamat-data")
        assert returned == isolated_pointer
        assert isolated_pointer.is_file()
        assert json.loads(isolated_pointer.read_text()) == {
            "data_dir": str(Path("E:/dynamat-data"))
        }

    def test_set_path_overrides_merges_without_clobbering(self, isolated_pointer):
        Config.set_path_overrides(data_dir="E:/d")
        # Setting only restricted_dir must preserve the existing data_dir.
        Config.set_path_overrides(restricted_dir="F:/r")
        assert json.loads(isolated_pointer.read_text()) == {
            "data_dir": str(Path("E:/d")),
            "restricted_dir": str(Path("F:/r")),
        }

    def test_set_path_overrides_none_clears_one_key(self, isolated_pointer):
        Config.set_path_overrides(data_dir="E:/d", restricted_dir="F:/r")
        Config.set_path_overrides(data_dir=None)
        assert json.loads(isolated_pointer.read_text()) == {
            "restricted_dir": str(Path("F:/r"))
        }

    def test_omitted_arg_leaves_value_unchanged(self, isolated_pointer):
        Config.set_path_overrides(data_dir="E:/d")
        # No args at all: file unchanged.
        Config.set_path_overrides()
        assert json.loads(isolated_pointer.read_text()) == {
            "data_dir": str(Path("E:/d"))
        }

    def test_active_overrides_reads_current_file(self, isolated_pointer):
        assert Config.active_overrides() == {}
        Config.set_path_overrides(restricted_dir="F:/r")
        assert Config.active_overrides() == {"restricted_dir": str(Path("F:/r"))}

    def test_pointer_file_accessor(self, isolated_pointer):
        assert Config.pointer_file() == isolated_pointer

    def test_set_rejects_restricted_nested_in_data(self, isolated_pointer):
        # Setting restricted_dir inside an existing data_dir override must
        # be rejected, and the pointer left untouched.
        Config.set_path_overrides(data_dir="E:/dynamat-data")
        before = isolated_pointer.read_text()
        with pytest.raises(ValueError, match="boundary violation"):
            Config.set_path_overrides(restricted_dir="E:/dynamat-data/restricted")
        assert isolated_pointer.read_text() == before  # unchanged

    def test_set_rejects_data_nested_in_restricted(self, isolated_pointer):
        with pytest.raises(ValueError, match="boundary violation"):
            Config.set_path_overrides(
                data_dir="E:/d/inner", restricted_dir="E:/d",
            )
        # Rejected before any write -> no pointer file created.
        assert not isolated_pointer.exists()

    def test_set_allows_disjoint_trees(self, isolated_pointer):
        Config.set_path_overrides(data_dir="E:/data", restricted_dir="F:/restricted")
        assert json.loads(isolated_pointer.read_text()) == {
            "data_dir": str(Path("E:/data")),
            "restricted_dir": str(Path("F:/restricted")),
        }


# ============================================================================
# Export-control boundary guard (relocation overlap)
# ============================================================================

class TestExportBoundary:

    def test_equal_paths_raise(self, tmp_path):
        with pytest.raises(ValueError, match="boundary violation"):
            Config._check_export_boundary(tmp_path, tmp_path)

    def test_restricted_inside_data_raises(self, tmp_path):
        with pytest.raises(ValueError, match="boundary violation"):
            Config._check_export_boundary(tmp_path, tmp_path / "restricted")

    def test_data_inside_restricted_raises(self, tmp_path):
        with pytest.raises(ValueError, match="boundary violation"):
            Config._check_export_boundary(tmp_path / "inner", tmp_path)

    def test_sibling_paths_pass(self, tmp_path):
        # The default layout: data/ and data_restricted/ as siblings.
        Config._check_export_boundary(
            tmp_path / "data", tmp_path / "data_restricted",
        )  # must not raise

    def test_default_layout_passes(self):
        # The real resolved defaults must never trip the guard.
        Config._check_export_boundary(
            Config.USER_DATA_ROOT / "data",
            Config.USER_DATA_ROOT / "data_restricted",
        )


# ============================================================================
# Mount guard: relocated-but-unmounted volume fails loudly
# ============================================================================

class TestVerifyRelocatedVolumes:

    def test_no_override_is_noop(self, monkeypatch):
        # No override registered -> guard does nothing even if the path
        # is bogus.
        monkeypatch.setattr(Config, "_PATH_OVERRIDES", {})
        Config._verify_relocated_volumes()  # must not raise

    def test_unmounted_override_raises(self, monkeypatch):
        monkeypatch.setattr(Config, "_PATH_OVERRIDES", {"data_dir": "Z:/nope"})
        monkeypatch.setattr(Config, "USER_DATA_DIR", Path("Z:/nope/data"))
        with pytest.raises(RuntimeError, match="not.*available"):
            Config._verify_relocated_volumes()

    def test_mounted_override_passes(self, monkeypatch, tmp_path):
        # tmp_path is on a mounted volume -> guard passes.
        target = tmp_path / "relocated"
        monkeypatch.setattr(Config, "_PATH_OVERRIDES", {"data_dir": str(target)})
        monkeypatch.setattr(Config, "USER_DATA_DIR", target)
        Config._verify_relocated_volumes()  # must not raise

    def test_invokes_boundary_check(self, monkeypatch):
        # ensure_directories must also run the export-boundary check.
        called = []
        monkeypatch.setattr(
            Config, "_check_export_boundary",
            staticmethod(lambda d, r: called.append((d, r))),
        )
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        for attr in (
            "USER_DATA_DIR", "SPECIMENS_DIR", "ELASTIC_DIR",
            "USER_INDIVIDUALS_DIR", "CALIBRATION_DIR", "LATTICE_DESIGNS_DIR",
            "BATCHES_DIR", "RESTRICTED_SPECIMENS_DIR", "RESTRICTED_INDIVIDUALS_DIR",
            "RESTRICTED_CALIBRATION_DIR", "RESTRICTED_LATTICE_DESIGNS_DIR",
            "RESTRICTED_BATCHES_DIR",
        ):
            monkeypatch.setattr(Config, attr, tmp / attr)
        Config.ensure_directories()
        assert len(called) == 1

    def test_ensure_directories_invokes_guard(self, monkeypatch):
        called = []
        monkeypatch.setattr(
            Config, "_verify_relocated_volumes",
            classmethod(lambda cls: called.append(True)),
        )
        # Redirect the mkdir targets so the real tree isn't touched.
        import tempfile
        tmp = Path(tempfile.mkdtemp())
        for attr in (
            "USER_DATA_DIR", "SPECIMENS_DIR", "ELASTIC_DIR",
            "USER_INDIVIDUALS_DIR", "CALIBRATION_DIR", "LATTICE_DESIGNS_DIR",
            "BATCHES_DIR", "RESTRICTED_SPECIMENS_DIR", "RESTRICTED_INDIVIDUALS_DIR",
            "RESTRICTED_CALIBRATION_DIR", "RESTRICTED_LATTICE_DESIGNS_DIR",
            "RESTRICTED_BATCHES_DIR",
        ):
            monkeypatch.setattr(Config, attr, tmp / attr)
        Config.ensure_directories()
        assert called == [True]


# ============================================================================
# LS-DYNA solver settings (machine-local paths.json)
# ============================================================================

class TestSolverSettings:
    """Config.lsdyna_exe / sim_ncpu / sim_memory_gb + set_solver_settings.

    Workstation-specific LS-DYNA settings share the machine-local
    paths.json with the data-tree relocation overrides. Read fresh on
    each call (the user may set them via the GUI mid-session); the two
    setters preserve each other's keys.
    """

    def test_defaults_when_unset(self, isolated_pointer):
        assert Config.lsdyna_exe() is None
        assert Config.sim_ncpu() == config_mod._DEFAULT_SIM_NCPU
        assert Config.sim_memory_gb() == config_mod._DEFAULT_SIM_MEMORY_GB

    def test_set_and_read_round_trip(self, isolated_pointer):
        Config.set_solver_settings(
            lsdyna_exe="C:/ANSYS/lsdyna_dp.exe", sim_ncpu=24, sim_memory_gb=80,
        )
        assert Config.lsdyna_exe() == Path("C:/ANSYS/lsdyna_dp.exe")
        assert Config.sim_ncpu() == 24
        assert Config.sim_memory_gb() == 80
        # Persisted as JSON under the documented keys.
        data = json.loads(isolated_pointer.read_text(encoding="utf-8"))
        assert data["sim_ncpu"] == 24
        assert data["sim_memory_gb"] == 80
        assert data["lsdyna_exe"].endswith("lsdyna_dp.exe")

    def test_omitted_args_leave_unchanged(self, isolated_pointer):
        Config.set_solver_settings(lsdyna_exe="C:/a.exe", sim_ncpu=8)
        Config.set_solver_settings(sim_memory_gb=32)  # only memory
        assert Config.lsdyna_exe() == Path("C:/a.exe")
        assert Config.sim_ncpu() == 8
        assert Config.sim_memory_gb() == 32

    def test_none_clears_one_key(self, isolated_pointer):
        Config.set_solver_settings(lsdyna_exe="C:/a.exe", sim_ncpu=8)
        Config.set_solver_settings(lsdyna_exe=None)
        assert Config.lsdyna_exe() is None
        assert Config.sim_ncpu() == 8  # untouched

    def test_non_positive_cores_rejected(self, isolated_pointer):
        with pytest.raises(ValueError, match="sim_ncpu must be positive"):
            Config.set_solver_settings(sim_ncpu=0)

    def test_non_positive_memory_rejected(self, isolated_pointer):
        with pytest.raises(ValueError, match="sim_memory_gb must be positive"):
            Config.set_solver_settings(sim_memory_gb=-5)

    def test_malformed_value_falls_back_to_default(self, isolated_pointer):
        # A hand-edited pointer with a bogus core count is ignored.
        isolated_pointer.parent.mkdir(parents=True, exist_ok=True)
        isolated_pointer.write_text(
            json.dumps({"sim_ncpu": "lots", "sim_memory_gb": 64}) + "\n",
            encoding="utf-8",
        )
        assert Config.sim_ncpu() == config_mod._DEFAULT_SIM_NCPU
        assert Config.sim_memory_gb() == 64

    def test_solver_and_path_overrides_coexist(self, isolated_pointer):
        # Setting solver settings preserves path overrides and vice versa.
        Config.set_path_overrides(data_dir="E:/dynamat-data")
        Config.set_solver_settings(lsdyna_exe="C:/a.exe", sim_ncpu=16)
        Config.set_path_overrides(restricted_dir="F:/restricted")

        data = json.loads(isolated_pointer.read_text(encoding="utf-8"))
        assert data["data_dir"] == str(Path("E:/dynamat-data"))
        assert data["restricted_dir"] == str(Path("F:/restricted"))
        assert data["lsdyna_exe"] == str(Path("C:/a.exe"))
        assert data["sim_ncpu"] == 16
        # Both views read their own keys back cleanly.
        assert Config.active_overrides() == {
            "data_dir": str(Path("E:/dynamat-data")),
            "restricted_dir": str(Path("F:/restricted")),
        }
        assert Config.sim_ncpu() == 16


# ============================================================================
# Hub-sync opt-in
# ============================================================================

class TestSyncOptIn:
    """Hub sync is off unless this machine's pointer file opts in.

    ``Config.SYNC_ENABLED`` itself is resolved at import from the real
    pointer file, so a lab workstation legitimately has it ``True``; the
    contract is pinned on the loader that feeds it instead.
    """

    def test_absent_key_means_never_chose(self, isolated_pointer):
        assert Config.sync_setting() is None
        assert (config_mod._load_sync_setting() is True) is False

    def test_set_on_and_off_round_trip(self, isolated_pointer):
        Config.set_sync_enabled(True)
        assert Config.sync_setting() is True
        Config.set_sync_enabled(False)
        assert Config.sync_setting() is False

    def test_none_removes_the_key(self, isolated_pointer):
        Config.set_sync_enabled(True)
        Config.set_sync_enabled(None)
        assert "sync_enabled" not in json.loads(
            isolated_pointer.read_text(encoding="utf-8")
        )
        assert Config.sync_setting() is None

    def test_non_boolean_value_is_ignored(self, isolated_pointer):
        # A hand-edited "yes" / 1 must not switch sync on.
        isolated_pointer.parent.mkdir(parents=True, exist_ok=True)
        for bogus in ("true", 1):
            isolated_pointer.write_text(
                json.dumps({"sync_enabled": bogus}) + "\n", encoding="utf-8",
            )
            assert Config.sync_setting() is None

    def test_setting_preserves_sibling_keys(self, isolated_pointer):
        Config.set_path_overrides(data_dir="E:/dynamat-data")
        Config.set_solver_settings(sim_ncpu=16)
        Config.set_sync_enabled(True)
        Config.set_path_overrides(restricted_dir="F:/restricted")

        data = json.loads(isolated_pointer.read_text(encoding="utf-8"))
        assert data["data_dir"] == str(Path("E:/dynamat-data"))
        assert data["sim_ncpu"] == 16
        assert data["sync_enabled"] is True

    def test_hub_remote_configured(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Config, "USER_DATA_DIR", tmp_path)
        # Plain folder, then a repo without a remote, then one with.
        assert Config.hub_remote_configured() is False
        git_dir = tmp_path / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("[core]\n\tbare = false\n", encoding="utf-8")
        assert Config.hub_remote_configured() is False
        (git_dir / "config").write_text(
            '[core]\n\tbare = false\n[remote "origin"]\n\turl = http://hub/x.git\n',
            encoding="utf-8",
        )
        assert Config.hub_remote_configured() is True
