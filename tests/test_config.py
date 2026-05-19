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
- ``QUDT_CACHE_DIR`` sits under ``ONTOLOGY_DIR / 'qudt' / 'cache'``.
- ``PROJECT_ROOT`` resolves to the repo root (carries ``src/`` +
  ``pyproject.toml``).
- ``USER_DATA_DIR`` and its four subdirectory paths (specimens,
  elastic, individuals, calibration) sit under
  ``USER_DATA_ROOT`` per the documented layout.
- ``VERSION`` is re-exported from ``__version__`` (matches the
  module-level string).
- ``APP_NAME`` is ``"dynamat"`` (platformdirs application key).
- Numeric / boolean defaults match the documented values:
  ``MIN_CONSENSUS_TESTS=3``, ``CONSENSUS_TRIGGER_INTERVAL=5``,
  ``PLOT_BACKEND="matplotlib"``, ``USE_METADATA_CACHE=True``,
  ``USE_SCHEMA_CACHE=True``.
- ``ensure_directories`` is idempotent and creates the documented
  six target directories under a monkeypatched ``USER_DATA_DIR``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dynamat import config as config_mod
from dynamat.__version__ import __version__ as MODULE_VERSION
from dynamat.config import Config, config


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
        "QUDT_CACHE_DIR", "USER_DATA_ROOT", "USER_DATA_DIR",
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

    def test_qudt_cache_dir_under_ontology_dir(self):
        assert Config.QUDT_CACHE_DIR == Config.ONTOLOGY_DIR / "qudt" / "cache"

    def test_user_data_dir_under_root(self):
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
            "PROJECT_ROOT", "ONTOLOGY_DIR", "QUDT_CACHE_DIR",
            "USER_DATA_ROOT", "USER_DATA_DIR", "SPECIMENS_DIR",
            "ELASTIC_DIR", "USER_INDIVIDUALS_DIR", "CALIBRATION_DIR",
        ):
            assert isinstance(getattr(Config, attr), Path)


# ============================================================================
# Versioning
# ============================================================================

class TestVersioning:

    def test_version_matches_module_constant(self):
        assert Config.VERSION == MODULE_VERSION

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
            "QUDT_CACHE_DIR": tmp_path / "qudt_cache",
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
            "QUDT_CACHE_DIR": tmp_path / "qudt_cache",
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
