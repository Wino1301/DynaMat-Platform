"""Unit tests for dynamat.gui.view_settings.

The module backs the View menu with a QSettings store: the UI scale
factor (exported to Qt as ``QT_SCALE_FACTOR`` before ``QApplication``
is built) and the main window's geometry blob.

The session-scoped ``isolated_ui_settings`` fixture in ``tests/conftest``
points ``DYNAMAT_SETTINGS_PATH`` at a throwaway INI file, so these tests
read and write real ``QSettings`` without touching the developer's own
preferences.

Validates that:
- ``settings()`` honours the ``DYNAMAT_SETTINGS_PATH`` override.
- ``clamp_ui_scale`` bounds values to the documented range.
- ``load_ui_scale`` round-trips a saved value, falls back to the default
  when nothing is stored, and survives a corrupt entry.
- ``apply_ui_scale_env`` exports ``QT_SCALE_FACTOR`` only when the saved
  scale is non-default (below 1.0 included), and never overrides one
  already in the environment.
- ``child_environment`` strips a scale this process exported but keeps a
  user-supplied one.
- Geometry blobs round-trip through save / load.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtCore import QByteArray, QSettings

from dynamat.gui import view_settings


@pytest.fixture(autouse=True)
def clean_store(isolated_ui_settings):
    """Start every test from an empty settings file and no scale flag."""
    store = view_settings.settings()
    store.clear()
    store.sync()
    view_settings._managed_scale_env = False
    yield
    store = view_settings.settings()
    store.clear()
    store.sync()
    view_settings._managed_scale_env = False


# ============================================================================
# Settings store
# ============================================================================

class TestSettingsStore:

    def test_override_selects_ini_format(self, isolated_ui_settings):
        store = view_settings.settings()
        assert store.format() == QSettings.Format.IniFormat
        # Qt reports paths with '/' on every platform, so compare as paths
        # rather than strings — str(Path) uses '\' on Windows.
        assert Path(store.fileName()) == isolated_ui_settings

    def test_native_store_when_no_override(self, monkeypatch):
        monkeypatch.delenv("DYNAMAT_SETTINGS_PATH", raising=False)
        store = view_settings.settings()
        assert store.organizationName() == view_settings.ORGANIZATION_NAME
        assert store.applicationName() == view_settings.APPLICATION_NAME


# ============================================================================
# UI scale
# ============================================================================

class TestClampUiScale:

    def test_passes_through_in_range(self):
        assert view_settings.clamp_ui_scale(1.5) == 1.5

    def test_clamps_low(self):
        assert view_settings.clamp_ui_scale(0.1) == view_settings.MIN_UI_SCALE

    def test_clamps_high(self):
        assert view_settings.clamp_ui_scale(99.0) == view_settings.MAX_UI_SCALE

    def test_every_preset_is_in_range(self):
        for scale in view_settings.UI_SCALE_CHOICES:
            assert view_settings.clamp_ui_scale(scale) == scale


class TestLoadSaveUiScale:

    def test_default_when_unset(self):
        assert view_settings.load_ui_scale() == view_settings.DEFAULT_UI_SCALE

    def test_round_trip(self):
        view_settings.save_ui_scale(1.75)
        assert view_settings.load_ui_scale() == 1.75

    def test_save_returns_clamped_value(self):
        assert view_settings.save_ui_scale(50.0) == view_settings.MAX_UI_SCALE
        assert view_settings.load_ui_scale() == view_settings.MAX_UI_SCALE

    def test_corrupt_value_falls_back_to_default(self):
        store = view_settings.settings()
        store.setValue("view/ui_scale", "not-a-number")
        store.sync()
        assert view_settings.load_ui_scale() == view_settings.DEFAULT_UI_SCALE


class TestApplyUiScaleEnv:

    def test_no_export_at_default_scale(self):
        env = {}
        assert view_settings.apply_ui_scale_env(env) is None
        assert "QT_SCALE_FACTOR" not in env

    def test_exports_non_default_scale(self):
        view_settings.save_ui_scale(1.5)
        env = {}
        assert view_settings.apply_ui_scale_env(env) == 1.5
        assert env["QT_SCALE_FACTOR"] == "1.5"

    def test_exports_scale_below_default(self):
        # A sub-1.0 preset shrinks the app under a high system scaling.
        view_settings.save_ui_scale(0.75)
        env = {}
        assert view_settings.apply_ui_scale_env(env) == 0.75
        assert env["QT_SCALE_FACTOR"] == "0.75"

    def test_respects_existing_environment_override(self):
        view_settings.save_ui_scale(1.5)
        env = {"QT_SCALE_FACTOR": "2"}
        assert view_settings.apply_ui_scale_env(env) is None
        assert env["QT_SCALE_FACTOR"] == "2"


class TestChildEnvironment:

    def test_strips_scale_this_process_exported(self):
        view_settings.save_ui_scale(1.5)
        env = {}
        view_settings.apply_ui_scale_env(env)
        assert "QT_SCALE_FACTOR" not in view_settings.child_environment(env)

    def test_keeps_user_supplied_scale(self):
        env = {"QT_SCALE_FACTOR": "2"}
        view_settings.apply_ui_scale_env(env)
        assert view_settings.child_environment(env)["QT_SCALE_FACTOR"] == "2"

    def test_copies_rather_than_mutates(self):
        view_settings.save_ui_scale(1.5)
        env = {"KEEP": "yes"}
        view_settings.apply_ui_scale_env(env)
        child = view_settings.child_environment(env)
        assert child["KEEP"] == "yes"
        assert env["QT_SCALE_FACTOR"] == "1.5"  # source left intact


# ============================================================================
# Geometry
# ============================================================================

class TestGeometry:

    def test_none_when_unset(self):
        assert view_settings.load_geometry() is None

    def test_round_trip(self):
        blob = QByteArray(b"\x01\x02\x03")
        view_settings.save_geometry(blob)
        assert view_settings.load_geometry() == blob

    def test_empty_blob_reads_back_as_none(self):
        view_settings.save_geometry(QByteArray())
        assert view_settings.load_geometry() is None
