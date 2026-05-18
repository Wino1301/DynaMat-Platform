"""Unit tests for dynamat.gui.widgets.base.raw_data_loader.raw_data_loader_config.

``RawDataLoaderConfig`` is a pure dataclass with a ``__post_init__``
validator that enforces "at least one of ``test_class_uri`` or
``required_series`` is set" and provides a default
``separator_options`` list when the caller omits it.

Validates that:
- Construction requires at least one of the two source modes;
  passing neither raises ``ValueError`` referencing both option
  names.
- Ontology-driven mode (``test_class_uri`` only) is valid and leaves
  ``required_series`` as ``None``.
- Manual mode (``required_series`` only) is valid and leaves
  ``test_class_uri`` as ``None``.
- Both modes set simultaneously is permitted (the widget decides
  which to honour at runtime).
- ``file_filters`` default is the four-filter Qt string (CSV / Text
  / Excel / All Files).
- ``default_directory`` defaults to ``None``.
- ``preview_rows`` defaults to ``10`` and round-trips overrides.
- ``separator_options`` defaults to the documented four-pair list
  (Comma / Tab / Semicolon / Space) when omitted; explicit overrides
  pass through verbatim.
- Per-instance independence of the ``separator_options`` default —
  mutating one instance's list must not leak into another's.
"""

from pathlib import Path

import pytest

from dynamat.gui.widgets.base.raw_data_loader.raw_data_loader_config import (
    RawDataLoaderConfig,
)


# ============================================================================
# __post_init__ validation
# ============================================================================

class TestPostInitValidation:

    def test_both_none_raises_value_error(self):
        with pytest.raises(ValueError, match="test_class_uri or required_series"):
            RawDataLoaderConfig()

    def test_test_class_uri_only_is_valid(self):
        cfg = RawDataLoaderConfig(test_class_uri="dyn:SHPBCompression")
        assert cfg.test_class_uri == "dyn:SHPBCompression"
        assert cfg.required_series is None

    def test_required_series_only_is_valid(self):
        series = [{"key": "time", "label": "Time", "default_column": "time",
                   "quantity_kind": "qkdv:Time", "unit": "unit:MilliSEC"}]
        cfg = RawDataLoaderConfig(required_series=series)
        assert cfg.required_series == series
        assert cfg.test_class_uri is None

    def test_both_set_is_permitted(self):
        cfg = RawDataLoaderConfig(
            test_class_uri="dyn:SHPBCompression",
            required_series=[{"key": "time"}],
        )
        assert cfg.test_class_uri == "dyn:SHPBCompression"
        assert cfg.required_series == [{"key": "time"}]


# ============================================================================
# Defaults
# ============================================================================

class TestDefaults:

    def test_file_filters_default(self):
        cfg = RawDataLoaderConfig(test_class_uri="dyn:Test")
        assert "*.csv" in cfg.file_filters
        assert "*.txt" in cfg.file_filters
        assert "*.xlsx" in cfg.file_filters
        assert "*" in cfg.file_filters  # "All Files (*)"

    def test_default_directory_default(self):
        cfg = RawDataLoaderConfig(test_class_uri="dyn:Test")
        assert cfg.default_directory is None

    def test_preview_rows_default(self):
        cfg = RawDataLoaderConfig(test_class_uri="dyn:Test")
        assert cfg.preview_rows == 10


# ============================================================================
# Overrides
# ============================================================================

class TestOverrides:

    def test_file_filters_override(self):
        cfg = RawDataLoaderConfig(
            test_class_uri="dyn:Test",
            file_filters="JSON (*.json)",
        )
        assert cfg.file_filters == "JSON (*.json)"

    def test_default_directory_override(self):
        cfg = RawDataLoaderConfig(
            test_class_uri="dyn:Test",
            default_directory=Path("/data"),
        )
        assert cfg.default_directory == Path("/data")

    def test_preview_rows_override(self):
        cfg = RawDataLoaderConfig(test_class_uri="dyn:Test", preview_rows=25)
        assert cfg.preview_rows == 25


# ============================================================================
# separator_options default factory
# ============================================================================

class TestSeparatorOptions:

    def test_default_is_four_entries(self):
        cfg = RawDataLoaderConfig(test_class_uri="dyn:Test")
        assert len(cfg.separator_options) == 4

    def test_default_pairs_match_documented_set(self):
        cfg = RawDataLoaderConfig(test_class_uri="dyn:Test")
        # Display name → separator value
        as_dict = dict(cfg.separator_options)
        assert as_dict["Comma (,)"] == ","
        assert as_dict["Tab (\\t)"] == "\t"
        assert as_dict["Semicolon (;)"] == ";"
        assert as_dict["Space"] == " "

    def test_explicit_override_passes_through(self):
        custom = [("Pipe", "|")]
        cfg = RawDataLoaderConfig(
            test_class_uri="dyn:Test",
            separator_options=custom,
        )
        assert cfg.separator_options == [("Pipe", "|")]

    def test_per_instance_independence(self):
        """Mutating one instance's default list must not leak into another."""
        a = RawDataLoaderConfig(test_class_uri="dyn:Test")
        b = RawDataLoaderConfig(test_class_uri="dyn:Test")
        a.separator_options.append(("Pipe", "|"))
        assert ("Pipe", "|") not in b.separator_options
