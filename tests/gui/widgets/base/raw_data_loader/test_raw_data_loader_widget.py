"""Unit tests for dynamat.gui.widgets.base.raw_data_loader.raw_data_loader_widget.

``RawDataLoaderWidget`` is the ontology-driven file + column-mapping
composer. Three sections vertically stacked: ``DataFileWidget`` for
file/separator/skip-rows, a one-row-per-required-series mapping
section with column + QUDT unit dropdowns, and a preview table.

Tests use the real session ``ontology_manager`` + ``qudt_manager``
where ontology-driven series discovery is exercised; pure-logic
tests use manual ``required_series`` configs to stay independent of
ontology shape.

Validates that:
- Construction in **manual mode** (``required_series`` set) builds
  one ``_SeriesMapping`` per entry; ``column_combo`` and
  ``unit_combo`` are populated, the column combo starts with the
  "-- Select Column --" placeholder.
- Construction in **ontology mode** (``test_class_uri`` set against
  ``dyn:SHPBCompression``) populates series from the ontology.
- ``_populate_unit_combo`` falls back to a single placeholder when
  no QUDT manager is supplied; with QUDT it lists units for the
  given quantity kind and pre-selects the default unit.
- ``load_file`` happy path: dataframe + file_path stored, column
  combos populated, preview table filled to ``preview_rows``,
  auto-map by name then position.
- ``_auto_map_columns`` name-match priority — when a column matches
  a series' ``key`` (case-insensitive), it's used regardless of
  position.
- ``_auto_map_columns`` position-fallback — unmapped series get
  consecutive remaining columns.
- ``is_mapping_complete`` only returns True when every series has
  a column selection.
- ``get_column_mapping`` / ``get_unit_mapping`` /
  ``get_sampling_interval`` return the documented shapes.
- ``mapping_changed`` signal fires on each combo change with the
  payload ``{column_mapping, unit_mapping, is_complete}``.
- ``data_loaded`` signal fires only when mapping_complete AND
  dataframe is loaded.
- ``data_cleared`` signal fires on file clear or :meth:`clear`.
- ``clear()`` resets dataframe, combos, preview, status labels.
- ``set_default_directory`` propagates to the embedded
  DataFileWidget.
- ``_build_data_payload`` returns the documented eight-key dict.
- ``_normalize_uri`` expands ``unit:`` / ``qkdv:`` prefixes; full
  HTTP URIs pass through.
- ``_extract_unit_symbol`` fallback table covers documented
  symbols; URI extraction handles ``#`` / ``/`` / ``:`` shapes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from dynamat.gui.widgets.base.raw_data_loader.raw_data_loader_config import (
    RawDataLoaderConfig,
)
from dynamat.gui.widgets.base.raw_data_loader.raw_data_loader_widget import (
    RawDataLoaderWidget,
)


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def manual_config() -> RawDataLoaderConfig:
    """Three-series manual config — time + incident + transmitted."""
    return RawDataLoaderConfig(
        required_series=[
            {
                "key": "time",
                "label": "Time",
                "series_type_uri": _DYN + "Time",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/Time",
                "unit": "http://qudt.org/vocab/unit/MilliSEC",
            },
            {
                "key": "incident",
                "label": "Incident",
                "series_type_uri": _DYN + "IncidentPulse",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/Voltage",
                "unit": "http://qudt.org/vocab/unit/V",
            },
            {
                "key": "transmitted",
                "label": "Transmitted",
                "series_type_uri": _DYN + "TransmittedPulse",
                "quantity_kind": "http://qudt.org/vocab/quantitykind/Voltage",
                "unit": "http://qudt.org/vocab/unit/V",
            },
        ],
    )


@pytest.fixture
def widget(qtbot, manual_config, ontology_manager, qudt_manager):
    w = RawDataLoaderWidget(
        config=manual_config,
        ontology_manager=ontology_manager,
        qudt_manager=qudt_manager,
    )
    qtbot.addWidget(w)
    return w


@pytest.fixture
def widget_no_qudt(qtbot, manual_config, ontology_manager):
    w = RawDataLoaderWidget(
        config=manual_config,
        ontology_manager=ontology_manager,
        qudt_manager=None,
    )
    qtbot.addWidget(w)
    return w


@pytest.fixture
def csv_file(tmp_path) -> Path:
    """5-row CSV with documented column order: time / incident / transmitted."""
    p = tmp_path / "data.csv"
    p.write_text(
        "time,incident,transmitted\n"
        "0.000,0.0,0.0\n"
        "0.001,0.5,0.4\n"
        "0.002,1.0,0.8\n"
        "0.003,1.5,1.2\n"
        "0.004,2.0,1.6\n",
        encoding="utf-8",
    )
    return p


# ============================================================================
# Construction — manual mode
# ============================================================================

class TestConstructionManual:

    def test_three_series_mappings_built(self, widget):
        assert len(widget._series_mappings) == 3

    def test_series_keys_in_order(self, widget):
        keys = [sm.key for sm in widget._series_mappings]
        assert keys == ["time", "incident", "transmitted"]

    def test_series_labels(self, widget):
        labels = [sm.label for sm in widget._series_mappings]
        assert labels == ["Time", "Incident", "Transmitted"]

    def test_column_combos_have_placeholder_only(self, widget):
        for sm in widget._series_mappings:
            assert sm.column_combo is not None
            assert sm.column_combo.count() == 1
            assert "Select Column" in sm.column_combo.itemText(0)

    def test_unit_combos_populated_with_qudt(self, widget):
        # With QUDT manager + Voltage quantity kind, incident's unit
        # combo should have multiple entries.
        incident_sm = widget._series_mappings[1]
        assert incident_sm.unit_combo.count() > 1


# ============================================================================
# Construction — ontology mode
# ============================================================================

class TestConstructionOntology:

    def test_builds_from_ontology(self, qtbot, ontology_manager, qudt_manager):
        cfg = RawDataLoaderConfig(test_class_uri=_DYN + "SHPBCompression")
        w = RawDataLoaderWidget(
            config=cfg, ontology_manager=ontology_manager,
            qudt_manager=qudt_manager,
        )
        qtbot.addWidget(w)
        assert len(w._series_mappings) > 0

    def test_ontology_query_failure_yields_empty(
        self, qtbot, manual_config, monkeypatch,
    ):
        # Build a stub ontology_manager whose domain_queries raises
        class _BadOM:
            class _Q:
                def get_raw_series_for_class(self, *a, **kw):
                    raise RuntimeError("synthetic query failure")
            domain_queries = _Q()

        cfg = RawDataLoaderConfig(test_class_uri=_DYN + "SHPBCompression")
        w = RawDataLoaderWidget(
            config=cfg, ontology_manager=_BadOM(), qudt_manager=None,
        )
        qtbot.addWidget(w)
        assert w._series_mappings == []

    def test_optional_laser_row_follows_the_required_rows(self, qtbot, ontology_manager, qudt_manager):
        cfg = RawDataLoaderConfig(test_class_uri=_DYN + "SHPBCompression")
        w = RawDataLoaderWidget(config=cfg, ontology_manager=ontology_manager, qudt_manager=qudt_manager)
        qtbot.addWidget(w)
        rows = [(sm.key, sm.optional) for sm in w._series_mappings]
        assert rows[-1] == ("laser", True)
        assert all(not optional for key, optional in rows[:-1])


class TestOptionalSeries:
    """dyn:hasOptionalRawSeries rows: mapped by name only, not needed for a complete mapping."""

    @pytest.fixture
    def shpb_widget(self, qtbot, ontology_manager, qudt_manager):
        cfg = RawDataLoaderConfig(test_class_uri=_DYN + "SHPBCompression")
        w = RawDataLoaderWidget(config=cfg, ontology_manager=ontology_manager, qudt_manager=qudt_manager)
        qtbot.addWidget(w)
        return w

    def test_three_columns_complete_and_laser_unmapped(self, shpb_widget, csv_file):
        shpb_widget.load_file(csv_file)
        assert shpb_widget.is_mapping_complete()
        assert "laser" not in shpb_widget.get_column_mapping()
        assert "laser" not in shpb_widget.get_unit_mapping()

    def test_laser_column_maps_by_name(self, shpb_widget, tmp_path):
        p = tmp_path / "laser.csv"
        p.write_text("time,incident,transmitted,laser\n0.0,0,0,2.2\n0.001,1,1,0.0\n", encoding="utf-8")
        shpb_widget.load_file(p)
        assert shpb_widget.get_column_mapping()["laser"] == "laser"
        assert shpb_widget.is_mapping_complete()

    def test_an_extra_column_is_not_mapped_to_laser_by_position(self, shpb_widget, tmp_path):
        p = tmp_path / "extra.csv"
        p.write_text("time,incident,transmitted,Channel C\n0.0,0,0,2.2\n0.001,1,1,0.0\n", encoding="utf-8")
        shpb_widget.load_file(p)
        assert "laser" not in shpb_widget.get_column_mapping()


# ============================================================================
# Unit combo population without QUDT
# ============================================================================

class TestUnitComboFallback:

    def test_no_qudt_uses_fallback_default_unit(self, widget_no_qudt):
        # Each series gets a single fallback entry
        for sm in widget_no_qudt._series_mappings:
            assert sm.unit_combo.count() == 1

    def test_no_quantity_kind_uses_default(self, qtbot, ontology_manager, qudt_manager):
        cfg = RawDataLoaderConfig(
            required_series=[{
                "key": "x", "label": "X",
                "series_type_uri": _DYN + "X",
                "quantity_kind": None,  # no QUDT lookup possible
                "unit": "http://qudt.org/vocab/unit/M",
            }],
        )
        w = RawDataLoaderWidget(
            config=cfg, ontology_manager=ontology_manager,
            qudt_manager=qudt_manager,
        )
        qtbot.addWidget(w)
        # Single entry — the default unit
        assert w._series_mappings[0].unit_combo.count() == 1


# ============================================================================
# load_file + auto-map
# ============================================================================

class TestLoadFile:

    def test_file_loaded_populates_dataframe(self, widget, csv_file):
        widget.load_file(csv_file)
        df = widget.get_dataframe()
        assert df is not None
        assert list(df.columns) == ["time", "incident", "transmitted"]
        assert len(df) == 5

    def test_auto_map_by_name(self, widget, csv_file):
        widget.load_file(csv_file)
        mapping = widget.get_column_mapping()
        # All three columns name-match their series keys
        assert mapping == {
            "time": "time",
            "incident": "incident",
            "transmitted": "transmitted",
        }

    def test_auto_map_position_fallback(self, qtbot, ontology_manager, qudt_manager, tmp_path):
        # CSV with columns that DON'T match by name
        p = tmp_path / "data.csv"
        p.write_text(
            "col_a,col_b,col_c\n"
            "0.0,0.1,0.2\n"
            "0.1,0.3,0.4\n",
            encoding="utf-8",
        )
        cfg = RawDataLoaderConfig(
            required_series=[
                {"key": "time", "label": "Time", "series_type_uri": _DYN + "Time",
                 "quantity_kind": None, "unit": None},
                {"key": "v", "label": "V", "series_type_uri": _DYN + "V",
                 "quantity_kind": None, "unit": None},
            ],
        )
        w = RawDataLoaderWidget(
            config=cfg, ontology_manager=ontology_manager,
            qudt_manager=qudt_manager,
        )
        qtbot.addWidget(w)
        w.load_file(p)
        mapping = w.get_column_mapping()
        # Position fallback: first two columns get mapped in order
        assert mapping == {"time": "col_a", "v": "col_b"}

    def test_preview_table_populated(self, widget, csv_file):
        widget.load_file(csv_file)
        # 5 data rows + the configured preview_rows default (10) caps at 5
        assert widget._preview_table.rowCount() == 5
        assert widget._preview_table.columnCount() == 3


# ============================================================================
# is_mapping_complete
# ============================================================================

class TestMappingComplete:

    def test_false_before_file_load(self, widget):
        assert widget.is_mapping_complete() is False

    def test_true_after_full_auto_map(self, widget, csv_file):
        widget.load_file(csv_file)
        assert widget.is_mapping_complete() is True

    def test_false_after_partial_unmap(self, widget, csv_file):
        widget.load_file(csv_file)
        # Reset incident's combo to placeholder
        widget._series_mappings[1].column_combo.setCurrentIndex(0)
        assert widget.is_mapping_complete() is False


# ============================================================================
# Signal contracts
# ============================================================================

class TestSignals:

    def test_mapping_changed_fires_on_combo_change(self, widget, csv_file, qtbot):
        widget.load_file(csv_file)
        # File load already triggered auto-map; further combo change fires too
        with qtbot.waitSignal(widget.mapping_changed, timeout=1000) as blocker:
            widget._series_mappings[0].column_combo.setCurrentIndex(2)
        payload = blocker.args[0]
        assert "column_mapping" in payload
        assert "unit_mapping" in payload
        assert "is_complete" in payload

    def test_data_loaded_fires_when_complete(self, widget, csv_file, qtbot):
        with qtbot.waitSignal(widget.data_loaded, timeout=1000) as blocker:
            widget.load_file(csv_file)
        payload = blocker.args[0]
        # Eight documented keys
        assert set(payload.keys()) >= {
            "dataframe", "column_mapping", "unit_mapping", "file_path",
            "sampling_interval", "total_samples", "separator", "separator_uri",
        }

    def test_data_cleared_fires_on_clear(self, widget, csv_file, qtbot):
        widget.load_file(csv_file)
        with qtbot.waitSignal(widget.data_cleared, timeout=1000):
            widget.clear()


# ============================================================================
# Public accessors
# ============================================================================

class TestPublicAPI:

    def test_get_data_none_before_load(self, widget):
        assert widget.get_data() is None

    def test_get_data_after_load(self, widget, csv_file):
        widget.load_file(csv_file)
        payload = widget.get_data()
        assert payload is not None
        assert payload["total_samples"] == 5

    def test_get_sampling_interval(self, widget, csv_file):
        widget.load_file(csv_file)
        interval = widget.get_sampling_interval()
        # 0.001 step in the CSV
        assert interval == pytest.approx(0.001)

    def test_sampling_interval_none_without_dataframe(self, widget):
        assert widget.get_sampling_interval() is None

    def test_get_unit_mapping_shape(self, widget, csv_file):
        widget.load_file(csv_file)
        units = widget.get_unit_mapping()
        # Each series entry carries {unit, symbol}
        for series_key, value in units.items():
            assert "unit" in value
            assert "symbol" in value

    def test_set_default_directory_propagates(self, widget, tmp_path):
        widget.set_default_directory(tmp_path)
        # Internal cache + propagated to data_file_widget
        assert widget._default_directory == tmp_path
        assert widget._data_file_widget._default_directory == tmp_path


# ============================================================================
# clear
# ============================================================================

class TestClear:

    def test_clear_resets_state(self, widget, csv_file):
        widget.load_file(csv_file)
        widget.clear()
        assert widget.get_dataframe() is None
        for sm in widget._series_mappings:
            # Combos back to placeholder
            assert sm.column_combo.count() == 1
        assert widget._preview_table.rowCount() == 0


# ============================================================================
# _normalize_uri + _extract_unit_symbol
# ============================================================================

class TestNormalizeUri:

    def test_unit_prefix_expands(self):
        assert (
            RawDataLoaderWidget._normalize_uri("unit:MilliM")
            == "http://qudt.org/vocab/unit/MilliM"
        )

    def test_qkdv_prefix_expands(self):
        assert (
            RawDataLoaderWidget._normalize_uri("qkdv:Length")
            == "http://qudt.org/vocab/quantitykind/Length"
        )

    def test_full_uri_passes_through(self):
        full = "http://qudt.org/vocab/unit/MilliM"
        assert RawDataLoaderWidget._normalize_uri(full) == full

    def test_empty_returns_empty(self):
        assert RawDataLoaderWidget._normalize_uri("") == ""

    def test_strips_quotes_and_whitespace(self):
        assert (
            RawDataLoaderWidget._normalize_uri('  "unit:MilliM"  ')
            == "http://qudt.org/vocab/unit/MilliM"
        )


class TestExtractUnitSymbol:

    @pytest.mark.parametrize("local,expected", [
        ("MilliSEC", "ms"),
        ("SEC", "s"),
        ("MicroSEC", "us"),
        ("MegaPA", "MPa"),
        ("GigaPA", "GPa"),
        ("MilliM", "mm"),
        ("V", "V"),
        ("MilliV", "mV"),
        ("KiloN", "kN"),
        ("UNITLESS", "-"),
        ("M-PER-SEC", "m/s"),
    ])
    def test_known_symbols(self, local, expected):
        assert RawDataLoaderWidget._extract_unit_symbol(
            f"http://qudt.org/vocab/unit/{local}",
        ) == expected

    def test_unknown_returns_local_name(self):
        assert (
            RawDataLoaderWidget._extract_unit_symbol(
                "http://qudt.org/vocab/unit/NotARealUnit",
            )
            == "NotARealUnit"
        )

    def test_fragment_uri(self):
        assert RawDataLoaderWidget._extract_unit_symbol("ns#MilliM") == "mm"

    def test_bare_local(self):
        assert RawDataLoaderWidget._extract_unit_symbol("MilliM") == "mm"
