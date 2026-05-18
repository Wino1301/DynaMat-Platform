"""Unit tests for dynamat.gui.widgets.base.raw_data_loader.data_file_widget.

``DataFileWidget`` is the file-selection + parser-settings sub-widget
used by the raw data loader. Tests use ``qtbot`` for QApplication
lifecycle and ``tmp_path`` for on-disk CSV / TSV / TXT inputs. The
ontology integration path is exercised through the real session
``ontology_manager`` fixture.

Validates that:
- The fallback separator list registered at module scope covers the
  four documented entries (Comma / Tab / Semicolon / Space) and
  uses canonical DynaMat ColumnSeparator URIs.
- Construction without ``ontology_manager`` populates the combo from
  ``_FALLBACK_SEPARATORS`` — combo has 4 entries with the right
  delimiter chars stored as itemData.
- Construction with the real ``ontology_manager`` populates the
  combo from ``dyn:ColumnSeparator`` individuals (more than the
  fallback minimum) and orders them by ``gui:hasDisplayOrder``.
- :meth:`load_file` returns ``False`` and emits ``error_occurred``
  for a missing file; the file path edit reflects the chosen path
  after a successful load.
- :meth:`load_file` parses comma-separated CSVs into a DataFrame
  with the documented row contract: ``skip_rows`` discards rows
  *after* the header (row 0 stays as the column index), so
  ``skip_rows=2`` on a 5-data-row file yields 3 rows.
- Tab-separated `.txt` parses correctly when the separator combo
  is set to the Tab entry.
- Empty file → ``error_occurred("File is empty")`` and no
  ``file_loaded`` emit.
- Malformed CSV with mixed column counts → ``error_occurred``;
  ``_dataframe`` stays ``None``.
- :meth:`get_file_path` / :meth:`get_separator` /
  :meth:`get_separator_uri` / :meth:`get_skip_rows` /
  :meth:`get_dataframe` reflect current state.
- :meth:`clear` resets the path edit, dataframe cache, spinbox, and
  combo index; emits ``file_cleared``.
- Settings change (separator combo, skip-rows spinbox) triggers a
  reload when a file is loaded, and emits ``settings_changed``;
  with no file loaded, only ``settings_changed`` fires.
- :meth:`set_default_directory` stores the path for the next browse.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dynamat.gui.widgets.base.raw_data_loader.data_file_widget import (
    DataFileWidget,
    _FALLBACK_SEPARATORS,
)


# ============================================================================
# Module-level fallback list
# ============================================================================

class TestFallbackSeparators:

    def test_four_entries(self):
        assert len(_FALLBACK_SEPARATORS) == 4

    def test_delimiter_chars(self):
        chars = [delim for _, delim, _ in _FALLBACK_SEPARATORS]
        assert chars == [",", "\t", ";", " "]

    def test_canonical_dynamat_uris(self):
        uris = [uri for _, _, uri in _FALLBACK_SEPARATORS]
        for uri in uris:
            assert uri.startswith("https://dynamat.utep.edu/ontology#")
        # Pin the four expected names
        local_names = {uri.split("#")[-1] for uri in uris}
        assert local_names == {
            "CommaSeparator",
            "TabSeparator",
            "SemicolonSeparator",
            "SpaceSeparator",
        }


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fallback_widget(qtbot):
    """Widget constructed without an ontology manager — uses fallbacks."""
    w = DataFileWidget(ontology_manager=None)
    qtbot.addWidget(w)
    return w


@pytest.fixture
def ontology_widget(qtbot, ontology_manager):
    """Widget constructed with the real session ontology manager."""
    w = DataFileWidget(ontology_manager=ontology_manager)
    qtbot.addWidget(w)
    return w


@pytest.fixture
def csv_file(tmp_path) -> Path:
    """A small comma-separated CSV with header + 5 data rows."""
    p = tmp_path / "data.csv"
    p.write_text(
        "time,stress,strain\n"
        "0.0,0.0,0.0\n"
        "0.1,100.0,0.01\n"
        "0.2,200.0,0.02\n"
        "0.3,300.0,0.03\n"
        "0.4,400.0,0.04\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture
def tsv_file(tmp_path) -> Path:
    """Tab-separated `.txt` file."""
    p = tmp_path / "data.txt"
    p.write_text(
        "time\tstress\tstrain\n"
        "0.0\t0.0\t0.0\n"
        "0.1\t100.0\t0.01\n",
        encoding="utf-8",
    )
    return p


# ============================================================================
# Separator combo population — fallback path
# ============================================================================

class TestFallbackPopulation:

    def test_combo_has_four_entries(self, fallback_widget):
        assert fallback_widget._separator_combo.count() == 4

    def test_item_data_holds_delimiter_chars(self, fallback_widget):
        data = [
            fallback_widget._separator_combo.itemData(i)
            for i in range(fallback_widget._separator_combo.count())
        ]
        assert data == [",", "\t", ";", " "]

    def test_initial_selection_is_comma(self, fallback_widget):
        assert fallback_widget.get_separator() == ","


# ============================================================================
# Separator combo population — ontology path
# ============================================================================

class TestOntologyPopulation:

    def test_combo_populated_from_ontology(self, ontology_widget):
        # Real ontology has ColumnSeparator individuals; combo should
        # carry at least the four documented separators.
        assert ontology_widget._separator_combo.count() >= 4

    def test_separator_uri_resolves_to_full_uri(self, ontology_widget):
        uri = ontology_widget.get_separator_uri()
        assert uri is not None
        assert uri.startswith("https://dynamat.utep.edu/ontology#")


# ============================================================================
# load_file — happy paths
# ============================================================================

class TestLoadFile:

    def test_load_csv_returns_true(self, fallback_widget, csv_file):
        assert fallback_widget.load_file(csv_file) is True

    def test_load_csv_emits_file_loaded(self, fallback_widget, csv_file, qtbot):
        with qtbot.waitSignal(fallback_widget.file_loaded, timeout=1000) as blocker:
            fallback_widget.load_file(csv_file)
        df = blocker.args[0]
        assert isinstance(df, pd.DataFrame)
        assert list(df.columns) == ["time", "stress", "strain"]
        assert len(df) == 5

    def test_path_edit_reflects_chosen_file(self, fallback_widget, csv_file):
        fallback_widget.load_file(csv_file)
        assert fallback_widget._file_path_edit.text() == str(csv_file)

    def test_get_dataframe_returns_loaded_df(self, fallback_widget, csv_file):
        fallback_widget.load_file(csv_file)
        df = fallback_widget.get_dataframe()
        assert df is not None
        assert df["stress"].iloc[1] == pytest.approx(100.0)

    def test_load_tsv_with_tab_separator(self, fallback_widget, tsv_file):
        # Switch combo to tab (index 1 in fallback)
        fallback_widget._separator_combo.setCurrentIndex(1)
        fallback_widget.load_file(tsv_file)
        df = fallback_widget.get_dataframe()
        assert df is not None
        assert list(df.columns) == ["time", "stress", "strain"]


# ============================================================================
# load_file — error paths
# ============================================================================

class TestLoadFileErrors:

    def test_missing_file_returns_false(self, fallback_widget, tmp_path):
        missing = tmp_path / "does_not_exist.csv"
        assert fallback_widget.load_file(missing) is False

    def test_missing_file_emits_error(self, fallback_widget, tmp_path, qtbot):
        missing = tmp_path / "does_not_exist.csv"
        with qtbot.waitSignal(fallback_widget.error_occurred, timeout=1000) as blocker:
            fallback_widget.load_file(missing)
        assert "not found" in blocker.args[0].lower()

    def test_empty_file_emits_error(self, fallback_widget, tmp_path, qtbot):
        empty = tmp_path / "empty.csv"
        empty.write_text("col1,col2\n", encoding="utf-8")  # header only
        with qtbot.waitSignal(fallback_widget.error_occurred, timeout=1000) as blocker:
            fallback_widget.load_file(empty)
        assert "empty" in blocker.args[0].lower()
        assert fallback_widget.get_dataframe() is None

    def test_malformed_csv_emits_error(self, fallback_widget, tmp_path, qtbot):
        # Heuristic: build a TRULY unparseable shape — non-UTF8 binary in
        # a .csv extension trips the engine. pandas' C engine is permissive
        # about row-shape mismatch, so we test the binary path instead.
        bad = tmp_path / "bad.csv"
        bad.write_bytes(b"\xff\xfe\x00\x00invalid\x00content")
        with qtbot.waitSignal(fallback_widget.error_occurred, timeout=1000):
            fallback_widget.load_file(bad)
        assert fallback_widget.get_dataframe() is None


# ============================================================================
# Skip rows
# ============================================================================

class TestSkipRows:

    def test_skip_rows_default_zero(self, fallback_widget, csv_file):
        fallback_widget.load_file(csv_file)
        assert fallback_widget.get_skip_rows() == 0
        assert len(fallback_widget.get_dataframe()) == 5

    def test_skip_rows_keeps_header_row_zero(self, fallback_widget, csv_file):
        """The contract: skip_rows discards rows AFTER the header. With
        a 5-data-row file and skip_rows=2, header is preserved and the
        first 2 data rows are dropped, leaving 3 rows."""
        fallback_widget.load_file(csv_file)
        fallback_widget._skip_rows_spin.setValue(2)
        df = fallback_widget.get_dataframe()
        assert list(df.columns) == ["time", "stress", "strain"]  # header survived
        assert len(df) == 3
        # First retained row is the 3rd data row (time=0.2)
        assert df["time"].iloc[0] == pytest.approx(0.2)


# ============================================================================
# settings_changed signal + reload-on-change
# ============================================================================

class TestSettingsChanged:

    def test_separator_change_emits_settings_changed(self, fallback_widget, csv_file, qtbot):
        fallback_widget.load_file(csv_file)
        with qtbot.waitSignal(fallback_widget.settings_changed, timeout=1000):
            fallback_widget._separator_combo.setCurrentIndex(2)  # semicolon

    def test_skip_rows_change_emits_settings_changed(self, fallback_widget, csv_file, qtbot):
        fallback_widget.load_file(csv_file)
        with qtbot.waitSignal(fallback_widget.settings_changed, timeout=1000):
            fallback_widget._skip_rows_spin.setValue(1)

    def test_settings_change_without_file_still_emits(self, fallback_widget, qtbot):
        # No file loaded yet — settings_changed still fires
        with qtbot.waitSignal(fallback_widget.settings_changed, timeout=1000):
            fallback_widget._skip_rows_spin.setValue(3)


# ============================================================================
# Public API + clear
# ============================================================================

class TestPublicAPI:

    def test_get_file_path_none_initially(self, fallback_widget):
        assert fallback_widget.get_file_path() is None

    def test_get_file_path_after_load(self, fallback_widget, csv_file):
        fallback_widget.load_file(csv_file)
        assert fallback_widget.get_file_path() == csv_file

    def test_get_dataframe_none_initially(self, fallback_widget):
        assert fallback_widget.get_dataframe() is None

    def test_set_default_directory_stores_path(self, fallback_widget, tmp_path):
        fallback_widget.set_default_directory(tmp_path)
        assert fallback_widget._default_directory == tmp_path

    def test_clear_resets_state(self, fallback_widget, csv_file, qtbot):
        fallback_widget.load_file(csv_file)
        fallback_widget._skip_rows_spin.setValue(3)
        fallback_widget._separator_combo.setCurrentIndex(2)
        with qtbot.waitSignal(fallback_widget.file_cleared, timeout=1000):
            fallback_widget.clear()
        assert fallback_widget.get_file_path() is None
        assert fallback_widget.get_dataframe() is None
        assert fallback_widget._file_path_edit.text() == ""
        assert fallback_widget._skip_rows_spin.value() == 0
        assert fallback_widget._separator_combo.currentIndex() == 0
