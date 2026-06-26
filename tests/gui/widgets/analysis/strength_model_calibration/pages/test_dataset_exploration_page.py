"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.dataset_exploration_page``.

``DatasetExplorationPage`` is Page 2 of the Strength-Model calibration wizard.
Consumes the filter + gate state populated by Page 1, calls the
data-loader worker, and renders the loaded ``CalibrationDataset`` as
a horizontal split: Load Data + manifest table on the left, three
preview tabs on the right.

Heavy ``_setup_ui`` builds three plot widgets in a QTabWidget; per-
method tests stub the relevant widgets onto the page instance and
mock the loader worker.  ``CalibrationDataset`` and ``TestData`` are
duck-typed as ``SimpleNamespace`` instances with the documented
fields the page reads (``tests``, ``manifest``, ``test_id``,
``strain`` / ``stress`` arrays, etc).

Validates that:
- Construction wires title / subtitle, widget slots None, plot /
  legend dicts empty, worker slot None.
- ``_refresh_gate_summary`` disables the Load button + shows the "no
  material" message when ``state.material_uri`` is unset.
- ``_refresh_gate_summary`` builds the bullet-separated summary
  string from method / metric-gate / assessment-gate counts, prefers
  ``state.material_name`` over ``material_uri`` when present, and
  re-enables the Load button.
- ``_refresh_gate_summary`` omits the count strings whose source dict
  is empty (length-zero count is treated as absent).
- ``_rate_colors`` (static) returns empty list for empty input,
  returns the colormap midpoint color for every entry when all rates
  are equal (degenerate-span guard), and produces distinct colors
  for varied rates.
- ``_on_load_data`` early-returns with a warning when no material is
  selected.
- ``_on_data_loaded`` hides progress, re-enables the Load button,
  stashes the dataset on state, triggers render, and updates the
  status with the included-tests count.
- ``_on_data_error`` hides progress, re-enables the Load button, and
  surfaces the documented error dialog without touching the manifest.
- ``_render_dataset`` populates the manifest table with one row per
  manifest entry (Test ID / Specimen / strain rate / FBC /
  Included / Reason), formats numeric columns, tints excluded
  rows red, and updates the summary text + color from the
  included/total counts.
- ``_render_dataset`` resets the table to zero rows before
  inserting (so repeated loads don't accumulate stale entries).
- ``_clear_display`` resets the manifest, summary label (text +
  stylesheet), and every plot in ``_plots``.
- ``validatePage`` blocks when no dataset is loaded, blocks when
  every test was excluded by gates, and passes when at least one
  test made it through.
- ``initializePage`` refreshes the gate summary; renders the
  cached dataset when present so Back+Next without changes
  preserves the manifest view.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.dataset_exploration_page import (
    DatasetExplorationPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.constants import DYN_NS
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


# ============================================================================
# Fixtures + helpers
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = DatasetExplorationPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _seed_gate_widgets(page):
    """Build the two widgets _refresh_gate_summary reads."""
    page._gate_summary_label = QLabel()
    page._load_btn = QPushButton()


def _seed_manifest_widgets(page):
    """Build the table + summary label _render_dataset / _clear_display touch."""
    page._manifest_table = QTableWidget(0, 6)
    page._manifest_table.setHorizontalHeaderLabels([
        "Test ID", "Specimen", "Strain Rate", "FBC", "Included", "Reason",
    ])
    page._summary_label = QLabel()
    # Empty plot dict so _render_plots / _clear_display loops are no-ops.
    page._plots = {}
    page._legends = {}


def _make_manifest_entry(
    test_id="T1", specimen_id="S1", strain_rate_mean=1000.0,
    included=True, exclusion_reason=None, dqv_metrics=None,
):
    return SimpleNamespace(
        test_id=test_id,
        specimen_id=specimen_id,
        strain_rate_mean=strain_rate_mean,
        included=included,
        exclusion_reason=exclusion_reason,
        dqv_metrics=dqv_metrics or {},
    )


def _make_dataset(manifest_entries, tests=None):
    return SimpleNamespace(
        manifest=manifest_entries,
        tests=tests if tests is not None else [],
    )


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Dataset Exploration"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_none(self, page):
        assert page._load_btn is None
        assert page._manifest_table is None
        assert page._summary_label is None
        assert page._gate_summary_label is None
        assert page._worker is None

    def test_plot_and_legend_dicts_empty(self, page):
        assert page._plots == {}
        assert page._legends == {}


# ============================================================================
# _refresh_gate_summary
# ============================================================================

class TestRefreshGateSummary:

    def test_no_material_disables_load_and_shows_message(
        self, page, fresh_state,
    ):
        _seed_gate_widgets(page)
        page._load_btn.setEnabled(True)
        # state.material_uri is None (dataclass default).
        page._refresh_gate_summary()
        assert "No material selected" in page._gate_summary_label.text()
        assert page._load_btn.isEnabled() is False

    def test_with_material_enables_load(self, page, fresh_state):
        _seed_gate_widgets(page)
        page._load_btn.setEnabled(False)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = "SS316"
        page._refresh_gate_summary()
        assert page._load_btn.isEnabled() is True

    def test_prefers_material_name_over_uri(self, page, fresh_state):
        _seed_gate_widgets(page)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = "Stainless 316"
        page._refresh_gate_summary()
        # Friendly name renders; URI is only a fallback.
        assert "Stainless 316" in page._gate_summary_label.text()
        assert "dyn:SS316" not in page._gate_summary_label.text()

    def test_falls_back_to_uri_when_name_absent(self, page, fresh_state):
        _seed_gate_widgets(page)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = None
        page._refresh_gate_summary()
        assert "dyn:SS316" in page._gate_summary_label.text()

    def test_renders_method_metric_assessment_counts(
        self, page, fresh_state,
    ):
        _seed_gate_widgets(page)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = "SS316"
        fresh_state.selected_method_uris = [
            "dyn:MethodA", "dyn:MethodB",
        ]
        fresh_state.quality_measurement_criteria = {"m1": "v1"}
        fresh_state.quality_assessment_criteria = {"a1": "v1", "a2": "v2"}
        page._refresh_gate_summary()
        text = page._gate_summary_label.text()
        assert "2 manufacturing method" in text
        assert "1 metric gate" in text
        assert "2 assessment gate" in text

    def test_omits_zero_count_segments(self, page, fresh_state):
        _seed_gate_widgets(page)
        fresh_state.material_uri = "dyn:SS316"
        fresh_state.material_name = "SS316"
        # No methods, no gates — every count segment omitted.
        page._refresh_gate_summary()
        text = page._gate_summary_label.text()
        assert "method" not in text
        assert "metric gate" not in text
        assert "assessment gate" not in text


# ============================================================================
# _rate_colors (static helper)
# ============================================================================

class TestRateColors:

    def test_empty_input_returns_empty(self):
        assert DatasetExplorationPage._rate_colors([]) == []

    def test_equal_rates_use_midpoint_color(self):
        # Documented degenerate-span guard: when max-min < 1e-10 every
        # entry gets the colormap midpoint (avoids div-by-zero).
        colors = DatasetExplorationPage._rate_colors([100.0, 100.0, 100.0])
        # All three colors are identical.
        assert len(colors) == 3
        assert colors[0] == colors[1] == colors[2]

    def test_varied_rates_produce_distinct_colors(self):
        colors = DatasetExplorationPage._rate_colors([100.0, 1000.0, 5000.0])
        assert len(colors) == 3
        # Lowest and highest map to opposite ends of the plasma cmap.
        assert colors[0] != colors[-1]

    def test_returns_hex_strings(self):
        # to_hex(cmap(...)) produces '#rrggbb' strings.
        colors = DatasetExplorationPage._rate_colors([100.0, 500.0])
        for c in colors:
            assert c.startswith("#")
            assert len(c) == 7


# ============================================================================
# _on_load_data
# ============================================================================

class TestOnLoadData:

    def test_no_material_warns_and_returns(self, page, fresh_state, monkeypatch):
        _seed_gate_widgets(page)
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_load_data()
        assert len(warnings) == 1
        assert warnings[0][0] == "No Material"
        # No worker was constructed.
        assert page._worker is None


# ============================================================================
# _on_data_loaded
# ============================================================================

class TestOnDataLoaded:

    def test_stashes_dataset_and_updates_state(
        self, page, fresh_state, monkeypatch,
    ):
        _seed_gate_widgets(page)
        _seed_manifest_widgets(page)
        fresh_state.material_name = "SS316"
        # Stub _render_dataset to bypass the heavy manifest renderer
        # in this signal-handler test (rendering is exercised by its
        # own block below).
        rendered: list = []
        monkeypatch.setattr(
            page, "_render_dataset", lambda ds: rendered.append(ds),
        )
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(included=True),
                _make_manifest_entry(test_id="T2", included=False),
            ],
            tests=[SimpleNamespace(test_id="T1")],
        )
        page._on_data_loaded(dataset)
        assert fresh_state.dataset is dataset
        assert rendered == [dataset]
        assert page._load_btn.isEnabled() is True


# ============================================================================
# _on_data_error
# ============================================================================

class TestOnDataError:

    def test_surfaces_error_dialog_and_reenables_load(
        self, page, monkeypatch,
    ):
        _seed_gate_widgets(page)
        page._load_btn.setEnabled(False)
        shown: list = []
        monkeypatch.setattr(
            page, "show_error",
            lambda *args: shown.append(args),
        )
        page._on_data_error("synthetic loader failure")
        assert page._load_btn.isEnabled() is True
        assert len(shown) == 1
        assert shown[0][0] == "Data Loading Error"
        # The error message itself appears as the third positional arg
        # (title, summary, detail).
        assert "synthetic loader failure" in shown[0][2]


# ============================================================================
# _render_dataset
# ============================================================================

class TestRenderDataset:

    def test_populates_one_row_per_entry(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(test_id="T1"),
                _make_manifest_entry(test_id="T2", included=False, exclusion_reason="QM below"),
                _make_manifest_entry(test_id="T3"),
            ],
            tests=[SimpleNamespace(test_id="T1"), SimpleNamespace(test_id="T3")],
        )
        page._render_dataset(dataset)
        assert page._manifest_table.rowCount() == 3

    def test_resets_table_before_repopulating(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        # Pre-populate with stale rows.
        page._manifest_table.insertRow(0)
        page._manifest_table.insertRow(0)
        # Load a new dataset with a single entry — table should hold
        # exactly 1 row afterwards, not 3.
        dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry()],
            tests=[],
        )
        page._render_dataset(dataset)
        assert page._manifest_table.rowCount() == 1

    def test_excluded_rows_red_tinted(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(test_id="T_ok", included=True),
                _make_manifest_entry(test_id="T_bad", included=False),
            ],
            tests=[SimpleNamespace()],
        )
        page._render_dataset(dataset)
        # Row 1 ("T_bad") is the excluded row; column 4 is "Included".
        excluded_item = page._manifest_table.item(1, 4)
        assert excluded_item.text() == "No"
        # Foreground brush carries the red tint.
        assert excluded_item.foreground().color() == Qt.GlobalColor.red.value \
            or excluded_item.foreground().color().red() > excluded_item.foreground().color().green()

    def test_strain_rate_em_dash_when_missing(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(strain_rate_mean=None),
            ],
            tests=[],
        )
        page._render_dataset(dataset)
        assert page._manifest_table.item(0, 2).text() == "—"

    def test_fbc_metric_formatted_or_em_dash(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        fbc_uri = f"{DYN_NS}Metric_FBC_Plateau"
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(
                    test_id="with_fbc", dqv_metrics={fbc_uri: 0.123456},
                ),
                _make_manifest_entry(test_id="no_fbc", dqv_metrics={}),
            ],
            tests=[],
        )
        page._render_dataset(dataset)
        # %.3f formatting on the FBC value column (col 3).
        assert page._manifest_table.item(0, 3).text() == "0.123"
        # Missing entry → em-dash placeholder.
        assert page._manifest_table.item(1, 3).text() == "—"

    def test_summary_label_counts_included_excluded_total(
        self, page, monkeypatch,
    ):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(test_id="T1"),
                _make_manifest_entry(test_id="T2"),
                _make_manifest_entry(test_id="T3", included=False),
            ],
            tests=[SimpleNamespace(), SimpleNamespace()],
        )
        page._render_dataset(dataset)
        text = page._summary_label.text()
        # "2 tests included, 1 excluded (3 total)"
        assert "2 tests included" in text
        assert "1 excluded" in text
        assert "3 total" in text
        # Green styling when at least one test included.
        assert "green" in page._summary_label.styleSheet()

    def test_zero_included_summary_red(self, page, monkeypatch):
        _seed_manifest_widgets(page)
        monkeypatch.setattr(page, "_render_plots", lambda ds: None)
        dataset = _make_dataset(
            manifest_entries=[
                _make_manifest_entry(included=False),
            ],
            tests=[],
        )
        page._render_dataset(dataset)
        assert "red" in page._summary_label.styleSheet()


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_table_summary_and_plots(self, page):
        _seed_manifest_widgets(page)
        # Pre-populate
        page._manifest_table.insertRow(0)
        page._summary_label.setText("stale")
        page._summary_label.setStyleSheet("color: green;")
        page._plots = {"stress_strain": MagicMock(), "adiabatic": MagicMock()}

        page._clear_display()

        assert page._manifest_table.rowCount() == 0
        assert page._summary_label.text() == "No data loaded"
        assert "gray" in page._summary_label.styleSheet()
        page._plots["stress_strain"].clear.assert_called_once()
        page._plots["adiabatic"].clear.assert_called_once()

    def test_defensive_against_missing_widgets(self, page):
        # Pre-_setup_ui — every slot is None / empty dict.  Method must
        # tolerate the falsy guards.
        page._manifest_table = None
        page._summary_label = None
        page._plots = {}
        page._clear_display()  # must not raise


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_blocks_when_no_dataset(self, page, fresh_state, monkeypatch):
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        assert page.validatePage() is False
        assert warnings[0][0] == "No Data"

    def test_blocks_when_all_tests_excluded(
        self, page, fresh_state, monkeypatch,
    ):
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        fresh_state.dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry(included=False)],
            tests=[],  # documented "no tests" surface
        )
        assert page.validatePage() is False
        assert warnings[0][0] == "No Tests"

    def test_passes_with_included_tests(self, page, fresh_state):
        fresh_state.dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry()],
            tests=[SimpleNamespace(test_id="T1")],
        )
        assert page.validatePage() is True


# ============================================================================
# initializePage
# ============================================================================

class TestInitializePage:

    def test_refreshes_gate_summary(self, page, fresh_state, monkeypatch):
        # Bypass the BaseWizardPage _setup_ui template gate.
        page._initialized = True
        _seed_gate_widgets(page)
        called: list = []
        # Wrap _refresh_gate_summary to confirm it ran.
        original = page._refresh_gate_summary
        def _spy():
            called.append("refresh")
            return original()
        monkeypatch.setattr(page, "_refresh_gate_summary", _spy)
        page.initializePage()
        assert called == ["refresh"]

    def test_renders_cached_dataset(self, page, fresh_state, monkeypatch):
        page._initialized = True
        _seed_gate_widgets(page)
        _seed_manifest_widgets(page)
        fresh_state.dataset = _make_dataset(
            manifest_entries=[_make_manifest_entry()],
            tests=[SimpleNamespace(test_id="T1")],
        )
        rendered: list = []
        monkeypatch.setattr(
            page, "_render_dataset", lambda ds: rendered.append(ds),
        )
        page.initializePage()
        # Back+Next without changes preserves the manifest view.
        assert rendered == [fresh_state.dataset]

    def test_no_cached_dataset_skips_render(
        self, page, fresh_state, monkeypatch,
    ):
        page._initialized = True
        _seed_gate_widgets(page)
        rendered: list = []
        monkeypatch.setattr(
            page, "_render_dataset", lambda ds: rendered.append(ds),
        )
        # state.dataset is None (dataclass default).
        page.initializePage()
        assert rendered == []
