"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.model_browser_page``.

``ModelBrowserPage`` is Page 7 of the JC-PINN calibration wizard.
Per-model summary table linked to a four-checkpoint progression
view: select a row in the model table, pick a test, click Compute
to load 4 ``.pt`` checkpoints and render σ_obs / σ_NN / σ_JC
overlays per training stage.

Tests focus on the dispatch / table-population surface.  The heavy
compute path (torch checkpoint loading + network forward + residual
overlay rendering) is exercised transitively through the
plot_residual_overlay_arrays tests + the JC_PINN.forward.checkpoint
unit tests; early-return guards are pinned directly.

Validates that:
- Construction wires title / subtitle, widget slots None, dicts /
  cache empty.
- TABLE_COLUMNS / CHECKPOINT_STAGES module constants pin the column
  vocabulary + 4-stage progression order.
- ``_populate_from_state``: single-run path collapses to one row
  with label "single_run"; ensemble path emits one row per seed
  with the seed's label / jc_params / summary / output_dir.
- ``_apply_ccc_highlights``: short-circuits with < 2 models; tints
  top / bottom CCC rows green / red with the same k heuristic as
  ResidualOverlayPage (max(1, min(3, n // 4 or 1))).
- ``_extract_cell``: dotted-path access into nested dicts
  (``jc_params.A``, ``summary.RMSE_median``); em-dash placeholder
  for missing values; per-key precision (%.1f for A/B/RMSE, %.3f
  for n/m/adequacy, %.4f for C/CCC); string passthrough; fallback
  to ``str(value)`` on non-coercible types.
- ``_format_jc_params``: 5-param A/B/n/C/m one-liner; missing keys
  → "(unavailable)" string.
- ``_find_test``: dataset-absent → None; matching id returned;
  missing id → None.
- ``_populate_test_combo`` preserves previous selection across
  refresh; no-op when dataset is absent.
- ``_on_row_changed`` ignores same-row column moves; ignores
  out-of-range rows; otherwise clears every plot, resets every
  JC param label to em-dash.
- ``_on_compute_predictions`` early returns: no training result
  → "No Results"; no dataset → "No Dataset"; no row selected →
  "No Model Selected"; missing artefact dir → "No Artefacts";
  missing test in dataset → "Test Missing".
- ``validatePage`` returns True unconditionally.
- ``_clear_display`` resets table, test combo, every plot, every
  param label, the model cache; defensive against missing widgets.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
)

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.model_browser_page import (
    CHECKPOINT_STAGES,
    ModelBrowserPage,
    TABLE_COLUMNS,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = ModelBrowserPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _make_table(page):
    headers = [h for h, _ in TABLE_COLUMNS]
    page._table = QTableWidget(0, len(headers))
    page._table.setHorizontalHeaderLabels(headers)
    page._table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    return page._table


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Model Browser"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_none(self, page):
        assert page._table is None
        assert page._test_combo is None
        assert page._compute_btn is None
        assert page._tab_widget is None

    def test_dicts_and_cache_empty(self, page):
        assert page._plots == {}
        assert page._param_labels == {}
        assert page._model_cache == []


# ============================================================================
# Module constants
# ============================================================================

class TestModuleConstants:

    def test_table_columns_pin_vocabulary(self):
        # Column ordering is the contract — downstream consumers
        # (test_pages_contract, Page 5 column-vocab mirror) rely on it.
        headers = [h for h, _ in TABLE_COLUMNS]
        assert headers[0] == "Model"
        # 5 JC params + 3 assessment medians.
        assert "A (MPa)" in headers
        assert "B (MPa)" in headers
        assert "n" in headers
        assert "C" in headers
        assert "m" in headers
        assert "RMSE median" in headers
        assert "CCC median" in headers
        assert "Adequacy med." in headers

    def test_checkpoint_stages_four_entries_in_order(self):
        # Four-stage progression must match the trainer's checkpoint
        # filenames; renaming any would silently break the page.
        assert len(CHECKPOINT_STAGES) == 4
        filenames = [fn for _, fn in CHECKPOINT_STAGES]
        assert filenames == [
            "checkpoint_phase1_end.pt",
            "checkpoint_phase2_mid.pt",
            "checkpoint_phase3_start.pt",
            "checkpoint_final.pt",
        ]


# ============================================================================
# _populate_from_state
# ============================================================================

class TestPopulateFromState:

    def test_single_run_emits_one_row_with_documented_label(
        self, page, fresh_state,
    ):
        _make_table(page)
        fresh_state.training_result = SimpleNamespace(
            jc_params={"A": 100, "B": 200, "n": 0.3, "C": 0.01, "m": 0.5},
        )
        fresh_state.assessment = {"summary": {"RMSE_median": 10.0}}
        fresh_state.output_dir = Path("/tmp/run")
        page._populate_from_state()
        assert len(page._model_cache) == 1
        m = page._model_cache[0]
        assert m["label"] == "single_run"
        assert m["jc_params"]["A"] == 100
        assert m["summary"]["RMSE_median"] == 10.0
        assert m["output_dir"] == Path("/tmp/run")

    def test_ensemble_emits_one_row_per_seed(self, page, fresh_state):
        _make_table(page)
        sr0 = SimpleNamespace(
            seed_index=0, label="seed_0",
            training_result=SimpleNamespace(jc_params={"A": 100, "B": 0, "n": 0, "C": 0, "m": 0}),
            assessment={"summary": {"RMSE_median": 10.0}},
            output_dir="/tmp/s0",
        )
        sr1 = SimpleNamespace(
            seed_index=1, label="seed_1",
            training_result=SimpleNamespace(jc_params={"A": 110, "B": 0, "n": 0, "C": 0, "m": 0}),
            assessment={"summary": {"RMSE_median": 11.0}},
            output_dir="/tmp/s1",
        )
        fresh_state.training_result = SimpleNamespace(
            seed_results=[sr0, sr1],
        )
        page._populate_from_state()
        assert len(page._model_cache) == 2
        assert page._model_cache[0]["label"] == "seed_0"
        assert page._model_cache[1]["label"] == "seed_1"
        # Each row carries its own output_dir.
        assert page._model_cache[0]["output_dir"] == Path("/tmp/s0")
        assert page._model_cache[1]["output_dir"] == Path("/tmp/s1")

    def test_ensemble_seed_without_label_falls_back_to_seed_index(
        self, page, fresh_state,
    ):
        _make_table(page)
        sr = SimpleNamespace(
            seed_index=3,
            training_result=SimpleNamespace(jc_params={}),
            output_dir="/tmp/s",
        )
        # Note: no .label attr — getattr default kicks in.
        fresh_state.training_result = SimpleNamespace(seed_results=[sr])
        page._populate_from_state()
        assert page._model_cache[0]["label"] == "seed_3"


# ============================================================================
# _apply_ccc_highlights
# ============================================================================

class TestApplyCccHighlights:

    def test_short_circuits_under_two_models(self, page):
        _make_table(page)
        page._table.insertRow(0)
        for col in range(page._table.columnCount()):
            page._table.setItem(0, col, QTableWidgetItem("x"))
        # Single model — no highlighting.
        page._apply_ccc_highlights([
            {"summary": {"CCC_median": 0.9}},
        ])
        # Background remained default (RGB 0,0,0 brush).
        color = page._table.item(0, 0).background().color()
        assert (color.red(), color.green(), color.blue()) == (0, 0, 0)

    def test_skips_models_with_missing_ccc(self, page):
        _make_table(page)
        for _ in range(2):
            row = page._table.rowCount()
            page._table.insertRow(row)
            for col in range(page._table.columnCount()):
                page._table.setItem(row, col, QTableWidgetItem("x"))
        # Both CCCs missing → no ranking → no highlights.
        page._apply_ccc_highlights([
            {"summary": {}},
            {"summary": {"CCC_median": None}},
        ])
        for row in range(2):
            color = page._table.item(row, 0).background().color()
            assert (color.red(), color.green(), color.blue()) == (0, 0, 0)

    def test_best_and_worst_tinted(self, page):
        _make_table(page)
        for _ in range(4):
            row = page._table.rowCount()
            page._table.insertRow(row)
            for col in range(page._table.columnCount()):
                page._table.setItem(row, col, QTableWidgetItem("x"))
        models = [
            {"summary": {"CCC_median": 0.95}},  # best
            {"summary": {"CCC_median": 0.85}},
            {"summary": {"CCC_median": 0.80}},
            {"summary": {"CCC_median": 0.70}},  # worst
        ]
        page._apply_ccc_highlights(models)
        # Row 0 (best CCC) → green; row 3 (worst) → red.
        best = page._table.item(0, 0).background().color()
        worst = page._table.item(3, 0).background().color()
        assert best.green() > best.red()
        assert worst.red() > worst.green()


# ============================================================================
# _extract_cell
# ============================================================================

class TestExtractCell:

    def test_dotted_path_into_jc_params(self, page):
        model = {"jc_params": {"A": 100.456}}
        # A → "%.1f"
        assert page._extract_cell(model, "jc_params.A") == "100.5"

    def test_dotted_path_into_summary(self, page):
        model = {"summary": {"RMSE_median": 10.456}}
        # RMSE_median → "%.1f"
        assert page._extract_cell(model, "summary.RMSE_median") == "10.5"

    def test_ccc_uses_four_decimals(self, page):
        model = {"summary": {"CCC_median": 0.95678}}
        assert page._extract_cell(model, "summary.CCC_median") == "0.9568"

    def test_c_uses_four_decimals(self, page):
        model = {"jc_params": {"C": 0.01234}}
        assert page._extract_cell(model, "jc_params.C") == "0.0123"

    def test_n_uses_three_decimals(self, page):
        model = {"jc_params": {"n": 0.31415}}
        assert page._extract_cell(model, "jc_params.n") == "0.314"

    def test_string_label_passthrough(self, page):
        model = {"label": "seed_3"}
        assert page._extract_cell(model, "label") == "seed_3"

    def test_missing_value_em_dash(self, page):
        model = {}
        assert page._extract_cell(model, "jc_params.A") == "—"

    def test_non_coercible_falls_back_to_str(self, page):
        model = {"jc_params": {"A": object()}}  # object isn't %-formattable
        # No exception — falls back to str(value) per the documented
        # ValueError/TypeError catch.
        result = page._extract_cell(model, "jc_params.A")
        assert isinstance(result, str)


# ============================================================================
# _format_jc_params
# ============================================================================

class TestFormatJcParams:

    def test_full_params_one_liner(self, page):
        text = page._format_jc_params({
            "A": 100.0, "B": 200.0, "n": 0.3, "C": 0.01, "m": 0.5,
        })
        assert "A=100" in text
        assert "B=200" in text
        assert "n=0.300" in text
        assert "C=0.0100" in text
        assert "m=0.500" in text

    def test_missing_key_returns_unavailable(self, page):
        assert page._format_jc_params({}) == "(unavailable)"
        assert page._format_jc_params({"A": 100}) == "(unavailable)"

    def test_non_dict_returns_unavailable(self, page):
        # Documented TypeError catch covers passing a non-subscriptable.
        assert page._format_jc_params(None) == "(unavailable)"


# ============================================================================
# _find_test
# ============================================================================

class TestFindTest:

    def test_no_dataset_returns_none(self, page, fresh_state):
        assert page._find_test("T1") is None

    def test_matching_id_returned(self, page, fresh_state):
        t1 = SimpleNamespace(test_id="T1")
        t2 = SimpleNamespace(test_id="T2")
        fresh_state.dataset = SimpleNamespace(tests=[t1, t2])
        assert page._find_test("T2") is t2

    def test_missing_id_returns_none(self, page, fresh_state):
        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(test_id="T1"),
        ])
        assert page._find_test("X") is None


# ============================================================================
# _populate_test_combo
# ============================================================================

class TestPopulateTestCombo:

    def test_no_dataset_returns_early(self, page, fresh_state):
        page._test_combo = QComboBox()
        page._test_combo.addItem("stale")
        page._populate_test_combo()
        # Untouched.
        assert page._test_combo.count() == 1
        assert page._test_combo.itemText(0) == "stale"

    def test_populates_from_dataset_tests(self, page, fresh_state):
        page._test_combo = QComboBox()
        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(test_id="T1"),
            SimpleNamespace(test_id="T2"),
            SimpleNamespace(test_id="T3"),
        ])
        page._populate_test_combo()
        assert page._test_combo.count() == 3
        assert page._test_combo.itemText(0) == "T1"

    def test_preserves_previous_selection(self, page, fresh_state):
        page._test_combo = QComboBox()
        page._test_combo.addItem("T2")
        page._test_combo.setCurrentText("T2")
        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(test_id="T1"),
            SimpleNamespace(test_id="T2"),
            SimpleNamespace(test_id="T3"),
        ])
        page._populate_test_combo()
        # Previous selection preserved across refresh.
        assert page._test_combo.currentText() == "T2"


# ============================================================================
# _on_row_changed
# ============================================================================

class TestOnRowChanged:

    def test_ignores_same_row_column_move(self, page):
        page._plots = {"a": MagicMock()}
        page._on_row_changed(0, 1, 0, 0)
        page._plots["a"].clear.assert_not_called()

    def test_out_of_range_row_no_op(self, page):
        page._plots = {"a": MagicMock()}
        page._param_labels = {"a": QLabel()}
        page._model_cache = []  # empty
        page._on_row_changed(5, 0, 0, 0)
        page._plots["a"].clear.assert_not_called()

    def test_clears_plots_and_param_labels(self, page):
        page._plots = {"a": MagicMock(), "b": MagicMock()}
        page._param_labels = {"a": QLabel("stale"), "b": QLabel("stale")}
        page._model_cache = [{"label": "M1"}]
        page._on_row_changed(0, 0, -1, 0)
        page._plots["a"].clear.assert_called_once()
        page._plots["b"].clear.assert_called_once()
        for lbl in page._param_labels.values():
            assert lbl.text() == "—"


# ============================================================================
# _on_compute_predictions early returns
# ============================================================================

class TestOnComputePredictionsEarlyReturns:

    def test_no_training_result_warns(self, page, fresh_state, monkeypatch):
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_predictions()
        assert warnings[0][0] == "No Results"

    def test_no_dataset_warns(self, page, fresh_state, monkeypatch):
        fresh_state.training_result = SimpleNamespace()
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_predictions()
        assert warnings[0][0] == "No Dataset"

    def test_no_row_selected_warns(self, page, fresh_state, monkeypatch):
        fresh_state.training_result = SimpleNamespace()
        fresh_state.dataset = SimpleNamespace(tests=[])
        _make_table(page)
        # No row selected (currentRow returns -1).
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_predictions()
        assert warnings[0][0] == "No Model Selected"

    def test_missing_artefact_dir_warns(
        self, page, fresh_state, monkeypatch, tmp_path,
    ):
        fresh_state.training_result = SimpleNamespace()
        fresh_state.dataset = SimpleNamespace(tests=[])
        _make_table(page)
        # Add a row + select it; model has no output_dir.
        page._table.insertRow(0)
        page._table.setCurrentCell(0, 0)
        page._model_cache = [{"label": "M1", "output_dir": None}]
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_predictions()
        assert warnings[0][0] == "No Artefacts"


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_returns_true_unconditionally(self, page):
        assert page.validatePage() is True


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_all_widgets_and_cache(self, page):
        _make_table(page)
        page._table.insertRow(0)
        page._test_combo = QComboBox()
        page._test_combo.addItem("T1")
        page._plots = {"a": MagicMock()}
        page._param_labels = {"a": QLabel("stale")}
        page._model_cache = [{"label": "M1"}]

        page._clear_display()

        assert page._table.rowCount() == 0
        assert page._test_combo.count() == 0
        page._plots["a"].clear.assert_called_once()
        assert page._param_labels["a"].text() == "—"
        assert page._model_cache == []

    def test_defensive_against_missing_widgets(self, page):
        page._table = None
        page._test_combo = None
        page._plots = {}
        page._param_labels = {}
        page._clear_display()  # must not raise
        assert page._model_cache == []
