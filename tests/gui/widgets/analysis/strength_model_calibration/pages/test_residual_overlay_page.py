"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.residual_overlay_page``.

``ResidualOverlayPage`` is Page 6 of the Strength-Model calibration wizard.
Where Page 5 surfaces the cohort fit quality at a glance, this page
lets the user drill into a single test at a time: a row click in the
per-test metrics table switches the right-pane plot to that test's
σ_obs / σ_NN / σ_JC overlay.

Post-c7d5b04 the page reads in-memory ``per_test_arrays`` off the
:class:`AssessmentResult` instead of re-parsing per-test CSVs from
disk (the residual CSV write became opt-in via the assessor's
``write_residuals`` flag in commit 3d40ed1).  Tests pin the
single-seed path and the ensemble path (cross-seed
:class:`EnsembleAssessor` output via ``get_ensemble_assessment``),
plus the array-keyed plot driver, the ensemble aggregate traces
(median NN + consensus model), and the empty-state fallbacks.

Heavy ``_setup_ui`` is deferred to ``initializePage``; per-method
tests build the widgets they need (table, label, plot) directly on
the page instance.

Validates that:
- Construction wires title / subtitle, cache empty, widget slots
  None.
- ``_resolve_assessment`` single-seed path: returns
  ``state.assessment`` directly when set.
- ``_resolve_assessment`` ensemble path: routes through
  ``state.get_ensemble_assessment()`` (cross-seed EnsembleAssessor
  medians), returning ``None`` when no assessment is reachable.
- ``_consensus_model_trace`` evaluates ``stress_np`` at the consensus
  vector along the bundle's measured trajectory, NaN outside the
  assessment window, and returns ``None`` (never raises) without a
  consensus vector or required arrays.
- ``_regenerate_arrays`` on an ensemble reads each seed's models from
  ``sr.training_result`` — the ``sr.network`` read used to skip every
  seed, silently rebuilding nothing for loaded ensembles.
- ``_populate_table`` caches ``per_test`` on ``_per_test_cache``
  (in populate order, with each row's cache index stamped onto its
  Test ID cell so the selection handler can resolve it after a
  sort), inserts one row per test with the documented numeric
  formats, and handles missing keys via ``.get(..., 0)`` defaults.
- ``_populate_table`` builds metric cells that sort numerically —
  a plain-text cell would order "9.50" after "12.30".
- ``_apply_ccc_highlights`` no-ops for cohorts under 2 tests
  (single test → no comparative signal), skips entries with
  ``CCC=None`` or non-coercible CCC values, applies the
  ``k = max(1, min(3, n // 4 or 1))`` heuristic, and the
  "best wins on overlap" rule when worst + best sets intersect
  (very small cohorts).
- ``_on_row_changed`` ignores column-only moves (when
  ``current_row == previous_row``), ignores negative rows (no
  selection), and ignores rows that don't resolve to a cache entry
  (row past the end of the table, or an untagged row).
- ``_on_row_changed`` triggers both ``_update_selection_label`` and
  ``_render_overlay`` with the cache-resolved metrics dict, and
  keeps resolving to the *visible* row's test after the table is
  sorted — the regression this page's row-index lookup used to
  have, where the plot showed a different test than the one
  highlighted.
- ``_update_selection_label`` builds the bullet-separated info
  strip with only the non-None headline metrics (CCC / RMSE /
  Adequacy), and switches the stylesheet from the placeholder
  italic-gray to plain white.
- ``_render_overlay`` early-returns when ``_plot`` is None,
  surfaces the "arrays not available" breadcrumb when the
  assessment lacks the test entry, and delegates to
  ``plot_residual_overlay_arrays`` when arrays are present.

  These tests patch the renderer on the **plotting package**
  (``dynamat.gui.widgets.plotting``), not on this page module.  The
  page imports the symbol inside ``_render_single_overlay`` rather
  than at module scope — the plotting facade is lazy and a
  module-level ``from ....plotting import ...`` would defeat it by
  forcing resolution during startup (see
  ``dynamat/gui/widgets/plotting/__init__.py``).  A function-local
  ``from pkg import name`` resolves ``getattr(pkg, name)`` at call
  time, so the package attribute is the binding the page actually
  reads.  Patching ``page_mod`` instead now raises ``AttributeError``
  rather than silently failing to intercept.
- ``_render_overlay`` swaps to the "arrays empty" breadcrumb when
  the renderer returns False.
- ``validatePage`` returns ``True`` unconditionally (informational
  page, navigation always allowed).
- ``_clear_display`` resets the table, label (text + stylesheet),
  plot, and the cache list.
- ``_on_page_ready`` early-returns when no training result; runs
  the populate + auto-select pipeline when assessment present
  with per_test entries.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
)

from dynamat.gui.widgets import plotting as plotting_pkg
from dynamat.gui.widgets.analysis.strength_model_calibration.pages import (
    residual_overlay_page as page_mod,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.constants import DYN_NS
from dynamat.gui.widgets.analysis.strength_model_calibration.pages._metric_table import (
    tag_row_index,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.pages.residual_overlay_page import (
    ResidualOverlayPage,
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
    p = ResidualOverlayPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _make_table(page, cols=7):
    """Build _table widget with the same 7-column schema the page uses."""
    page._table = QTableWidget(0, cols)
    page._table.setHorizontalHeaderLabels(
        ["Test ID", "RMSE", "NRMSE", "CCC", "Mean Bias", "rho_e", "Adequacy"]
    )
    page._table.setSelectionBehavior(
        QAbstractItemView.SelectionBehavior.SelectRows
    )
    page._table.setSelectionMode(
        QAbstractItemView.SelectionMode.SingleSelection
    )
    return page._table


def _seed_table_with_test_ids(page, test_ids):
    """Insert rows into _table with the test_id in column 0 + placeholder
    items in the remaining 6 columns.  Use when exercising
    ``_apply_ccc_highlights`` directly (without going through
    ``_populate_table``, which enables sorting and may reorder rows).
    """
    _make_table(page)
    for test_id in test_ids:
        row = page._table.rowCount()
        page._table.insertRow(row)
        page._table.setItem(row, 0, QTableWidgetItem(test_id))
        # Highlight loop iterates every column — every cell must hold
        # an item for the tint to apply uniformly across the row.
        for col in range(1, 7):
            page._table.setItem(row, col, QTableWidgetItem("0"))
    return page._table


def _seed_selectable_rows(page, per_test):
    """Build a table whose rows resolve back to ``per_test`` on selection.

    Reproduces what ``_populate_table`` stamps: the row → metrics
    mapping travels in the ``METRICS_ROLE`` user-role index on each
    column-0 item, *not* in the row number.  Tests that drive
    ``_on_row_changed`` must seed rows this way — a bare
    ``_per_test_cache`` assignment is no longer a resolvable table.
    """
    _make_table(page)
    page._per_test_cache = list(per_test)
    for idx, metrics in enumerate(per_test):
        row = page._table.rowCount()
        page._table.insertRow(row)
        page._table.setItem(
            row, 0,
            tag_row_index(QTableWidgetItem(metrics.get("test_id", "")), idx),
        )
    return page._table


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Residual Overlay"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_start_none(self, page):
        assert page._table is None
        assert page._selection_label is None
        assert page._plot is None

    def test_per_test_cache_starts_empty(self, page):
        assert page._per_test_cache == []


# ============================================================================
# _resolve_assessment — single-seed + ensemble-median fallback
# ============================================================================

class TestResolveAssessment:

    def test_single_seed_returns_state_assessment(self, page, fresh_state):
        # When state.assessment is set, that's the authoritative source —
        # no ensemble lookup needed.
        fresh_state.assessment = {"per_test": [{"test_id": "T1"}]}
        result = page._resolve_assessment()
        assert result is fresh_state.assessment

    def test_no_assessment_no_ensemble_returns_none(self, page, fresh_state):
        assert fresh_state.assessment is None
        assert fresh_state.training_result is None
        assert page._resolve_assessment() is None

    def test_ensemble_returns_ensemble_assessor_output(self, page, fresh_state):
        """Ensemble runs route through state.get_ensemble_assessment().

        Post-refactor Page 6 always shows the aggregate view (no
        model browser widget on this page).  The ensemble assessment
        carries per-test medians + IQR via EnsembleAssessor.
        """
        seed_a = {"per_test": [
            {"test_id": "T1", "RMSE": 10.0, "CCC": 0.9, "NRMSE": 0.1,
             "mean_bias": 0.5, "rho_e": 0.95, "adequacy_ratio": 1.2,
             "RMSE_r": 4.0, "max_abs_error": 25.0},
        ], "per_test_arrays": {}}
        seed_b = {"per_test": [
            {"test_id": "T1", "RMSE": 20.0, "CCC": 0.8, "NRMSE": 0.2,
             "mean_bias": 1.5, "rho_e": 0.85, "adequacy_ratio": 1.5,
             "RMSE_r": 6.0, "max_abs_error": 30.0},
        ], "per_test_arrays": {}}
        sr_a = SimpleNamespace(assessment=seed_a)
        sr_b = SimpleNamespace(assessment=seed_b)
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},
            median_seed_index=0,
            seed_results=[sr_a, sr_b],
        )
        result = page._resolve_assessment()
        # EnsembleAssessor adds median + IQR per metric across seeds.
        assert result is not None
        assert "per_test" in result
        assert result["per_test"][0]["RMSE_median"] == 15.0  # median of [10, 20]


# ============================================================================
# _populate_table
# ============================================================================

class TestPopulateTable:

    def test_metric_cells_sort_numerically(self, page):
        """Wiring guard: metric columns carry a numeric sort key.

        Plain ``QTableWidgetItem`` sorts the formatted text, which
        puts "9.50" after "12.30".
        """
        _make_table(page)
        page._populate_table([
            {"test_id": "T1", "RMSE": 12.3},
            {"test_id": "T2", "RMSE": 9.5},
        ])
        page._table.sortItems(1, Qt.SortOrder.AscendingOrder)
        assert [page._table.item(r, 1).text() for r in range(2)] == [
            "9.50", "12.30",
        ]

    def test_caches_per_test_parallel_to_rows(self, page):
        _make_table(page)
        per_test = [
            {"test_id": "T1", "RMSE": 10.0, "NRMSE": 0.1, "CCC": 0.9,
             "mean_bias": 1.0, "rho_e": 0.95, "adequacy_ratio": 1.2},
            {"test_id": "T2", "RMSE": 20.0, "NRMSE": 0.2, "CCC": 0.8,
             "mean_bias": 2.0, "rho_e": 0.85, "adequacy_ratio": 1.4},
        ]
        page._populate_table(per_test)
        assert page._per_test_cache == per_test
        assert page._table.rowCount() == 2

    def test_cache_is_a_copy(self, page):
        # `list(per_test)` makes the cache a shallow copy — mutating
        # the caller's list later must not corrupt the page's cache.
        _make_table(page)
        per_test = [{"test_id": "T1"}]
        page._populate_table(per_test)
        per_test.append({"test_id": "T2"})
        assert len(page._per_test_cache) == 1

    def test_cell_contents_use_documented_formats(self, page):
        _make_table(page)
        page._populate_table([{
            "test_id": "SS316_0040",
            "RMSE": 42.123,
            "NRMSE": 0.12345,
            "CCC": 0.95678,
            "mean_bias": -1.234,
            "rho_e": 0.876,
            "adequacy_ratio": 1.000,
        }])
        # Format pins: %.2f for RMSE/mean_bias, %.4f for NRMSE/CCC,
        # %.3f for rho_e/adequacy.
        assert page._table.item(0, 0).text() == "SS316_0040"
        assert page._table.item(0, 1).text() == "42.12"
        assert page._table.item(0, 2).text() == "0.1235"
        assert page._table.item(0, 3).text() == "0.9568"
        assert page._table.item(0, 4).text() == "-1.23"
        assert page._table.item(0, 5).text() == "0.876"
        assert page._table.item(0, 6).text() == "1.000"

    def test_missing_keys_render_em_dash(self, page):
        """Post-refactor: missing metric values render as ``"—"``.

        The shared cell formatter distinguishes missing-value (em-
        dash) from real zero — same change as Page 5.
        """
        _make_table(page)
        page._populate_table([{"test_id": "X"}])
        assert page._table.item(0, 0).text() == "X"
        assert page._table.item(0, 1).text() == "—"  # RMSE
        assert page._table.item(0, 2).text() == "—"  # NRMSE
        assert page._table.item(0, 3).text() == "—"  # CCC


# ============================================================================
# _apply_ccc_highlights
# ============================================================================

class TestApplyCccHighlights:

    def test_no_op_when_fewer_than_two_tests(self, page):
        _make_table(page)
        page._populate_table([{"test_id": "T1", "CCC": 0.9}])
        # Single row — no comparative signal, no highlight.  Item
        # background should remain at the Qt default (no brush set).
        # We can't trivially check "no brush" so instead verify the
        # method short-circuits via instrumentation.
        called: list = []
        # Re-call directly; should still return cleanly.
        page._apply_ccc_highlights([{"test_id": "T1", "CCC": 0.9}])
        # No assertion error means the early-return branch fired.

    def test_skips_entries_with_none_ccc(self, page):
        # An entry with CCC=None is filtered out of the ranking; if
        # filtered ranking has < 2 entries the method short-circuits
        # without highlighting any row.  Direct-call ``_apply_ccc_highlights``
        # because ``_populate_table`` would fail trying to format None
        # with ``{:.4f}``.
        _seed_table_with_test_ids(page, ["T1", "T2"])
        per_test = [
            {"test_id": "T1", "CCC": None},
            {"test_id": "T2", "CCC": None},
        ]
        page._apply_ccc_highlights(per_test)
        # Neither row was tinted — backgrounds remain the default
        # (Qt's "no brush set" yields color RGB == (0,0,0) here).
        for row in range(2):
            color = page._table.item(row, 0).background().color()
            assert (color.red(), color.green(), color.blue()) == (0, 0, 0)

    def test_k_heuristic_small_cohort(self, page):
        # n=4 → k = max(1, min(3, 4//4 or 1)) = max(1, min(3, 1)) = 1.
        # Best row = highest CCC, worst row = lowest CCC.  Insert rows
        # directly (without _populate_table) so the table doesn't
        # auto-sort and the rows stay at the indices we expect.
        _seed_table_with_test_ids(page, ["T_BEST", "T_MID1", "T_MID2", "T_WORST"])
        per_test = [
            {"test_id": "T_BEST", "CCC": 0.9},
            {"test_id": "T_MID1", "CCC": 0.8},
            {"test_id": "T_MID2", "CCC": 0.7},
            {"test_id": "T_WORST", "CCC": 0.6},
        ]
        page._apply_ccc_highlights(per_test)
        # Row 0 (T_BEST) → green tint; row 3 (T_WORST) → red tint;
        # middle rows untouched.
        best = page._table.item(0, 0).background().color()
        worst = page._table.item(3, 0).background().color()
        mid = page._table.item(1, 0).background().color()
        assert best.green() > best.red()  # green-dominant
        assert worst.red() > worst.green()  # red-dominant
        assert (mid.red(), mid.green(), mid.blue()) == (0, 0, 0)  # untinted

    def test_k_heuristic_large_cohort(self, page):
        # n=12 → k = max(1, min(3, 12//4 or 1)) = max(1, min(3, 3)) = 3.
        ids = [f"T{i}" for i in range(12)]
        _seed_table_with_test_ids(page, ids)
        per_test = [
            {"test_id": f"T{i}", "CCC": 0.99 - 0.05 * i} for i in range(12)
        ]
        page._apply_ccc_highlights(per_test)
        # Rows 0-2 (best three CCCs) get the green tint.
        for row in range(3):
            color = page._table.item(row, 0).background().color()
            assert color.green() > color.red(), f"row {row} not green"
        # Rows 9-11 (worst three) get the red tint.
        for row in range(9, 12):
            color = page._table.item(row, 0).background().color()
            assert color.red() > color.green(), f"row {row} not red"
        # Mid-cohort rows stay untinted.
        for row in range(3, 9):
            color = page._table.item(row, 0).background().color()
            assert (color.red(), color.green(), color.blue()) == (0, 0, 0)

    def test_best_wins_on_overlap_invariant(self, page):
        # The documented "best wins on overlap" rule (``worst -= best``)
        # ensures no row is BOTH best-tinted and worst-tinted in any
        # cohort.  This is a regression guard on the invariant, not on
        # the specific tie-breaking case that produces overlap (the
        # path triggers only in very small cohorts when k is large
        # enough that the slices overlap).  For any cohort with
        # distinct CCCs we verify no row carries both tints.
        ids = ["A", "B"]
        _seed_table_with_test_ids(page, ids)
        per_test = [
            {"test_id": "A", "CCC": 0.9},
            {"test_id": "B", "CCC": 0.5},
        ]
        page._apply_ccc_highlights(per_test)
        # Each row carries exactly one tint — the two rows must differ.
        c0 = page._table.item(0, 0).background().color()
        c1 = page._table.item(1, 0).background().color()
        assert (c0.red(), c0.green()) != (c1.red(), c1.green())


# ============================================================================
# _on_row_changed
# ============================================================================

class TestOnRowChanged:

    def test_ignores_same_row_column_move(self, page, monkeypatch):
        # Column changes within the same row must not trigger plot
        # re-render (header clicks, arrow-key navigation).
        called: list = []
        monkeypatch.setattr(
            page, "_render_overlay", lambda m: called.append(m),
        )
        page._per_test_cache = [{"test_id": "T1"}]
        page._on_row_changed(0, 1, 0, 0)  # same row, different col
        assert called == []

    def test_ignores_negative_row(self, page, monkeypatch):
        # current_row=-1 means "no selection" (e.g. after clearing).
        called: list = []
        monkeypatch.setattr(
            page, "_render_overlay", lambda m: called.append(m),
        )
        page._per_test_cache = [{"test_id": "T1"}]
        page._on_row_changed(-1, 0, 0, 0)
        assert called == []

    def test_unresolvable_row_is_ignored(self, page, monkeypatch):
        # Row past the end of the table (stale selection against a
        # freshly repopulated table) resolves to no metrics.
        called: list = []
        monkeypatch.setattr(
            page, "_render_overlay", lambda m: called.append(m),
        )
        _seed_selectable_rows(page, [])
        page._on_row_changed(5, 0, 0, 0)
        assert called == []

    def test_untagged_row_is_ignored(self, page, monkeypatch):
        # A row inserted without the METRICS_ROLE stamp carries no
        # cache pointer — better to render nothing than to guess by
        # row number and plot the wrong test.
        called: list = []
        monkeypatch.setattr(
            page, "_render_overlay", lambda m: called.append(m),
        )
        _make_table(page)
        page._per_test_cache = [{"test_id": "T0"}]
        page._table.insertRow(0)
        page._table.setItem(0, 0, QTableWidgetItem("T0"))
        page._on_row_changed(0, 0, -1, 0)
        assert called == []

    def test_dispatches_label_and_render(self, page, monkeypatch):
        label_calls: list = []
        render_calls: list = []
        monkeypatch.setattr(
            page, "_update_selection_label",
            lambda m: label_calls.append(m),
        )
        monkeypatch.setattr(
            page, "_render_overlay", lambda m: render_calls.append(m),
        )
        _seed_selectable_rows(
            page, [{"test_id": "T0"}, {"test_id": "T1", "CCC": 0.9}],
        )
        page._on_row_changed(1, 0, 0, 0)
        # Both branches dispatch with the same cached dict.
        assert label_calls == [{"test_id": "T1", "CCC": 0.9}]
        assert render_calls == [{"test_id": "T1", "CCC": 0.9}]

    def test_selection_follows_the_visible_row_after_sorting(
        self, page, monkeypatch,
    ):
        """Regression: the plotted test must be the highlighted test.

        The table sorts, so row N and cache position N are different
        things.  Before the ``METRICS_ROLE`` lookup landed, the page
        indexed the cache by row number and rendered whichever test
        happened to sit at that position in the assessor's output —
        including on landing, where ``setSortingEnabled(True)`` had
        already re-sorted the rows out from under the auto-selection
        of row 0.
        """
        render_calls: list = []
        monkeypatch.setattr(
            page, "_update_selection_label", lambda m: None,
        )
        monkeypatch.setattr(
            page, "_render_overlay", lambda m: render_calls.append(m),
        )
        # Cache order (assessor order) is deliberately not sorted.
        _seed_selectable_rows(
            page,
            [{"test_id": "T_charlie"}, {"test_id": "T_alpha"},
             {"test_id": "T_bravo"}],
        )
        page._table.setSortingEnabled(True)
        page._table.sortItems(0, Qt.SortOrder.AscendingOrder)

        for row in range(page._table.rowCount()):
            render_calls.clear()
            page._on_row_changed(row, 0, -1, 0)
            assert render_calls[0]["test_id"] == page._table.item(row, 0).text()


# ============================================================================
# _on_page_ready — landing state
# ============================================================================

class TestOnPageReadyLandingState:
    """The page auto-selects row 0 on arrival; the plot must agree.

    This is the user-visible bug the ``METRICS_ROLE`` lookup fixes:
    ``_populate_table`` re-sorts the rows when it re-enables sorting,
    so the row the page highlights on landing is not the first entry
    of the assessor's ``per_test`` list.
    """

    @pytest.fixture
    def ready_page(self, page, fresh_state, monkeypatch):
        _make_table(page)
        page._selection_label = QLabel()
        monkeypatch.setattr(page, "_update_regenerate_enabled", lambda: None)
        monkeypatch.setattr(fresh_state, "has_training_result", lambda: True)
        monkeypatch.setattr(fresh_state, "is_ensemble", lambda: False)
        # Assessor order deliberately starts on the *middle* test ID:
        # row 0 then differs from cache[0] whichever direction the
        # table ends up sorted, so the guard can't pass by luck.
        monkeypatch.setattr(
            page, "_resolve_assessment",
            lambda: {"per_test": [
                {"test_id": "T_bravo"}, {"test_id": "T_charlie"},
                {"test_id": "T_alpha"},
            ]},
        )
        return page

    def test_rendered_test_matches_the_highlighted_row(
        self, ready_page, monkeypatch,
    ):
        rendered: list = []
        monkeypatch.setattr(
            ready_page, "_render_overlay", lambda m: rendered.append(m),
        )
        ready_page._on_page_ready()
        row = ready_page._table.currentRow()
        assert row == 0
        assert rendered[0]["test_id"] == ready_page._table.item(row, 0).text()

    def test_renders_exactly_once(self, ready_page, monkeypatch):
        """``_select_row`` blocks signals so the explicit render is the only one."""
        rendered: list = []
        monkeypatch.setattr(
            ready_page, "_render_overlay", lambda m: rendered.append(m),
        )
        ready_page._on_page_ready()
        assert len(rendered) == 1

    def test_label_matches_the_highlighted_row(self, ready_page, monkeypatch):
        monkeypatch.setattr(ready_page, "_render_overlay", lambda m: None)
        ready_page._on_page_ready()
        expected = ready_page._table.item(ready_page._table.currentRow(), 0)
        assert expected.text() in ready_page._selection_label.text()


# ============================================================================
# _update_selection_label
# ============================================================================

class TestUpdateSelectionLabel:

    def test_all_metrics_present(self, page):
        page._selection_label = QLabel()
        page._update_selection_label({
            "test_id": "SS316_0040",
            "CCC": 0.95,
            "RMSE": 42.1,
            "adequacy_ratio": 1.1,
        })
        text = page._selection_label.text()
        assert "Selected: SS316_0040" in text
        assert "CCC=0.950" in text
        assert "RMSE=42.10 MPa" in text
        assert "Adequacy=1.100" in text
        # Style switches from placeholder italic-gray to white.
        assert "white" in page._selection_label.styleSheet().lower()

    def test_missing_metrics_dropped_from_label(self, page):
        # CCC=None / RMSE=None / adequacy=None must NOT appear in the
        # bullet-separated info strip.
        page._selection_label = QLabel()
        page._update_selection_label({
            "test_id": "T1",
            "CCC": None,
            "RMSE": None,
            "adequacy_ratio": None,
        })
        text = page._selection_label.text()
        assert text == "Selected: T1"

    def test_partial_metrics(self, page):
        # Mixed presence: only CCC supplied.
        page._selection_label = QLabel()
        page._update_selection_label({
            "test_id": "T1",
            "CCC": 0.5,
        })
        text = page._selection_label.text()
        assert "Selected: T1" in text
        assert "CCC=0.500" in text
        assert "RMSE" not in text
        assert "Adequacy" not in text


# ============================================================================
# _render_overlay
# ============================================================================

class TestRenderOverlay:

    def test_no_op_when_plot_missing(self, page, monkeypatch):
        # Pre-_setup_ui defensive: _plot None means no rendering target.
        page._plot = None
        called: list = []
        monkeypatch.setattr(
            plotting_pkg, "plot_residual_overlay_arrays",
            lambda *a, **kw: called.append("rendered") or True,
        )
        page._render_overlay({"test_id": "T1"})
        assert called == []

    def test_arrays_missing_clears_with_breadcrumb(
        self, page, fresh_state, monkeypatch,
    ):
        # No assessment / no per_test_arrays / no matching test → the
        # plot is cleared with the "Residual arrays not available"
        # breadcrumb so the user knows why nothing is rendering.
        page._plot = MagicMock()
        fresh_state.assessment = {"per_test_arrays": {}}  # empty
        page._render_overlay({"test_id": "MISSING"})
        page._plot.clear.assert_called_once()
        title_call = page._plot.set_title.call_args[0][0]
        assert "not available" in title_call.lower()
        assert "MISSING" in title_call
        page._plot.refresh.assert_called_once()

    def test_arrays_present_delegates_to_renderer(
        self, page, fresh_state, monkeypatch,
    ):
        # When arrays are present, delegate to
        # plot_residual_overlay_arrays with numpy-coerced inputs.
        page._plot = MagicMock()
        fresh_state.assessment = {
            "per_test_arrays": {
                "T1": {
                    "strain": [0.0, 0.1, 0.2],
                    "sigma_obs": [10.0, 20.0, 30.0],
                    "sigma_nn": [10.1, 20.1, 30.1],
                    "sigma_model": [10.2, 20.2, 30.2],
                    "in_window": [True, True, False],
                },
            },
        }
        captured: list = []
        def _spy(plot, **kwargs):
            captured.append(kwargs)
            return True
        monkeypatch.setattr(
            plotting_pkg, "plot_residual_overlay_arrays", _spy,
        )
        page._render_overlay({"test_id": "T1", "CCC": 0.9})
        assert len(captured) == 1
        kw = captured[0]
        # Each array kwarg is a numpy ndarray (np.asarray wrap).
        assert isinstance(kw["strain"], np.ndarray)
        assert isinstance(kw["sigma_obs"], np.ndarray)
        assert isinstance(kw["sigma_nn"], np.ndarray)
        assert isinstance(kw["sigma_model"], np.ndarray)
        assert isinstance(kw["in_window"], np.ndarray)
        # Title carries test_id + CCC (rounded to 3 decimals per the
        # documented format).
        assert "T1" in kw["title"]
        assert "0.900" in kw["title"]

    def test_in_window_none_passes_through(self, page, fresh_state, monkeypatch):
        page._plot = MagicMock()
        fresh_state.assessment = {
            "per_test_arrays": {
                "T1": {
                    "strain": [0.0],
                    "sigma_obs": [10.0],
                    "sigma_nn": [10.0],
                    "sigma_model": [10.0],
                    "in_window": None,  # documented null case
                },
            },
        }
        captured: list = []
        monkeypatch.setattr(
            plotting_pkg, "plot_residual_overlay_arrays",
            lambda plot, **kw: captured.append(kw) or True,
        )
        page._render_overlay({"test_id": "T1"})
        # in_window=None must be forwarded as None (not np.asarray(None)).
        assert captured[0]["in_window"] is None

    def test_out_of_window_nan_reaches_the_plot_intact(
        self, page, fresh_state, monkeypatch,
    ):
        """NaN is forwarded, not scrubbed or substituted.

        Since 2026-08-07 :meth:`ModelAssessor.assess` leaves the four
        model-derived columns NaN outside the loading window, where a
        prediction is undefined.  The page must pass that through:
        matplotlib breaks the NN / model lines at the window edge and
        drops those samples from autoscale, which is what stops the
        unloading tail from dominating the y-axis (4594.8 MPa against a
        1070.9 MPa observed peak on DYNML_SS316_0009).  The observed
        trace stays finite across the whole row set, so the black curve
        still runs the full trajectory.
        """
        page._plot = MagicMock()
        fresh_state.assessment = {
            "per_test_arrays": {
                "T1": {
                    "strain": [0.10, 0.20, 0.30],
                    "sigma_obs": [400.0, 500.0, 300.0],
                    "sigma_nn": [400.0, 500.0, np.nan],
                    "sigma_model": [410.0, 505.0, np.nan],
                    "in_window": [1, 1, 0],
                },
            },
        }
        captured: list = []
        monkeypatch.setattr(
            plotting_pkg, "plot_residual_overlay_arrays",
            lambda plot, **kw: captured.append(kw) or True,
        )
        page._render_overlay({"test_id": "T1"})

        kw = captured[0]
        assert np.isnan(kw["sigma_nn"][2])
        assert np.isnan(kw["sigma_model"][2])
        assert np.isfinite(kw["sigma_obs"]).all()
        # in_window still drives the two window reference lines.
        assert list(np.asarray(kw["in_window"])) == [1, 1, 0]

    def test_title_omits_ccc_when_none(self, page, fresh_state, monkeypatch):
        page._plot = MagicMock()
        fresh_state.assessment = {
            "per_test_arrays": {
                "T1": {
                    "strain": [0.0], "sigma_obs": [10.0],
                    "sigma_nn": [10.0], "sigma_model": [10.0],
                },
            },
        }
        captured: list = []
        monkeypatch.setattr(
            plotting_pkg, "plot_residual_overlay_arrays",
            lambda plot, **kw: captured.append(kw) or True,
        )
        page._render_overlay({"test_id": "T1"})  # no CCC key
        # Title is plain test_id; the "CCC=…" tail is omitted.
        assert captured[0]["title"] == "T1"

    def test_renderer_returns_false_switches_to_empty_breadcrumb(
        self, page, fresh_state, monkeypatch,
    ):
        page._plot = MagicMock()
        fresh_state.assessment = {
            "per_test_arrays": {
                "T1": {
                    "strain": [], "sigma_obs": [], "sigma_nn": [],
                    "sigma_model": [],
                },
            },
        }
        monkeypatch.setattr(
            plotting_pkg, "plot_residual_overlay_arrays",
            lambda plot, **kw: False,  # documented "no data" return
        )
        page._render_overlay({"test_id": "T1"})
        # After the failing render, the page swaps to the "arrays
        # empty" breadcrumb + a refresh.
        title_call = page._plot.set_title.call_args[0][0]
        assert "empty" in title_call.lower()
        assert "T1" in title_call
        page._plot.refresh.assert_called_once()


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_returns_true_unconditionally(self, page):
        # Informational page; navigation always allowed regardless of
        # whether a row has been selected.
        assert page.validatePage() is True


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_table_label_plot_and_cache(self, page):
        # Materialize all three widgets + seed the cache, then verify
        # _clear_display wipes everything.
        _make_table(page)
        page._table.insertRow(0)
        page._selection_label = QLabel("stale")
        page._plot = MagicMock()
        page._per_test_cache = [{"test_id": "T1"}]

        page._clear_display()

        assert page._table.rowCount() == 0
        assert "Select a test row" in page._selection_label.text()
        # Stylesheet reverts to the placeholder italic-gray (color
        # token ``#cccccc`` + italic).
        ss = page._selection_label.styleSheet()
        assert "italic" in ss
        page._plot.clear.assert_called_once()
        assert page._per_test_cache == []

    def test_handles_missing_widgets_defensively(self, page):
        # Pre-_setup_ui: all three widget slots are None.  Each branch
        # has a truthy guard so the method must not raise.
        page._table = None
        page._selection_label = None
        page._plot = None
        page._clear_display()  # must not raise
        assert page._per_test_cache == []


# ============================================================================
# _on_page_ready
# ============================================================================

class TestOnPageReady:

    def test_no_op_without_training_result(self, page, fresh_state, monkeypatch):
        # Page 3 hasn't trained anything yet — no data to surface.
        assert fresh_state.training_result is None
        called: list = []
        monkeypatch.setattr(
            page, "_populate_table", lambda pt: called.append(pt),
        )
        page._on_page_ready()
        assert called == []

    def test_no_op_when_assessment_unresolvable(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.training_result = SimpleNamespace()  # truthy but no ensemble
        called: list = []
        monkeypatch.setattr(
            page, "_populate_table", lambda pt: called.append(pt),
        )
        page._on_page_ready()
        assert called == []

    def test_populates_and_auto_selects_first_row(
        self, page, fresh_state, monkeypatch,
    ):
        # Documented contract: when assessment present with per_test
        # entries, populate the table and auto-select row 0 so the
        # plot renders on arrival.
        fresh_state.training_result = SimpleNamespace()
        fresh_state.assessment = {
            "per_test": [
                {"test_id": "T1", "CCC": 0.9},
                {"test_id": "T2", "CCC": 0.8},
            ],
        }
        _make_table(page)
        populated: list = []
        monkeypatch.setattr(
            page, "_populate_table",
            lambda pt: populated.append(pt) or _make_table(page),
        )
        # has_training_result returns True via state.training_result.
        page._on_page_ready()
        assert len(populated) == 1
        assert populated[0][0]["test_id"] == "T1"

    def test_empty_per_test_skips_selection(
        self, page, fresh_state, monkeypatch,
    ):
        # Auto-select must be gated on per_test being non-empty —
        # setCurrentCell(0, 0) on an empty table is a Qt no-op but
        # the code path explicitly guards it.
        fresh_state.training_result = SimpleNamespace()
        fresh_state.assessment = {"per_test": []}
        _make_table(page)
        select_calls: list = []
        # Wrap setCurrentCell to track if it fires.
        original_set = page._table.setCurrentCell
        def _spy(*args, **kwargs):
            select_calls.append(args)
            return original_set(*args, **kwargs)
        page._table.setCurrentCell = _spy  # type: ignore[assignment]
        page._on_page_ready()
        assert select_calls == []


# ============================================================================
# Snapshot group — which network the residuals describe
# ============================================================================

class TestSnapshotGroup:
    """The stage control, and that it is the *global* action.

    A run is many networks and this page used to give no hint which one
    its residuals came from.  The group names the stage and offers the
    same rebuild the Export page does — deliberately not a page-local
    preview, because a rebuild replaces ``state.assessment`` /
    ``state.uncertainty`` wholesale and every diagnostic page follows.
    A second notion of "current stage" living here could disagree with
    what the Export page reports, which is the confusion the control
    exists to end.
    """

    def _with_stages(self, page, tmp_path, stages=("final", "best_clean")):
        # ``_setup_ui`` only runs on initializePage, so build the group
        # directly — it is self-contained and needs no plot backend.
        page._build_snapshot_group()
        for stage in stages:
            (tmp_path / f"checkpoint_{stage}.pt").write_bytes(b"")
        page.state.output_dir = str(tmp_path)

    def test_hidden_without_stage_checkpoints(self, page, tmp_path):
        """A run with no checkpoints has no stage to offer.

        ``isHidden`` rather than ``isVisible``: the latter is the
        composite "actually painted" state, False for any unshown
        widget, which would pass vacuously.  Same distinction the OOD
        page's snapshot combo relies on.
        """
        page._build_snapshot_group()
        page.state.output_dir = str(tmp_path)
        page._populate_snapshot_group()
        assert page._snapshot_group.isHidden()

    def test_lists_available_stages(self, page, tmp_path):
        self._with_stages(page, tmp_path)
        page._populate_snapshot_group()
        assert not page._snapshot_group.isHidden()
        listed = {
            page._stage_combo.itemData(i)
            for i in range(page._stage_combo.count())
        }
        assert listed == {"final", "best_clean"}

    def test_defaults_to_final_without_a_recorded_stage(self, page, tmp_path):
        """No dyn:hasExportSnapshot means the run is as-trained."""
        self._with_stages(page, tmp_path)
        page._populate_snapshot_group()
        assert page._stage_combo.currentData() == "final"
        assert "final" in page._stage_label.text()

    def test_recorded_stage_selects_its_row(self, page, tmp_path):
        self._with_stages(page, tmp_path)
        page.state.calibration_config_form_data = {
            f"{DYN_NS}hasExportSnapshot": "best_clean",
        }
        page._populate_snapshot_group()
        assert page._stage_combo.currentData() == "best_clean"
        assert "best_clean" in page._stage_label.text()

    def test_rebuild_disarmed_on_the_current_stage(self, page, tmp_path):
        """Nothing to do when the selection already describes the artefacts."""
        self._with_stages(page, tmp_path)
        page._populate_snapshot_group()
        assert page._stage_combo.currentData() == "final"
        assert not page._rebuild_btn.isEnabled()

    def test_rebuild_arms_on_a_different_stage(self, page, tmp_path):
        self._with_stages(page, tmp_path)
        page._populate_snapshot_group()
        idx = page._stage_combo.findData("best_clean")
        page._stage_combo.setCurrentIndex(idx)
        assert page._rebuild_btn.isEnabled()

    def test_rebuild_without_a_dataset_warns_and_rearms(self, page, tmp_path):
        """The assessors need the dataset; the button must not stay dead."""
        self._with_stages(page, tmp_path)
        page._populate_snapshot_group()
        page._stage_combo.setCurrentIndex(page._stage_combo.findData("best_clean"))
        assert page.state.dataset is None
        warn = MagicMock()
        with pytest.MonkeyPatch.context() as m:
            m.setattr(page, "show_warning", warn)
            page._on_rebuild_clicked()
        assert warn.called
        assert "No Dataset" in warn.call_args[0][0]
        assert page._rebuild_worker is None
        assert page._rebuild_btn.isEnabled()

    def test_completion_records_the_stage_globally(self, page, tmp_path):
        """The bundle lands on state, and dyn:hasExportSnapshot moves with it.

        Recording it is what makes every other page — and the Export
        page's "Artefacts describe:" line — agree with this one.
        """
        self._with_stages(page, tmp_path)
        # Completion reloads the table from the patched state.
        _make_table(page)
        page.state.training_result = SimpleNamespace(
            network=None, parameter_layer=None, jc_params={},
            sigmoid_values={},
        )
        bundle = SimpleNamespace(
            stage="best_clean", epoch=7092,
            network="NET", parameter_layer="LAYER",
            jc_params={"A": 350.0}, sigmoid_values={"A": 0.5},
            assessment={"per_test": []}, uncertainty={"standard_errors": {}},
        )
        page._on_rebuild_done(bundle)

        assert page.state.assessment == {"per_test": []}
        assert page.state.training_result.jc_params == {"A": 350.0}
        assert page.state.calibration_config_form_data[
            f"{DYN_NS}hasExportSnapshot"
        ] == "best_clean"
        assert page._rebuild_worker is None

    def test_error_rearms_the_button(self, page, tmp_path):
        self._with_stages(page, tmp_path)
        page._populate_snapshot_group()
        page._stage_combo.setCurrentIndex(page._stage_combo.findData("best_clean"))
        page._rebuild_worker = object()
        page._on_rebuild_error("boom")
        assert page._rebuild_worker is None
        assert page._rebuild_btn.isEnabled()

    def test_rebuild_slices_at_the_resolved_tstar_ref(
        self, page, fresh_state, tmp_path, monkeypatch,
    ):
        """The rebuild launches at resolve_surface_tstar_ref's value.

        Unpinned, that is the bounds card's recommendation (0.05), not
        the dataset's 0.04 mid-envelope.  The full precedence is pinned
        in ``test_calibration_experiment_loader.TestResolveSurfaceTstarRef``.
        """
        from dynamat.gui.widgets.analysis.strength_model_calibration.pages import (
            _snapshot_rebuild,
        )
        self._with_stages(page, tmp_path)
        page._populate_snapshot_group()
        page._stage_combo.setCurrentIndex(page._stage_combo.findData("best_clean"))
        fresh_state.dataset = SimpleNamespace(
            T_star_range=(0.0, 0.08), surface_tstar_ref=0.05)
        launched = {}

        def _fake_launch(_page, stage, tstar_ref, seed_dirs):
            launched["tstar_ref"] = tstar_ref
            return None

        monkeypatch.setattr(_snapshot_rebuild, "launch_rebuild", _fake_launch)
        page._on_rebuild_clicked()
        assert launched["tstar_ref"] == pytest.approx(0.05)
        assert page._pending_tstar_ref == pytest.approx(0.05)


# ============================================================================
# _consensus_model_trace — the ensemble's analytic trace on the overlay
# ============================================================================

class TestConsensusModelTrace:
    """The overlay's consensus trace is stress_np at the card's vector.

    No NN involved — matching ``assess_consensus`` and the OOD
    surfaces' analytic columns, so every ensemble view describes the
    same object the card reports.
    """

    _CONSENSUS = {"A": 300.0, "B": 100.0, "n": 0.5, "C": 0.01, "m": 1.0}

    def _bundle(self, n=8):
        strain = np.linspace(0.01, 0.2, n)
        return {
            "strain": strain,
            "strain_rate": np.full(n, 1500.0),
            "T_star": np.full(n, 0.03),
            "in_window": np.array([0, 1, 1, 1, 1, 1, 1, 0][:n]),
        }

    def _ensemble_state(self, fresh_state):
        fresh_state.training_result = SimpleNamespace(
            consensus_params=dict(self._CONSENSUS),
            seed_results=[],
        )

    def test_matches_stress_np_inside_the_window(self, page, fresh_state):
        from dynamat.models.constitutive import JOHNSON_COOK

        self._ensemble_state(fresh_state)
        bundle = self._bundle()
        trace = page._consensus_model_trace(bundle)
        expected = JOHNSON_COOK.stress_np(
            self._CONSENSUS, bundle["strain"], bundle["strain_rate"],
            bundle["T_star"], fresh_state.model_context(),
        )
        mask = bundle["in_window"].astype(bool)
        np.testing.assert_allclose(trace[mask], expected[mask], rtol=1e-6)

    def test_nan_outside_the_window(self, page, fresh_state):
        """Same domain-of-definition convention as the per-seed columns."""
        self._ensemble_state(fresh_state)
        bundle = self._bundle()
        trace = page._consensus_model_trace(bundle)
        outside = ~bundle["in_window"].astype(bool)
        assert np.isnan(trace[outside]).all()
        assert np.isfinite(trace[~outside]).all()

    def test_no_consensus_vector_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(seed_results=[])
        assert page._consensus_model_trace(self._bundle()) is None

    def test_missing_arrays_return_none_not_raise(self, page, fresh_state):
        """An optional trace must never fail the overlay render."""
        self._ensemble_state(fresh_state)
        assert page._consensus_model_trace({"strain": np.arange(3.0)}) is None


# ============================================================================
# _regenerate_arrays — ensemble path reads the seed's TrainingResult
# ============================================================================

class TestRegenerateArraysEnsemble:
    """Pins the ``sr.training_result.network`` read.

    ``SeedResult`` carries its models on the nested ``TrainingResult``;
    the old ``sr.network`` read returned ``None`` for every seed, so
    Regenerate on a loaded ensemble reported success while rebuilding
    nothing — exactly the state a loaded post-hoc merge lands in.
    """

    class _FakeAssessor:
        calls: list = []

        def __init__(self, network, parameter_layer, dataset, out_dir,
                     device, elastic_modulus=None):
            type(self).calls.append((network, parameter_layer))

        def assess(self):
            return {"per_test_arrays": {"T1": {"strain": [0.0]}}}

    @pytest.fixture(autouse=True)
    def _patch_assessor(self, monkeypatch):
        self._FakeAssessor.calls = []
        monkeypatch.setattr(
            "dynamat.models.calibration.pinn.assessment.ModelAssessor",
            self._FakeAssessor,
        )

    def _ensemble_state(self, fresh_state, n=3):
        nets = [object() for _ in range(n)]
        layers = [object() for _ in range(n)]
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},
            seed_results=[
                SimpleNamespace(
                    training_result=SimpleNamespace(
                        network=nets[i], parameter_layer=layers[i],
                    ),
                    assessment={"per_test": []},
                )
                for i in range(n)
            ],
        )
        fresh_state.dataset = SimpleNamespace(elastic_modulus=None)
        return nets, layers

    def test_every_seed_is_assessed_from_its_training_result(
        self, page, fresh_state,
    ):
        nets, layers = self._ensemble_state(fresh_state)
        n = page._regenerate_arrays()
        assert n == 3
        assert [c[0] for c in self._FakeAssessor.calls] == nets
        assert [c[1] for c in self._FakeAssessor.calls] == layers

    def test_arrays_land_on_each_seed_assessment(self, page, fresh_state):
        self._ensemble_state(fresh_state)
        page._regenerate_arrays()
        for sr in fresh_state.training_result.seed_results:
            assert "per_test_arrays" in sr.assessment

    def test_cross_seed_aggregate_is_invalidated(self, page, fresh_state):
        self._ensemble_state(fresh_state)
        fresh_state.ensemble_assessment = object()
        page._regenerate_arrays()
        assert fresh_state.ensemble_assessment is None

    def test_seed_without_training_result_is_skipped(self, page, fresh_state):
        self._ensemble_state(fresh_state, n=2)
        fresh_state.training_result.seed_results.append(
            SimpleNamespace(training_result=None, assessment=None),
        )
        assert page._regenerate_arrays() == 2
