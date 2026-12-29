"""JC Fit Assessment Page — per-test fit quality + observed/JC residual overlay.

Role
----
Second evaluation page for the **SimplifiedFit** (``models.calibration.fit``)
calibration method.  A per-test metrics table on the left drives three
tabs on the right: RMSE vs strain rate, CCC vs strain rate, and a
row-linked observed-vs-JC stress-strain overlay for the selected test.

It is the SimplifiedFit analogue of the PINN Model Assessor (Page 5)
and Residual Overlay (Page 6) folded into one page — there is no NN
trace to overlay (the fit is a closed-form JC surface), so the residual
view carries just the observed curve and the fitted JC curve.  The JC
curve is re-evaluated on the fly from the fitted parameters via
:func:`dynamat.models.calibration.fit.core.jc_model.jc_stress` rather than read
from disk, so the page works before the user exports anything.

A fit that held tests out of training (its validation set, picked on
Page 2) is scored on them apart: a summary above the table has a
Training and a Validation row, the table lists the held-out tests after
the training tests with "Validation" in its Set column, the scatter
plots draw them as orange squares, and the residual overlay shows them
too (H34).

Shown only on the SimplifiedFit branch of the wizard; reached from
:class:`FitSummaryPage` and advancing to the Export page.

Ontology Terms
--------------
None directly read or written.  Pure surfacing of the Fit-shaped
``state.assessment`` dict (``per_test`` / ``summary``) produced by
:class:`TrainingWorker._run_simplified_fit` plus the fitted parameters
on ``state.training_result``.

Related Modules
---------------
- :mod:`.fit_summary_page` — the first SimplifiedFit page (parameters
  + convergence + correlation).
- :mod:`.model_assessor_page` / :mod:`.residual_overlay_page` — the PINN
  counterparts this page consolidates for the scipy-fit case.
- :mod:`dynamat.models.calibration.fit.assessment.diagnostics` — ``assess_fit``
  produces the ``per_test`` / ``summary`` dict read here.
- :mod:`dynamat.models.calibration.fit.core.jc_model` — :func:`jc_stress`,
  re-evaluated per test for the residual overlay.

Public API
----------
- :class:`FitAssessmentPage`
"""

from __future__ import annotations

import logging
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QGridLayout, QHBoxLayout, QLabel, QSplitter, QTabWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec
from ._metric_table import SET_TRAINING, SET_VALIDATION, VALIDATION_POINT_STYLE

logger = logging.getLogger(__name__)

# (field on the per_test dict, header, format) — Fit's per_test rows
# carry RMSE / NRMSE / CCC / mean_bias / max_abs_error / rho_e (no
# adequacy_ratio; that is a PINN metric), so this is a SimplifiedFit-
# specific column set rather than the shared TABLE_METRICS.
_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("strain_rate_mean", "Rate (/s)", "{:.0f}"),
    ("RMSE", "RMSE (MPa)", "{:.2f}"),
    ("NRMSE", "NRMSE", "{:.4f}"),
    ("CCC", "CCC", "{:.4f}"),
    ("mean_bias", "Mean Bias", "{:.2f}"),
    ("max_abs_error", "Max Err", "{:.2f}"),
    ("rho_e", "rho_e", "{:.3f}"),
)

#: The per-test table's Set column, after the Test ID and the metrics.
_COL_SET = 1 + len(_COLUMNS)

#: The summary grid: (header, summary median key, IQR key or None, format).
_SUMMARY: tuple[tuple[str, str, str | None, str], ...] = (
    ("RMSE (median ± IQR)", "RMSE_median", "RMSE_iqr", "{:.2f}"),
    ("CCC (median)", "CCC_median", None, "{:.4f}"),
    ("Mean Bias (median)", "mean_bias_median", None, "{:.2f}"),
)


class FitAssessmentPage(BaseWizardPage):
    """Per-test metrics table driving RMSE/CCC plots + an observed/JC overlay.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.assessment`` (``per_test`` /
        ``summary``), ``state.training_result.params``, and
        ``state.dataset`` on entry.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Simplified Fit — Per-Test Assessment")
        self.setSubTitle(
            "Per-test fit quality and the observed-vs-model stress-strain "
            "overlay for the selected test."
        )

        self._table: QTableWidget | None = None
        # Summary grid: row -> (caption, value labels); row 1 training,
        # row 2 the validation set (hidden when none).
        self._summary_rows: dict[str, tuple[QLabel, list[QLabel]]] = {}
        self._selection_label: QLabel | None = None
        self._viz_tabs: QTabWidget | None = None
        self._plots: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Left: per-test table.  Right: RMSE / CCC / residual-overlay tabs."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: per-test metrics table ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        summary_group = self._create_group_box("Assessment Summary")
        self._build_summary(QGridLayout(summary_group))
        lp.addWidget(summary_group)

        table_group = self._create_group_box("Per-Test Metrics")
        tg = QVBoxLayout(table_group)
        self._build_table(tg)
        lp.addWidget(table_group, stretch=1)

        self._selection_label = QLabel("Select a test to view its residual overlay.")
        # White text matches the calibration-wizard selection-label
        # convention (readable on the dark plot-adjacent panel).
        self._selection_label.setStyleSheet("color: white; font-weight: bold;")
        self._selection_label.setWordWrap(True)
        lp.addWidget(self._selection_label)

        splitter.addWidget(left_pane)

        # ── Right pane: three tabs ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        self._viz_tabs = QTabWidget()
        self._plots["rmse_vs_rate"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="RMSE vs Rate",
        )
        self._plots["ccc_vs_rate"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="CCC vs Rate",
        )
        self._plots["residual"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Residual Overlay",
        )
        rp.addWidget(self._viz_tabs, stretch=1)

        splitter.addWidget(right_pane)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([400, 600])

        self._add_status_area()

    def _build_summary(self, layout: QGridLayout) -> None:
        """Median labels for the training tests and the validation set."""
        for col, (header, *_rest) in enumerate(_SUMMARY, start=1):
            layout.addWidget(QLabel(header), 0, col)
        for row, name in ((1, "training"), (2, "validation")):
            caption = QLabel("Training" if name == "training" else "Validation")
            layout.addWidget(caption, row, 0)
            values = []
            for col in range(1, len(_SUMMARY) + 1):
                value = QLabel("—")
                value.setStyleSheet("font-weight: bold;")
                layout.addWidget(value, row, col)
                values.append(value)
            self._summary_rows[name] = (caption, values)
        self._show_summary_row("validation", None)

    def _show_summary_row(self, name: str, summary: dict | None) -> None:
        """Fill one summary row; the validation row hides when *summary* is empty."""
        if name not in self._summary_rows:
            return
        caption, values = self._summary_rows[name]
        visible = bool(summary) or name == "training"
        caption.setVisible(visible)
        for label in values:
            label.setVisible(visible)
        summary = summary or {}
        base = "Training" if name == "training" else "Validation"
        n_tests = summary.get("n_tests")
        caption.setText(f"{base} ({n_tests})" if n_tests else base)
        for label, (_header, key, iqr_key, fmt) in zip(values, _SUMMARY):
            text = self._fmt(summary.get(key), fmt)
            iqr = summary.get(iqr_key) if iqr_key else None
            label.setText(text if iqr is None or text == "—" else f"{text} ± {iqr:.2f}")

    def _build_table(self, layout: QVBoxLayout) -> None:
        """Per-test metrics table — Test ID + the SimplifiedFit metric set + Set.

        Single-row selection drives the residual overlay.  Sorting is
        left off so the displayed row order stays aligned with
        ``state.assessment['per_test']`` / ``state.dataset.tests``; the
        residual lookup keys on the test-id cell regardless, so this is
        belt-and-braces rather than load-bearing.  The validation set's
        rows follow the training rows (Set column "Validation").
        """
        cols = ["Test ID"] + [header for _f, header, _fmt in _COLUMNS] + ["Set"]
        self._table = QTableWidget(0, len(cols))
        self._table.setHorizontalHeaderLabels(cols)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._table.setSortingEnabled(False)
        self._table.currentCellChanged.connect(self._on_row_changed)
        layout.addWidget(self._table)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Populate summary + table + aggregate plots, then select the first test."""
        assessment = self.state.assessment or {}
        per_test = assessment.get("per_test", [])
        if not per_test:
            return
        validation = assessment.get("validation_per_test") or []
        self._show_summary_row("training", assessment.get("summary"))
        self._show_summary_row("validation", assessment.get("validation_summary"))
        self._populate_table(per_test, validation)
        self._plot_rmse_vs_rate(per_test, validation)
        self._plot_ccc_vs_rate(per_test, validation)
        if self._table.rowCount() > 0:
            self._table.selectRow(0)

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _populate_table(self, per_test: list[dict], validation: list[dict] = ()) -> None:
        """Fill the per-test metrics table: the training tests, then the validation set."""
        self._table.setRowCount(0)
        rows = [(m, False) for m in per_test] + [(m, True) for m in validation]
        for metrics, held_out in rows:
            row = self._table.rowCount()
            self._table.insertRow(row)
            id_item = QTableWidgetItem(str(metrics.get("test_id", "")))
            if held_out:
                font = id_item.font()
                font.setItalic(True)
                id_item.setFont(font)
                id_item.setToolTip(
                    "Held out of training: the fit is scored on this test, "
                    "not fitted to it."
                )
            self._table.setItem(row, 0, id_item)
            for col, (field, _header, fmt) in enumerate(_COLUMNS):
                self._table.setItem(
                    row, col + 1, QTableWidgetItem(self._fmt(metrics.get(field), fmt)),
                )
            self._table.setItem(
                row, _COL_SET, QTableWidgetItem(SET_VALIDATION if held_out else SET_TRAINING),
            )
        self._table.resizeColumnsToContents()

    @staticmethod
    def _fmt(value, fmt: str) -> str:
        if value is None:
            return "—"
        try:
            return fmt.format(value)
        except (TypeError, ValueError):
            return str(value)

    def _on_row_changed(
        self, current_row: int, current_col: int,
        previous_row: int, previous_col: int,
    ) -> None:
        """Re-render the residual overlay for the newly selected test."""
        del current_col, previous_col
        if current_row < 0 or current_row == previous_row:
            return
        item = self._table.item(current_row, 0)
        if item is None:
            return
        self._render_residual(item.text())

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def _plot_rmse_vs_rate(self, per_test: list[dict], validation: list[dict] = ()) -> None:
        """RMSE (MPa) vs mean |ε̇| scatter with a median reference line."""
        self._scatter_vs_rate(
            "rmse_vs_rate", per_test, "RMSE", "RMSE (MPa)",
            reference="median", validation=validation,
        )

    def _plot_ccc_vs_rate(self, per_test: list[dict], validation: list[dict] = ()) -> None:
        """CCC vs mean |ε̇| scatter with the 0.95 agreement reference."""
        self._scatter_vs_rate(
            "ccc_vs_rate", per_test, "CCC", "CCC", reference=0.95,
            validation=validation,
        )

    def _scatter_vs_rate(
        self, plot_key: str, per_test: list[dict], field: str,
        ylabel: str, *, reference, validation: list[dict] = (),
    ) -> None:
        """Shared per-test scatter against mean strain rate.

        Markers-only (``linestyle="None"``) — the points are unrelated
        across the rate axis, so a connecting line would imply a trend
        that isn't there.  ``reference`` is either the literal
        ``"median"`` (compute + draw the cohort median) or a fixed
        float threshold (e.g. CCC = 0.95).  The validation set's points
        are a second trace; the median stays the training tests'.
        """
        plot = self._plots.get(plot_key)
        if plot is None:
            return
        plot.clear()
        if not per_test:
            return

        import numpy as np

        try:
            def points(rows):
                return (
                    np.asarray([float(t.get("strain_rate_mean", 0.0)) for t in rows]),
                    np.asarray([
                        float(t.get(field)) if t.get(field) is not None else np.nan
                        for t in rows
                    ]),
                )

            rates, vals = points(per_test)
            specs = [
                TraceSpec(
                    x=rates, y=vals, label="Training" if validation else "Per-test",
                    style={"color": "#4682b4", "marker": "o", "linestyle": "None"},
                ),
            ]
            if validation:
                held_rates, held_vals = points(validation)
                specs.append(TraceSpec(
                    x=held_rates, y=held_vals, label="Validation",
                    style=dict(VALIDATION_POINT_STYLE),
                ))
            plot.plot_traces(specs)
            ref_val = float(np.nanmedian(vals)) if reference == "median" else float(reference)
            ref_label = (
                f"median = {ref_val:.2f}" if reference == "median"
                else f"{ylabel} = {ref_val:g}"
            )
            if hasattr(plot, "add_reference_line"):
                try:
                    plot.add_reference_line(
                        "h", ref_val, color="red", linestyle="--",
                        alpha=0.7, label=ref_label,
                    )
                except Exception:
                    logger.debug(
                        "Reference line %s not drawn", ref_label, exc_info=True,
                    )
            plot.set_xlabel("Mean |Strain Rate| (/s)")
            plot.set_ylabel(ylabel)
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot %s vs rate: %s", field, e)

    def _render_residual(self, test_id: str) -> None:
        """Observed vs fitted-JC stress-strain overlay for one test.

        The JC curve is re-evaluated from the fitted parameters via
        :func:`jc_stress` so the page needs nothing on disk.  The
        science window (``w_point > 0``) is marked with two vertical
        lines, matching the PINN residual-overlay convention.
        """
        plot = self._plots.get("residual")
        if plot is None:
            return
        plot.clear()

        test = self._dataset_test(test_id)
        fit = self.state.training_result
        params = getattr(fit, "params", None) if fit is not None else None
        if test is None or not params:
            self._selection_label.setText(f"No curve data for {test_id}.")
            plot.refresh()
            return

        import numpy as np

        try:
            model = self.state.model
            ctx = self.state.model_context()
            strain = np.asarray(test.strain, dtype=float)
            sigma_obs = np.asarray(test.stress, dtype=float)
            # Model-agnostic analytic overlay: theta keyed by param_names,
            # evaluated through the resolved model's numpy backend (JC or ZA).
            theta = {p: params[p] for p in model.param_names if p in params}
            sigma_fit = model.stress_np(
                theta, strain,
                np.asarray(test.strain_rate, dtype=float),
                np.asarray(test.T_star, dtype=float), ctx,
            )

            plot.plot_traces([
                TraceSpec(
                    x=strain, y=sigma_obs, label="Observed",
                    style={"color": "#000000", "linestyle": "-", "linewidth": 1.0},
                ),
                TraceSpec(
                    x=strain, y=sigma_fit, label=f"{model.display_name} fit",
                    style={"color": "#d62728", "linestyle": "--", "linewidth": 1.0},
                ),
            ])

            w_point = getattr(test, "w_point", None)
            if w_point is not None and hasattr(plot, "add_reference_line"):
                mask = np.asarray(w_point) > 0
                if mask.any():
                    win = strain[mask]
                    for edge in (win[0], win[-1]):
                        try:
                            plot.add_reference_line(
                                "v", float(edge), color="green",
                                linestyle=":", alpha=0.5,
                            )
                        except Exception:
                            logger.debug(
                                "Loading-window edge %.4g not drawn",
                                float(edge), exc_info=True,
                            )

            plot.set_xlabel("True Strain")
            plot.set_ylabel("Stress (MPa)")
            held = " (validation)" if self._is_validation_test(test_id) else ""
            plot.set_title(f"{test_id}{held} — observed vs {model.display_name} fit")
            plot.enable_grid()
            plot.refresh()
            self._selection_label.setText(f"Showing residual overlay for {test_id}.")
        except Exception as e:
            logger.warning("Failed to render residual overlay for %s: %s", test_id, e)
            self._selection_label.setText(f"Could not render overlay for {test_id}.")

    def _dataset_test(self, test_id: str):
        """Find the dataset test (training or validation) of the selected row."""
        dataset = self.state.dataset
        if dataset is None:
            return None
        for test in [*getattr(dataset, "tests", []),
                     *(getattr(dataset, "validation_tests", None) or [])]:
            if str(getattr(test, "test_id", "")) == test_id:
                return test
        return None

    def _is_validation_test(self, test_id: str) -> bool:
        """Whether *test_id* is one of the dataset's held-out tests."""
        dataset = self.state.dataset
        return any(
            str(getattr(test, "test_id", "")) == test_id
            for test in (getattr(dataset, "validation_tests", None) or [])
        )

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def nextId(self) -> int:
        """Advance straight to the Export page (skips the PINN-only pages)."""
        from ..constants import PAGE_EXPORT
        return PAGE_EXPORT

    def validatePage(self) -> bool:
        """Informational page — never blocks navigation."""
        return True

    def _clear_display(self) -> None:
        """Reset table + plots so a stale view doesn't linger after restart."""
        if self._table is not None:
            self._table.setRowCount(0)
        self._show_summary_row("training", None)
        self._show_summary_row("validation", None)
        if self._selection_label is not None:
            self._selection_label.setText(
                "Select a test to view its residual overlay."
            )
        for plot in self._plots.values():
            if plot:
                plot.clear()
