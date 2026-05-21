"""Model Assessor Page — per-test metrics + 3 fit-quality figures.

Role
----
Page 5 of the JC-PINN Calibration Wizard.  Where the training
diagnostics on Page 4 answer "did training converge?", this page
answers "how does the fit look on each individual test?".  Mirrors
Section 5 of ``notebooks/JC-PINN/JC_PINN_Evaluation.ipynb`` (cell
``8``): a per-test metrics table on the left plus three quality
figures on the right — RMSE vs strain rate, CCC vs strain rate, and
the JC-adequacy-ratio distribution.

The per-test data lives on this page so downstream pages
(Residual Overlay, Checkpoint Progression, …) can read the same
``state.assessment`` ("per_test" / "summary") rather than recomputing.
For ensemble runs the worker leaves ``state.assessment`` ``None`` and
keeps per-seed assessments on each :class:`SeedResult`; the median
seed's assessment is the most representative single view, so the
page falls back to that — same fallback as Page 4's summary header.

Everything on the page — summary medians, per-test table, three
figures — populates automatically on page entry from
``state.assessment``.  Earlier versions gated the table behind a
Compute Metrics button while letting the plots auto-render; the
resulting half-rendered state was confusing.  The button is kept as
a Refresh affordance for the case where the user navigates back to
an earlier page and forward again and wants to force a re-read.

Ontology Terms
--------------
None directly read or written.  Plots and table are pure surfacing of
the per-test :class:`AssessmentResult` dict produced by
:class:`ModelAssessor` (or its per-seed equivalents on
:class:`EnsembleResult.seed_results`).

Related Modules
---------------
- :mod:`.evaluation_page` — Page 4; keeps the Assessment Summary
  header populated from the same source so the medians stay visible
  while reviewing training diagnostics.
- :mod:`dynamat.models.JC_PINN.assessment.model_assessor` —
  :class:`ModelAssessor.assess()` produces the
  ``{"per_test": [...], "summary": {...}}`` dict this page reads.
- :mod:`dynamat.models.JC_PINN.ensemble.runner` — per-seed assessor
  runs land on :class:`SeedResult.assessment`; the median seed is
  the fallback source when ``state.assessment`` is ``None``.

Public API
----------
- :class:`ModelAssessorPage`
"""

from __future__ import annotations

import logging
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QSplitter, QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec
from ..state.calibration_state import SELECTED_MODEL_ENSEMBLE
from ..widgets.model_browser_widget import ModelBrowserWidget

logger = logging.getLogger(__name__)


class ModelAssessorPage(BaseWizardPage):
    """Per-test metrics table + three fit-quality figures.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.assessment`` (or the
        ensemble median-seed equivalent) on every refresh.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Model Assessor")
        self.setSubTitle(
            "Per-test fit quality — RMSE, CCC, and JC adequacy across "
            "the included tests."
        )

        self._summary_labels: dict[str, QLabel] = {}
        self._assessment_table: QTableWidget | None = None
        self._compute_btn: QPushButton | None = None
        self._viz_tabs: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        # Shared model browser — hidden on single-seed runs.  Drives
        # the assessment + table + plots via model_selected.
        self._browser: ModelBrowserWidget | None = None
        self._browser_group: Any = None

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        # Horizontal split mirrors Pages 2 and 4: information + controls
        # on the left, plots breathing on the right.
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: model browser + summary + table + buttons ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        # Model browser — first on the left.  Hidden on single-seed.
        self._browser_group = self._create_group_box("Available Models")
        bg = QVBoxLayout(self._browser_group)
        self._browser = ModelBrowserWidget(self.state)
        self._browser.model_selected.connect(self._on_model_selected)
        bg.addWidget(self._browser)
        lp.addWidget(self._browser_group)

        summary_group = self._create_group_box("Assessment Summary")
        sg_layout = QGridLayout(summary_group)
        self._build_summary(sg_layout)
        lp.addWidget(summary_group)

        table_group = self._create_group_box("Per-Test Metrics")
        tg_layout = QVBoxLayout(table_group)
        self._build_assessment_table(tg_layout)
        lp.addWidget(table_group, stretch=1)

        btn_layout = QHBoxLayout()
        self._compute_btn = QPushButton("Refresh")
        self._compute_btn.setToolTip(
            "Re-pull per-test assessment data from state and refresh "
            "the table + the three figures.  The page auto-populates "
            "on entry; this button is here for the case where the "
            "user navigated back to an earlier page and forward again "
            "and wants to force a re-read."
        )
        self._compute_btn.clicked.connect(self._on_compute_metrics)
        btn_layout.addWidget(self._compute_btn)
        btn_layout.addStretch()
        lp.addLayout(btn_layout)

        splitter.addWidget(left_pane)

        # ── Right pane: three fit-quality figures ──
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
        self._plots["adequacy_dist"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Adequacy Distribution",
        )
        rp.addWidget(self._viz_tabs, stretch=1)

        splitter.addWidget(right_pane)

        # Same 40 / 60 default split as Pages 2 and 4 — user can drag.
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([400, 600])

        self._add_status_area()

    def _build_summary(self, layout: QGridLayout) -> None:
        """Three median labels mirroring the Page 4 summary header.

        Same numbers as Page 4 — deliberate redundancy so the user
        has the medians visible while looking at either the
        per-test table here or the training diagnostics there.
        """
        metrics = [
            ("RMSE (median)", "rmse"),
            ("CCC (median)", "ccc"),
            ("Adequacy Ratio", "adequacy"),
        ]
        for col, (label, key) in enumerate(metrics):
            layout.addWidget(QLabel(f"{label}:"), 0, col * 2)
            value_label = QLabel("—")
            value_label.setStyleSheet("font-weight: bold;")
            self._summary_labels[key] = value_label
            layout.addWidget(value_label, 0, col * 2 + 1)

    def _build_assessment_table(self, layout: QVBoxLayout) -> None:
        """Per-test metrics table — 7 columns, one row per included test.

        Sorting is *off by default* and toggled around the populate
        loop in :meth:`_populate_assessment`: Qt resorts on every
        ``insertRow`` and with sorting on mid-insert only the row at
        the current sort position survives.  Once rows are in,
        sorting flips back on so the user can sort interactively.
        """
        cols = ["Test ID", "RMSE", "NRMSE", "CCC", "Mean Bias", "rho_e", "Adequacy"]
        self._assessment_table = QTableWidget(0, len(cols))
        self._assessment_table.setHorizontalHeaderLabels(cols)
        self._assessment_table.horizontalHeader().setStretchLastSection(True)
        self._assessment_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._assessment_table.setSortingEnabled(False)
        self._assessment_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        layout.addWidget(self._assessment_table)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Populate browser + auto-refresh from the active model's assessment."""
        if not self.state.has_training_result():
            return
        # Toggle the browser based on run type.  Populate triggers
        # model_selected → _refresh, so single entry path covers
        # everything for ensemble runs.
        if self._browser_group is not None:
            self._browser_group.setVisible(self.state.is_ensemble())
        if self.state.is_ensemble() and self._browser is not None:
            self._browser.populate()
        else:
            self._refresh()

    def _on_model_selected(self, model_id) -> None:
        """Re-render summary + table + plots on model change."""
        del model_id  # state.selected_model_id is the read source
        self._refresh()

    def _refresh(self) -> None:
        """Re-pull the active assessment and re-render every view."""
        assessment = self._resolve_assessment()
        if not assessment:
            return
        per_test = assessment.get("per_test", [])
        self._populate_summary(assessment.get("summary", {}))
        self._populate_assessment(per_test)
        self._render_plots(per_test)

    def _on_compute_metrics(self) -> None:
        """Refresh button — re-pull assessment for the active model."""
        if not self.state.has_training_result():
            self.show_warning(
                "No Results", "No training results in state yet.",
            )
            return
        assessment = self._resolve_assessment()
        if not assessment:
            self.show_warning(
                "No Assessment",
                "Assessment data is not available — ensemble runs "
                "may still be aggregating per-seed results.",
            )
            return
        per_test = assessment.get("per_test", [])
        self._populate_summary(assessment.get("summary", {}))
        self._populate_assessment(per_test)
        self._render_plots(per_test)
        self.set_status(f"Computed metrics for {len(per_test)} tests")

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _is_ensemble_row_selected(self) -> bool:
        """``True`` when the ensemble aggregate row is the active model."""
        if not self.state.is_ensemble():
            return False
        sel = self.state.selected_model_id
        return sel is None or sel == SELECTED_MODEL_ENSEMBLE

    def _resolve_assessment(self) -> dict | None:
        """Selection-aware: ensemble row → EnsembleAssessor; per-seed → seed; else state.

        - Single-seed: ``state.assessment``.
        - Ensemble + per-seed row: that seed's assessment.
        - Ensemble + Ensemble (median) row: cross-seed median + IQR
          from :class:`EnsembleAssessor` via
          ``state.get_ensemble_assessment()``.

        Returns ``None`` when no usable assessment is reachable.
        """
        if not self.state.is_ensemble():
            return self.state.assessment
        if self._is_ensemble_row_selected():
            return self.state.get_ensemble_assessment()
        sel = self.state.selected_model_id
        if not isinstance(sel, int):
            return self.state.get_ensemble_assessment()
        try:
            sr = self.state.training_result.seed_results[sel]
        except (IndexError, AttributeError):
            return None
        return getattr(sr, "assessment", None)

    def _populate_summary(self, summary: dict) -> None:
        """Update the three median labels (mirror of Page 4's summary)."""
        self._summary_labels["rmse"].setText(
            f"{summary.get('RMSE_median', 0):.2f} ± "
            f"{summary.get('RMSE_iqr', 0):.2f}"
        )
        self._summary_labels["ccc"].setText(
            f"{summary.get('CCC_median', 0):.4f}"
        )
        self._summary_labels["adequacy"].setText(
            f"{summary.get('adequacy_ratio_median', 0):.3f}"
        )

    #: Per-test table column → ``(metric_field, fmt)`` mapping.  The
    #: ensemble-row path uses ``{field}_median`` / ``{field}_iqr`` for
    #: a ``"value ± iqr"`` cell; per-seed / single-seed uses ``field``
    #: directly.  Single source of truth so both render branches stay
    #: aligned on column ordering + precision.
    _TABLE_METRICS: tuple[tuple[str, str], ...] = (
        ("RMSE",            "{:.2f}"),
        ("NRMSE",           "{:.4f}"),
        ("CCC",             "{:.4f}"),
        ("mean_bias",       "{:.2f}"),
        ("rho_e",           "{:.3f}"),
        ("adequacy_ratio",  "{:.3f}"),
    )

    def _populate_assessment(self, per_test: list[dict]) -> None:
        """Fill the per-test table from a list of metric dicts.

        Two cell styles based on the active model:

        - **Single-seed / per-seed row**: ``"<value>"`` with the
          documented per-metric precision.
        - **Ensemble row**: ``"<median> ± <iqr>"`` per cell, sourced
          from :class:`EnsembleAssessor`'s
          ``{field}_median`` / ``{field}_iqr`` pair.

        Sorting toggled around the insert loop to dodge Qt's
        only-1-row-survives bug (same as ``_build_assessment_table``).
        """
        self._assessment_table.setSortingEnabled(False)
        self._assessment_table.setRowCount(0)
        ensemble_mode = self._is_ensemble_row_selected()
        for test_metrics in per_test:
            row = self._assessment_table.rowCount()
            self._assessment_table.insertRow(row)
            self._assessment_table.setItem(
                row, 0, QTableWidgetItem(test_metrics.get("test_id", "")),
            )
            for col_offset, (field, fmt) in enumerate(self._TABLE_METRICS):
                cell_text = self._format_metric_cell(
                    test_metrics, field, fmt, ensemble_mode,
                )
                self._assessment_table.setItem(
                    row, col_offset + 1, QTableWidgetItem(cell_text),
                )
        self._assessment_table.resizeColumnsToContents()
        self._assessment_table.setSortingEnabled(True)

    @staticmethod
    def _format_metric_cell(
        row: dict, field: str, fmt: str, ensemble_mode: bool,
    ) -> str:
        """Render one cell, picking median±IQR (ensemble) or bare value.

        Looks up ``{field}_median`` first when ``ensemble_mode`` is
        True; falls back to the bare ``field`` for single-seed /
        per-seed rows.  Missing values render as ``"—"``.
        """
        if ensemble_mode:
            median = row.get(f"{field}_median")
            iqr = row.get(f"{field}_iqr")
            if median is None:
                return "—"
            base = fmt.format(median)
            if iqr is not None:
                return f"{base} ± {fmt.format(iqr)}"
            return base
        value = row.get(field)
        if value is None:
            return "—"
        return fmt.format(value)

    @staticmethod
    def _row_central_value(row: dict, field: str) -> float | None:
        """Pick the right central value for a per-test field.

        Ensemble rows expose ``{field}_median``; per-seed / single-seed
        rows expose the bare ``field``.  Single accessor keeps the
        three plotting methods agnostic of the underlying schema.
        """
        if f"{field}_median" in row:
            v = row.get(f"{field}_median")
        else:
            v = row.get(field)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def _render_plots(self, per_test: list[dict]) -> None:
        """Refresh all three figures from a per-test metric list."""
        self._plot_rmse_vs_rate(per_test)
        self._plot_ccc_vs_rate(per_test)
        self._plot_adequacy_distribution(per_test)

    def _plot_rmse_vs_rate(self, per_test: list[dict]) -> None:
        """Scatter of RMSE (MPa) against mean |ε̇|, with median reference.

        Mirrors the left panel of notebook cell ``8``.  Markers-only
        trace via ``linestyle="None"`` since the points are unrelated
        across the strain-rate axis — drawing a line would falsely
        suggest a trend.  A dashed horizontal line at the median RMSE
        gives the user a quick "how does this test compare to the
        cohort?" reference.

        On the ensemble row the per-test points are the
        cross-seed median per test, plotted with no error-bar
        decoration (the table cell shows ``median ± IQR`` already).
        """
        plot = self._plots.get("rmse_vs_rate")
        if plot is None:
            return
        plot.clear()
        if not per_test:
            return

        import numpy as np

        try:
            rates = np.asarray([
                float(t.get("strain_rate_mean", 0.0)) for t in per_test
            ])
            rmses = np.asarray([
                v if (v := self._row_central_value(t, "RMSE")) is not None else 0.0
                for t in per_test
            ])
            median_rmse = float(np.median(rmses))

            # TraceSpec direct — SignalSpec has no marker field; the
            # scatter visuals here rely on marker + linestyle="None".
            specs = [
                TraceSpec(
                    x=rates, y=rmses,
                    label="Per-test",
                    style={
                        "color": "#4682b4",
                        "marker": "o",
                        "linestyle": "None",
                    },
                ),
            ]
            plot.plot_traces(specs)
            if hasattr(plot, "add_reference_line"):
                try:
                    plot.add_reference_line(
                        "h", median_rmse, color="red", linestyle="--",
                        alpha=0.7, label=f"median = {median_rmse:.2f}",
                    )
                except Exception:
                    pass
            plot.set_xlabel("Mean |Strain Rate| (/s)")
            plot.set_ylabel("RMSE (MPa)")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot RMSE vs rate: %s", e)

    def _plot_ccc_vs_rate(self, per_test: list[dict]) -> None:
        """Scatter of CCC against mean |ε̇|, with the 0.95 reference line.

        Mirrors the middle panel of notebook cell ``8``.  Tests above
        0.95 are conventionally treated as good agreement; the
        reference line makes the cutoff explicit.
        """
        plot = self._plots.get("ccc_vs_rate")
        if plot is None:
            return
        plot.clear()
        if not per_test:
            return

        import numpy as np

        try:
            rates = np.asarray([
                float(t.get("strain_rate_mean", 0.0)) for t in per_test
            ])
            cccs = np.asarray([
                v if (v := self._row_central_value(t, "CCC")) is not None else 0.0
                for t in per_test
            ])

            specs = [
                TraceSpec(
                    x=rates, y=cccs,
                    label="Per-test",
                    style={
                        "color": "#4682b4",
                        "marker": "o",
                        "linestyle": "None",
                    },
                ),
            ]
            plot.plot_traces(specs)
            if hasattr(plot, "add_reference_line"):
                try:
                    plot.add_reference_line(
                        "h", 0.95, color="red", linestyle="--",
                        alpha=0.7, label="CCC = 0.95",
                    )
                except Exception:
                    pass
            plot.set_xlabel("Mean |Strain Rate| (/s)")
            plot.set_ylabel("CCC")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot CCC vs rate: %s", e)

    def _plot_adequacy_distribution(self, per_test: list[dict]) -> None:
        """Histogram of the JC adequacy ratio ``RMSE_r / RMSE``.

        Mirrors the right panel of notebook cell ``8``.  Bin count
        follows the notebook's ``max(5, n_tests // 2)`` heuristic.
        The plot widget has no native histogram API and matplotlib
        rejects ``linestyle="steps-mid"`` (it's a *drawstyle*, not a
        linestyle), so we drop into the underlying axes for
        :meth:`Axes.bar`.  Plotly backend falls back to a marker line
        on bin centres — still readable, just less bar-like.
        """
        plot = self._plots.get("adequacy_dist")
        if plot is None:
            return
        plot.clear()
        if not per_test:
            return

        import numpy as np

        try:
            values = np.asarray([
                v if (v := self._row_central_value(t, "adequacy_ratio")) is not None else 0.0
                for t in per_test
            ])
            if len(values) == 0:
                return
            n_bins = max(5, len(values) // 2)

            if hasattr(plot, "get_axes"):
                # Drop into matplotlib for the real ax.hist call so the
                # output matches notebook cell 8 exactly.  The plot
                # widget's plot_traces path can't represent a histogram
                # natively (no bar API, ax.plot rejects steps-mid).
                ax = plot.get_axes()
                ax.hist(
                    values, bins=n_bins,
                    color="#4682b4", edgecolor="#1f4e79", alpha=0.85,
                )
                ax.set_xlabel("Adequacy Ratio (RMSE_r / RMSE)")
                ax.set_ylabel("Count")
                ax.grid(True, alpha=0.3)
            else:
                # Non-matplotlib backend fallback — marker line on bin
                # centres preserves the visual story without bars.
                counts, edges = np.histogram(values, bins=n_bins)
                centres = 0.5 * (edges[:-1] + edges[1:])
                specs = [
                    TraceSpec(
                        x=centres, y=counts.astype(float),
                        label="Adequacy ratio",
                        style={
                            "color": "#4682b4",
                            "linestyle": "-",
                            "marker": "o",
                        },
                    ),
                ]
                plot.plot_traces(specs)
                plot.set_xlabel("Adequacy Ratio (RMSE_r / RMSE)")
                plot.set_ylabel("Count")
                plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot adequacy distribution: %s", e)

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Always allow advancing — assessment data is informational, not gating."""
        return True

    def _clear_display(self) -> None:
        """Reset every widget so a stale view doesn't linger after restart."""
        if self._browser is not None:
            self._browser.clear()
        for label in self._summary_labels.values():
            label.setText("—")
        if self._assessment_table:
            self._assessment_table.setRowCount(0)
        for plot in self._plots.values():
            if plot:
                plot.clear()
