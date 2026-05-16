"""Model Browser Page — per-model summary table linked to fit-quality plots.

Role
----
Page 7 of the JC-PINN Calibration Wizard.  Unifies single-run and
ensemble calibration outputs behind one table-plot view: the table
lists one row per trained model (1 row for a single-run
:class:`TrainingResult`, N rows for an
:class:`EnsembleResult.seed_results`) carrying the same headline
metrics surfaced piecewise on Pages 3 and 4 — the five JC parameters
and the three assessment-summary medians.  Selecting a row drives the
three fit-quality plots on the right (RMSE vs rate, CCC vs rate,
Adequacy distribution) to redraw scoped to that model's per-test
assessment.

Where Pages 5 and 6 collapse ensembles to the median seed for their
plots, this page makes every seed reachable so the user can spot a
hot or cold seed without leaving the wizard.  For single runs the
table degenerates to one row and behaves identically to a fixed
cohort view — same plots, no selection cost.

Ontology Terms
--------------
None directly read or written.  All values come from in-memory
dataclasses: :class:`TrainingResult.jc_params`,
:class:`SeedResult.training_result.jc_params`, and the per-model
:class:`AssessmentResult` summary + per-test list.

Related Modules
---------------
- :mod:`.model_assessor_page` — Page 5; same three fit-quality plots
  drawn cohort-wide (or median-seed for ensembles).  This page is
  the per-model peer.
- :mod:`.residual_overlay_page` — Page 6; reuses the same
  table-plot pattern with single-row selection.
- :mod:`dynamat.models.JC_PINN.ensemble.runner` —
  :class:`EnsembleResult` + :class:`SeedResult` carry the per-seed
  data the table iterates.
- :mod:`dynamat.models.JC_PINN.core.training` —
  :class:`TrainingResult` carries the single-run data the table
  collapses to one row.

Public API
----------
- :class:`ModelBrowserPage`
"""

from __future__ import annotations

import logging
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QLabel, QPushButton, QSplitter,
    QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec

logger = logging.getLogger(__name__)


#: Column ordering for the per-model table.  Each entry is
#: ``(header, key)`` where ``key`` is a dotted accessor consumed by
#: :meth:`ModelBrowserPage._extract_cell`.  Matches the Page 4 +
#: Page 5 vocabulary: five JC parameters then the three assessment
#: medians the user already recognises from the summary headers.
TABLE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Model",          "label"),
    ("A (MPa)",        "jc_params.A"),
    ("B (MPa)",        "jc_params.B"),
    ("n",              "jc_params.n"),
    ("C",              "jc_params.C"),
    ("m",              "jc_params.m"),
    ("RMSE median",    "summary.RMSE_median"),
    ("CCC median",     "summary.CCC_median"),
    ("Adequacy med.",  "summary.adequacy_ratio_median"),
)


class ModelBrowserPage(BaseWizardPage):
    """Per-model table linked to three fit-quality plots.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.training_result`` to
        enumerate models (single-run → one model, ensemble → one per
        seed) and the per-model ``AssessmentResult`` for both table
        metrics and plot data.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _table : QTableWidget
        Model table.  Single-row selection drives the plot pane.
    _refresh_btn : QPushButton
        Explicit re-populate trigger.  Auto-runs once on first
        ``initializePage`` but the user may want to re-pull after
        navigating back to earlier pages and forward again.
    _viz_tabs : QTabWidget
        Three tabs — RMSE vs Rate, CCC vs Rate, Adequacy Distribution.
    _plots : dict[str, BasePlotWidget]
        Keyed by plot id for the per-tab refresh path.
    _model_cache : list[dict]
        Parallel to table rows.  Each dict carries ``label`` /
        ``jc_params`` / ``summary`` / ``per_test`` so the selection
        handler doesn't need to walk the result objects again.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Model Browser")
        self.setSubTitle(
            "Per-model summary — pick a row to scope the three "
            "fit-quality plots to that specific model."
        )

        self._table: QTableWidget | None = None
        self._refresh_btn: QPushButton | None = None
        self._viz_tabs: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        self._model_cache: list[dict] = []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: model table + refresh button ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        table_group = self._create_group_box("Available Models")
        tg = QVBoxLayout(table_group)
        self._build_table(tg)
        lp.addWidget(table_group, stretch=1)

        btn_layout = QHBoxLayout()
        self._refresh_btn = QPushButton("Refresh Models")
        self._refresh_btn.setToolTip(
            "Re-pull the model list from state.  Useful after "
            "navigating back to an earlier page and forward again "
            "with new training results."
        )
        self._refresh_btn.clicked.connect(self._on_refresh)
        btn_layout.addWidget(self._refresh_btn)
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

        # Wider left pane than Pages 5/6 — the table carries 9
        # columns and benefits from breathing room; the plots still
        # get the majority share.
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        splitter.setSizes([450, 650])

        self._add_status_area()

    def _build_table(self, layout: QVBoxLayout) -> None:
        """Build the per-model table — single-row selection drives plots.

        Sorting is *off by default* and toggled around the populate
        loop in :meth:`_populate` to dodge Qt's only-1-row-survives
        bug when ``insertRow`` triggers a resort mid-insert.  Once
        rows are in, sorting flips back on so the user can sort
        interactively.
        """
        headers = [h for h, _ in TABLE_COLUMNS]
        self._table = QTableWidget(0, len(headers))
        self._table.setHorizontalHeaderLabels(headers)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setSortingEnabled(False)
        # currentCellChanged also fires for column moves; we filter to
        # row changes in the handler.
        self._table.currentCellChanged.connect(self._on_row_changed)
        layout.addWidget(self._table)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Populate the table on every entry and auto-select row 0.

        The user reaches this page after training has completed, so
        ``state.training_result`` is guaranteed populated by Page 3's
        gating.  Auto-selecting the first row gives the plot pane
        something useful on arrival without an extra click.
        """
        if not self.state.has_training_result():
            return
        self._populate_from_state()
        if self._table.rowCount() > 0:
            self._table.setCurrentCell(0, 0)

    def _on_refresh(self) -> None:
        """Re-pull the model list from state and re-render."""
        if not self.state.has_training_result():
            self.show_warning("No Results", "No training results in state yet.")
            return
        self._populate_from_state()
        if self._table.rowCount() > 0:
            self._table.setCurrentCell(0, 0)
        self.set_status(f"Loaded {self._table.rowCount()} model(s)")

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _populate_from_state(self) -> None:
        """Build the model list from state and fill the table.

        Single-run paths emit one entry; ensemble paths emit one entry
        per surviving seed.  The fallback "no models discoverable"
        case clears the table rather than raising — early-aborted
        ensembles or partial states are valid intermediate views.
        """
        result = self.state.training_result
        models: list[dict] = []

        if hasattr(result, "seed_results"):
            # EnsembleResult — iterate per-seed.
            for sr in result.seed_results:
                tr = getattr(sr, "training_result", None)
                models.append({
                    "label": getattr(sr, "label", f"seed_{sr.seed_index}"),
                    "jc_params": getattr(tr, "jc_params", {}) or {},
                    "summary": (getattr(sr, "assessment", {}) or {}).get("summary", {}),
                    "per_test": (getattr(sr, "assessment", {}) or {}).get("per_test", []),
                })
        elif result is not None:
            # Single TrainingResult — collapse to one row.  Use the
            # cohort-wide assessment off state since that's where the
            # single-run pipeline stashes it.
            assessment = self.state.assessment or {}
            models.append({
                "label": "single_run",
                "jc_params": getattr(result, "jc_params", {}) or {},
                "summary": assessment.get("summary", {}),
                "per_test": assessment.get("per_test", []),
            })

        self._model_cache = models
        self._fill_table(models)

    def _fill_table(self, models: list[dict]) -> None:
        """Write the model dicts into the table widget.

        Sorting toggled off during the insert loop to avoid the
        only-1-row-survives bug noted in :meth:`_build_table`.  Once
        rows are in, top / bottom CCC rows are tinted green / red so
        the user can spot best- and worst-performing seeds at a
        glance without sorting the table manually.
        """
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        for model in models:
            row = self._table.rowCount()
            self._table.insertRow(row)
            for col, (_, key) in enumerate(TABLE_COLUMNS):
                self._table.setItem(
                    row, col, QTableWidgetItem(self._extract_cell(model, key)),
                )
        self._apply_ccc_highlights(models)
        self._table.resizeColumnsToContents()
        self._table.setSortingEnabled(True)

    def _apply_ccc_highlights(self, models: list[dict]) -> None:
        """Tint top / bottom CCC rows green / red for fast visual scan.

        Skipped entirely when only one model is in play (single-run
        view, or an early-aborted ensemble) since highlighting a
        single row carries no comparative information.  For larger
        ensembles ``k = max(1, N // 4)`` rows are tinted on each end —
        a 12-seed run gets 3 green + 3 red, a 4-seed run gets 1 each.
        """
        n = len(models)
        if n < 2:
            return

        ranked = []
        for idx, model in enumerate(models):
            ccc = (model.get("summary") or {}).get("CCC_median")
            if ccc is None:
                continue
            try:
                ranked.append((idx, float(ccc)))
            except (TypeError, ValueError):
                continue
        if len(ranked) < 2:
            return

        ranked.sort(key=lambda x: x[1])
        k = max(1, min(3, n // 4 or 1))
        worst = {idx for idx, _ in ranked[:k]}
        best = {idx for idx, _ in ranked[-k:]}
        # If best / worst overlap (very small ensemble) the green wins
        # so the user still sees a "this is the top" signal.
        worst -= best

        green = QBrush(QColor(46, 125, 50, 80))   # subtle green tint
        red = QBrush(QColor(198, 40, 40, 80))     # subtle red tint
        for row in best:
            for col in range(self._table.columnCount()):
                item = self._table.item(row, col)
                if item:
                    item.setBackground(green)
        for row in worst:
            for col in range(self._table.columnCount()):
                item = self._table.item(row, col)
                if item:
                    item.setBackground(red)

    def _extract_cell(self, model: dict, key: str) -> str:
        """Format one model attribute for table display.

        Supports dotted paths (``jc_params.A`` / ``summary.RMSE_median``)
        and applies a sensible default precision per known key.  Unknown
        keys fall back to ``str(value)`` so adding new columns doesn't
        require touching this routine.
        """
        head, _, tail = key.partition(".")
        if tail:
            container = model.get(head, {}) or {}
            value = container.get(tail)
        else:
            value = model.get(head)

        if value is None:
            return "—"
        if isinstance(value, str):
            return value
        try:
            # Pick precision based on the magnitude of the typical
            # metric — JC C is O(1e-3), CCC is O(1) with 4 decimals
            # of interest, RMSE / A / B are integers in MPa terms.
            if key in ("jc_params.A", "jc_params.B", "summary.RMSE_median"):
                return f"{value:.1f}"
            if key in ("jc_params.n", "jc_params.m", "summary.adequacy_ratio_median"):
                return f"{value:.3f}"
            if key == "jc_params.C":
                return f"{value:.4f}"
            if key == "summary.CCC_median":
                return f"{value:.4f}"
            return f"{value:.3f}"
        except (TypeError, ValueError):
            return str(value)

    # ------------------------------------------------------------------
    # Selection → plots
    # ------------------------------------------------------------------

    def _on_row_changed(
        self,
        current_row: int,
        current_col: int,
        previous_row: int,
        previous_col: int,
    ) -> None:
        """Re-render the three plots when the active row changes.

        ``currentCellChanged`` fires for both row *and* column moves;
        ignore column-only moves to avoid wasted refreshes when the
        user header-clicks or arrow-keys sideways.
        """
        if current_row == previous_row:
            return
        if current_row < 0 or current_row >= len(self._model_cache):
            return
        model = self._model_cache[current_row]
        self._render_plots(model.get("per_test", []), model.get("label", "?"))

    def _render_plots(self, per_test: list[dict], label: str) -> None:
        """Refresh all three figures for the active model."""
        self._plot_rmse_vs_rate(per_test, label)
        self._plot_ccc_vs_rate(per_test, label)
        self._plot_adequacy_distribution(per_test, label)

    def _plot_rmse_vs_rate(self, per_test: list[dict], label: str) -> None:
        """Scatter of RMSE (MPa) against mean |ε̇|, with median reference.

        Mirrors :meth:`ModelAssessorPage._plot_rmse_vs_rate` but the
        title carries the model label so the user always knows which
        row's data is on screen.
        """
        plot = self._plots.get("rmse_vs_rate")
        if plot is None:
            return
        plot.clear()
        if not per_test:
            plot.refresh()
            return

        import numpy as np

        try:
            rates = np.asarray([
                float(t.get("strain_rate_mean", 0.0)) for t in per_test
            ])
            rmses = np.asarray([float(t.get("RMSE", 0.0)) for t in per_test])
            median_rmse = float(np.median(rmses))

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
            plot.set_title(f"{label} — RMSE vs Rate")
            plot.set_xlabel("Mean |Strain Rate| (/s)")
            plot.set_ylabel("RMSE (MPa)")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot RMSE vs rate for %s: %s", label, e)

    def _plot_ccc_vs_rate(self, per_test: list[dict], label: str) -> None:
        """Scatter of CCC against mean |ε̇|, with the 0.95 reference line."""
        plot = self._plots.get("ccc_vs_rate")
        if plot is None:
            return
        plot.clear()
        if not per_test:
            plot.refresh()
            return

        import numpy as np

        try:
            rates = np.asarray([
                float(t.get("strain_rate_mean", 0.0)) for t in per_test
            ])
            cccs = np.asarray([float(t.get("CCC", 0.0)) for t in per_test])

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
            plot.set_title(f"{label} — CCC vs Rate")
            plot.set_xlabel("Mean |Strain Rate| (/s)")
            plot.set_ylabel("CCC")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot CCC vs rate for %s: %s", label, e)

    def _plot_adequacy_distribution(self, per_test: list[dict], label: str) -> None:
        """Histogram of the JC adequacy ratio ``RMSE_r / RMSE``.

        Real ``ax.hist`` via ``get_axes`` — mirrors the Page 5 fix.
        Non-matplotlib backends get a marker-line fallback on bin
        centres.
        """
        plot = self._plots.get("adequacy_dist")
        if plot is None:
            return
        plot.clear()
        if not per_test:
            plot.refresh()
            return

        import numpy as np

        try:
            values = np.asarray([
                float(t.get("adequacy_ratio", 0.0)) for t in per_test
            ])
            if len(values) == 0:
                plot.refresh()
                return
            n_bins = max(5, len(values) // 2)

            if hasattr(plot, "get_axes"):
                ax = plot.get_axes()
                ax.hist(
                    values, bins=n_bins,
                    color="#4682b4", edgecolor="#1f4e79", alpha=0.85,
                )
                ax.set_xlabel("Adequacy Ratio (RMSE_r / RMSE)")
                ax.set_ylabel("Count")
                ax.grid(True, alpha=0.3)
                ax.set_title(f"{label} — Adequacy Distribution")
            else:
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
                plot.set_title(f"{label} — Adequacy Distribution")
            plot.refresh()
        except Exception as e:
            logger.warning(
                "Failed to plot adequacy distribution for %s: %s", label, e,
            )

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset the table, the plots, and the model cache after a restart."""
        if self._table:
            self._table.setRowCount(0)
        for plot in self._plots.values():
            if plot:
                plot.clear()
        self._model_cache = []
