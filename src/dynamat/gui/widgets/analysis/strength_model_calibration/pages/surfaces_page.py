"""Surfaces Page — per-test trajectory predictions split across NN and JC plots.

Role
----
Page 8 of the JC-PINN Calibration Wizard.  Mirrors notebook cell
``18`` (Section 7.1, *Trajectory Predictions — In-Distribution*): for
a single picked test the page shows two stress-strain panels —
observed scatter behind the NN model line on one tab, observed
scatter behind the JC model line on the other.  Where the notebook
re-runs the cell with a fresh random test, the GUI replaces the dice
with a per-test table on the left; clicking a row swaps which test
the two plots reflect.

Reuses the table-plot pattern Page 6 (Residual Overlay) established
with the right pane holding the panels in a :class:`QTabWidget` —
same idiom as Pages 4, 5, 7, 9 so the wizard reads consistently end
to end.  Splitting "NN agreement" and "JC agreement" into separate
tabs (instead of overlaying them on one axes) keeps the model lines
visually unambiguous when the two predictions sit close together.

Inputs come from ``<artefact_dir>/surfaces/trajectory_predictions.csv``
written by :meth:`SurfaceGenerator.generate_trajectory_predictions`.
The CSV is parsed once on page entry and cached per ``test_id`` so
row selection only re-renders, not re-parses.

Ontology Terms
--------------
None directly read or written.  Inputs are pure surfacing of the
trajectory-predictions CSV; the upstream surface generator that wrote
it reads ``dyn:Stress`` / ``dyn:Strain`` series internally, but here
only CSV column names are in play.

Related Modules
---------------
- :mod:`.residual_overlay_page` — Page 6; same table-plot pattern
  with one overlay plot instead of two side-by-side.
- :mod:`.model_assessor_page` — Page 5; owns the per-test
  assessment data feeding both this page's table and Page 6's table.
- :mod:`dynamat.models.JC_PINN.assessment.surfaces` —
  :meth:`SurfaceGenerator.generate_trajectory_predictions` writes
  the CSV consumed here.

Public API
----------
- :class:`SurfacesPage`
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QLabel, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec

logger = logging.getLogger(__name__)


class SurfacesPage(BaseWizardPage):
    """Per-test trajectory predictions — NN | JC side-by-side plots.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.assessment`` for the
        per-test metrics table (with ensemble median-seed fallback,
        same pattern as Pages 5 / 6) and ``state.output_dir`` to find
        the surface-generator CSV.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _table : QTableWidget
        Per-test metrics table.  Single-row selection drives both
        plots in the right pane.
    _selection_label : QLabel
        Info strip below the table showing which test the plots
        reflect plus its three headline metrics.
    _tab_widget : QTabWidget
        Two tabs — NN vs Data and JC vs Data.
    _nn_plot, _jc_plot : BasePlotWidget
        Plot widgets for the two tabs.
    _per_test_cache : list[dict]
        Parallel to table rows.  Same shape as
        :class:`ResidualOverlayPage._per_test_cache`.
    _trajectory_cache : dict[str, dict[str, np.ndarray]]
        Test-id-keyed cache of trajectory arrays parsed from the CSV
        once on page entry.  Each value carries ``strain`` /
        ``stress_obs`` / ``sigma_nn`` / ``sigma_jc`` / ``w_point``
        numpy arrays.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Surfaces — Trajectory Predictions")
        self.setSubTitle(
            "Per-test NN and JC stress-strain predictions overlaid on "
            "the observed data — click a row to switch tests."
        )

        self._table: QTableWidget | None = None
        self._selection_label: QLabel | None = None
        self._tab_widget: QTabWidget | None = None
        self._nn_plot = None
        self._jc_plot = None
        self._per_test_cache: list[dict] = []
        self._trajectory_cache: dict[str, dict[str, np.ndarray]] = {}

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left per-test-table pane + right two-tab (NN | JC) plot pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: table + selection-info strip ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        table_group = self._create_group_box("Per-Test Metrics")
        tg = QVBoxLayout(table_group)
        self._build_table(tg)
        lp.addWidget(table_group, stretch=1)

        self._selection_label = QLabel("Select a test row to render its predictions.")
        # Light gray italic on the dark status panel keeps the empty
        # affordance readable; switches to white once a test is
        # picked — mirrors Page 6.
        self._selection_label.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        self._selection_label.setWordWrap(True)
        lp.addWidget(self._selection_label)

        splitter.addWidget(left_pane)

        # ── Right pane: two tabs — NN vs Data, JC vs Data ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        self._tab_widget = QTabWidget()
        self._nn_plot = self._create_plot(
            tab_widget=self._tab_widget, tab_name="NN vs Data",
        )
        self._jc_plot = self._create_plot(
            tab_widget=self._tab_widget, tab_name="JC vs Data",
        )
        rp.addWidget(self._tab_widget, stretch=1)

        splitter.addWidget(right_pane)

        # 40 / 60 split — same allocation as Pages 5 and 6 (single
        # plot pane) since the tab idiom replaces the wider canvas
        # the side-by-side layout needed.
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([440, 660])

        self._add_status_area()

    def _build_table(self, layout: QVBoxLayout) -> None:
        """Per-test metrics table — single-row selection drives both plots.

        Same 7-column schema as Pages 5 / 6 so the data view stays
        recognisable across pages.  Sorting toggled off during the
        insert loop (Qt resorts on every ``insertRow`` — with sorting
        on mid-insert only the row at the current sort position
        survives) and re-enabled afterwards.
        """
        cols = ["Test ID", "RMSE", "NRMSE", "CCC", "Mean Bias", "rho_e", "Adequacy"]
        self._table = QTableWidget(0, len(cols))
        self._table.setHorizontalHeaderLabels(cols)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setSortingEnabled(False)
        # currentCellChanged fires for row *and* column moves; filter
        # to row changes in the handler.
        self._table.currentCellChanged.connect(self._on_row_changed)
        layout.addWidget(self._table)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Parse the trajectory CSV, populate the table, render row 0.

        The trajectory CSV is parsed once on every page entry rather
        than cached across visits — the user may have re-trained
        upstream and an old cache would silently serve stale data.
        Auto-selecting row 0 gives the user a populated view on
        arrival without an extra click.
        """
        if not self.state.has_training_result():
            return
        assessment = self._resolve_assessment()
        if not assessment:
            return
        per_test = assessment.get("per_test", [])

        self._load_trajectory_cache()
        self._populate_table(per_test)
        if per_test:
            self._table.setCurrentCell(0, 0)

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _resolve_assessment(self) -> dict | None:
        """Single-seed → ensemble median-seed fallback, same as Pages 5 / 6."""
        if self.state.assessment:
            return self.state.assessment
        result = self.state.training_result
        if not (
            hasattr(result, "median_seed_index")
            and hasattr(result, "seed_results")
        ):
            return None
        try:
            median_sr = result.seed_results[result.median_seed_index]
        except (IndexError, AttributeError):
            return None
        return getattr(median_sr, "assessment", None)

    def _resolve_artefact_dir(self) -> Path | None:
        """Pick the directory under which surface artefacts live.

        Single-seed runs write into ``state.output_dir / surfaces``;
        ensemble runs write per-seed under
        ``<output_dir>/<seed_label>/surfaces``.  Median seed is the
        representative single view — same heuristic as Pages 5 / 6.
        """
        if not self.state.output_dir:
            return None
        root = Path(self.state.output_dir)
        if (root / "surfaces" / "trajectory_predictions.csv").exists():
            return root
        result = self.state.training_result
        if hasattr(result, "median_seed_index") and hasattr(result, "seed_results"):
            try:
                return Path(result.seed_results[result.median_seed_index].output_dir)
            except (IndexError, AttributeError):
                return None
        return root

    def _load_trajectory_cache(self) -> None:
        """Parse ``trajectory_predictions.csv`` into a test-id-keyed cache.

        Rows accumulate per ``test_id`` then collapse to numpy arrays
        so the per-row render path just looks up by id and feeds the
        plot widgets directly.  A missing CSV leaves the cache empty
        and individual renders fall back to a clear-canvas + status
        message.
        """
        self._trajectory_cache = {}
        artefact_dir = self._resolve_artefact_dir()
        if artefact_dir is None:
            return
        csv_path = artefact_dir / "surfaces" / "trajectory_predictions.csv"
        if not csv_path.exists():
            logger.warning(
                "Trajectory predictions CSV missing at %s", csv_path,
            )
            return

        try:
            buckets: dict[str, dict[str, list[float]]] = {}
            with open(csv_path, "r", newline="") as f:
                for row in csv.DictReader(f):
                    tid = row.get("test_id", "")
                    if not tid:
                        continue
                    bucket = buckets.setdefault(tid, {
                        "strain":     [],
                        "stress_obs": [],
                        "sigma_nn":   [],
                        "sigma_jc":   [],
                        "w_point":    [],
                    })
                    bucket["strain"].append(float(row["strain"]))
                    bucket["stress_obs"].append(float(row["stress_obs"]))
                    bucket["sigma_nn"].append(float(row["sigma_nn"]))
                    bucket["sigma_jc"].append(float(row["sigma_jc"]))
                    try:
                        bucket["w_point"].append(float(row.get("w_point", 0)))
                    except (TypeError, ValueError):
                        bucket["w_point"].append(0.0)
            for tid, b in buckets.items():
                self._trajectory_cache[tid] = {
                    k: np.asarray(v) for k, v in b.items()
                }
        except Exception as e:
            logger.warning("Failed to parse trajectory CSV %s: %s", csv_path, e)
            self._trajectory_cache = {}

    def _populate_table(self, per_test: list[dict]) -> None:
        """Fill the table from a per-test metric list.

        Caches the list on ``self._per_test_cache`` parallel to the
        table rows so the selection handler can look up the active
        test's dict by row index — saves re-parsing cell text and
        guarantees the plots and label always agree about which test
        is selected even if the user sorts the table.
        """
        self._per_test_cache = list(per_test)
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        for test_metrics in per_test:
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(
                row, 0, QTableWidgetItem(test_metrics.get("test_id", ""))
            )
            self._table.setItem(
                row, 1, QTableWidgetItem(f"{test_metrics.get('RMSE', 0):.2f}")
            )
            self._table.setItem(
                row, 2, QTableWidgetItem(f"{test_metrics.get('NRMSE', 0):.4f}")
            )
            self._table.setItem(
                row, 3, QTableWidgetItem(f"{test_metrics.get('CCC', 0):.4f}")
            )
            self._table.setItem(
                row, 4, QTableWidgetItem(f"{test_metrics.get('mean_bias', 0):.2f}")
            )
            self._table.setItem(
                row, 5, QTableWidgetItem(f"{test_metrics.get('rho_e', 0):.3f}")
            )
            self._table.setItem(
                row, 6,
                QTableWidgetItem(f"{test_metrics.get('adequacy_ratio', 0):.3f}"),
            )
        self._table.resizeColumnsToContents()
        self._table.setSortingEnabled(True)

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
        """Re-render both plots when the selected row changes.

        Ignores column-only moves so header clicks and arrow-key
        sideways navigation don't trigger wasted refreshes.
        """
        if current_row == previous_row:
            return
        if current_row < 0:
            return
        try:
            metrics = self._per_test_cache[current_row]
        except IndexError:
            return
        self._update_selection_label(metrics)
        self._render_plots(metrics)

    def _update_selection_label(self, metrics: dict) -> None:
        """Update the info strip — white text on the dark status panel."""
        test_id = metrics.get("test_id", "?")
        ccc = metrics.get("CCC")
        rmse = metrics.get("RMSE")
        adequacy = metrics.get("adequacy_ratio")
        bits = [f"Selected: {test_id}"]
        if ccc is not None:
            bits.append(f"CCC={ccc:.3f}")
        if rmse is not None:
            bits.append(f"RMSE={rmse:.2f} MPa")
        if adequacy is not None:
            bits.append(f"Adequacy={adequacy:.3f}")
        self._selection_label.setText("  ·  ".join(bits))
        self._selection_label.setStyleSheet("color: white; padding: 4px;")

    def _render_plots(self, metrics: dict) -> None:
        """Load the active test's trajectory arrays and draw both panels."""
        test_id = metrics.get("test_id", "")
        traj = self._trajectory_cache.get(test_id)

        if traj is None:
            # Missing trajectory data — clear canvases with a hint.
            for plot, label in ((self._nn_plot, "NN"), (self._jc_plot, "JC")):
                if plot is None:
                    continue
                plot.clear()
                plot.set_title(f"{label}: trajectory CSV row missing for {test_id}")
                plot.refresh()
            return

        mask = traj["w_point"] > 0
        if not mask.any():
            # All-masked-out → fall back to the full series.
            mask = np.ones_like(traj["w_point"], dtype=bool)

        strain = traj["strain"][mask]
        obs = traj["stress_obs"][mask]
        nn = traj["sigma_nn"][mask]
        jc = traj["sigma_jc"][mask]

        self._render_panel(
            self._nn_plot,
            strain=strain, obs=obs, model=nn,
            model_label="NN", model_color="#1f77b4", model_linestyle="-",
            title=f"NN vs Data — {test_id}",
        )
        self._render_panel(
            self._jc_plot,
            strain=strain, obs=obs, model=jc,
            model_label="JC", model_color="#d62728", model_linestyle="--",
            title=f"JC vs Data — {test_id}",
        )

    def _render_panel(
        self,
        plot,
        *,
        strain: np.ndarray,
        obs: np.ndarray,
        model: np.ndarray,
        model_label: str,
        model_color: str,
        model_linestyle: str,
        title: str,
    ) -> None:
        """Render one of the two side-by-side panels.

        Observed scatter sits behind a model line — mirrors notebook
        cell ``18``.  TraceSpec direct (not SignalSpec) so we can
        pass marker for the scatter and linestyle for the line in
        one batch ``plot_traces`` call.
        """
        if plot is None:
            return
        plot.clear()
        try:
            specs = [
                TraceSpec(
                    x=strain, y=obs,
                    label="Data",
                    style={
                        "color": "#888888",
                        "marker": "o",
                        "linestyle": "None",
                        "alpha": 0.5,
                    },
                ),
                TraceSpec(
                    x=strain, y=model,
                    label=model_label,
                    style={
                        "color": model_color,
                        "linestyle": model_linestyle,
                        "linewidth": 1.5,
                    },
                ),
            ]
            plot.plot_traces(specs)
            plot.set_title(title)
            plot.set_xlabel("Strain")
            plot.set_ylabel("Stress (MPa)")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to render %s panel: %s", model_label, e)

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset table, label, both plots, and caches after a restart."""
        if self._table:
            self._table.setRowCount(0)
        if self._selection_label:
            self._selection_label.setText(
                "Select a test row to render its predictions."
            )
            self._selection_label.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )
        for plot in (self._nn_plot, self._jc_plot):
            if plot:
                plot.clear()
        self._per_test_cache = []
        self._trajectory_cache = {}
