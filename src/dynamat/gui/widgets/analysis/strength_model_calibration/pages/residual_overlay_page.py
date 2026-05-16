"""Residual Overlay Page — per-test observed/NN/JC overlay driven by table selection.

Role
----
Page 6 of the JC-PINN Calibration Wizard.  Where Page 5 (Model
Assessor) shows the *cohort* fit quality at a glance, this page lets
the user drill into a *single* test at a time: pick a row in the
per-test metrics table and the plot panel switches to that test's
σ_obs / σ_NN / σ_JC overlay with the loading window highlighted.

Mirrors the residual-overlay block of
``notebooks/JC-PINN/JC_PINN_Evaluation.ipynb`` (cell ``9``).  The
notebook renders the worst-3 + best-3 by CCC in a static grid; the
GUI replaces that grid with a row-click interaction so every test is
reachable without the page growing unbounded.

Data flow:

- Per-test metrics table is populated from ``state.assessment``
  (ensemble runs fall back to the median seed's per-seed assessment,
  same pattern as Pages 4 and 5).
- Each row corresponds to a per-test residual CSV the assessor wrote
  during training at
  ``<artefact_dir>/assessment/residuals/<test_id_slug>_residual.csv``
  with columns ``strain`` / ``sigma_obs`` / ``sigma_nn`` / ``sigma_jc`` /
  ``in_window`` (plus a few extras).  Slug rule matches
  :meth:`ModelAssessor._write_residual_csv`:
  ``test_id.replace("-", "_").replace(" ", "_")``.
- Row selection → plot reload.  The plot widget has no portable
  ``axvspan`` API across the matplotlib / plotly backends, so the
  loading window is marked with two vertical reference lines instead
  of a shaded region.

Ontology Terms
--------------
None directly read or written.  Inputs are pure surfacing of the
:class:`AssessmentResult` dict (per-test list) and the per-test
residual CSVs produced by :class:`ModelAssessor`.

Related Modules
---------------
- :mod:`.model_assessor_page` — Page 5; owns the per-test data
  surface this page reads.  The two tables are independent widget
  instances populated from the same source so the data view stays
  consistent across both pages.
- :mod:`dynamat.models.JC_PINN.assessment.model_assessor` — writes
  ``<assessment_dir>/residuals/<slug>_residual.csv`` per test; this
  page consumes those files.

Public API
----------
- :class:`ResidualOverlayPage`
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QLabel, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ...shared.components import SignalSpec, multi_signal_specs

logger = logging.getLogger(__name__)


class ResidualOverlayPage(BaseWizardPage):
    """Row-linked per-test residual overlay.

    The page's left pane holds a per-test metrics table sized to the
    same 7-column schema Page 5 uses.  The right pane holds one plot
    widget that re-renders whenever the user picks a different row.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Residual Overlay")
        self.setSubTitle(
            "Per-test observed vs NN vs JC overlay — click a row to "
            "switch tests."
        )

        self._table: QTableWidget | None = None
        self._selection_label: QLabel | None = None
        self._plot = None
        # Cached per_test list parallel to table rows so the selection
        # handler can look up the metrics row by index without
        # re-parsing the table cells.
        self._per_test_cache: list[dict] = []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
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

        # Selection-info strip — shows which test the plot reflects,
        # plus its three headline numbers so the user doesn't need to
        # squint at the table when interpreting the plot.
        self._selection_label = QLabel("Select a test row to render its overlay.")
        # Light gray italic on the dark status panel keeps the
        # "empty / nothing selected" affordance readable; switches to
        # plain white once a test is picked.
        self._selection_label.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        self._selection_label.setWordWrap(True)
        lp.addWidget(self._selection_label)

        splitter.addWidget(left_pane)

        # ── Right pane: single overlay plot ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        plot_group = self._create_group_box("Residual Overlay")
        pg = QVBoxLayout(plot_group)
        self._plot = self._create_plot(layout=pg, label="Residual Overlay")
        rp.addWidget(plot_group, stretch=1)

        splitter.addWidget(right_pane)

        # Same 40 / 60 default as Pages 2, 4, and 5.
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([400, 600])

        self._add_status_area()

    def _build_table(self, layout: QVBoxLayout) -> None:
        """Per-test metrics table — single-row selection drives the plot.

        Same 7-column schema as Page 5 so the data view stays
        recognisable across pages.  Sorting is enabled (toggled off
        only during the insert loop in :meth:`_populate_table` to
        avoid the only-1-row-survives bug Qt creates by resorting on
        every ``insertRow`` call).
        """
        cols = ["Test ID", "RMSE", "NRMSE", "CCC", "Mean Bias", "rho_e", "Adequacy"]
        self._table = QTableWidget(0, len(cols))
        self._table.setHorizontalHeaderLabels(cols)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setSortingEnabled(False)
        # currentItemChanged also fires for column changes; we filter
        # to row changes via ``currentRowChanged`` instead.
        self._table.currentCellChanged.connect(self._on_row_changed)
        layout.addWidget(self._table)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Auto-populate the table and render the first test's overlay.

        Unlike Page 5 (which gates the table behind a Compute button
        because the table is a data view), here the table *is* the
        navigation: nothing to plot until at least one row is
        selected, so we fill it eagerly + auto-select row 0 to give
        the user something useful on arrival.
        """
        if not self.state.has_training_result():
            return
        assessment = self._resolve_assessment()
        if not assessment:
            return
        per_test = assessment.get("per_test", [])
        self._populate_table(per_test)
        if per_test:
            # Trigger the row-change handler to render the first
            # test.  setCurrentCell fires currentCellChanged with
            # (0, 0, -1, -1).
            self._table.setCurrentCell(0, 0)

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _resolve_assessment(self) -> dict | None:
        """Same single-seed → ensemble median-seed fallback as Pages 4 and 5.

        Kept inline rather than imported from Page 5 so each page
        stays self-contained; the logic is small and copying it
        avoids cross-page coupling that would break if Page 5's
        internals change.
        """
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
        """Pick the directory under which assessor artefacts live.

        Single-seed runs write into ``state.output_dir`` directly;
        ensemble runs write per-seed under ``<output_dir>/<seed_label>``
        and the median seed is the representative single view.  Same
        heuristic as :meth:`EvaluationPage._resolve_artefact_dir`.
        """
        if not self.state.output_dir:
            return None
        root = self.state.output_dir
        if (root / "assessment" / "per_test_metrics.csv").exists():
            return root
        # Fall back: the per-seed assessor wrote per_test_metrics.csv
        # under the seed dir for ensemble runs.
        result = self.state.training_result
        if hasattr(result, "median_seed_index") and hasattr(result, "seed_results"):
            try:
                return result.seed_results[result.median_seed_index].output_dir
            except (IndexError, AttributeError):
                return None
        # Final fallback — return root anyway; per-test CSVs may still
        # exist there even if the manifest CSV doesn't (e.g. a
        # truncated ensemble where the seed dirs are populated).
        return root

    def _populate_table(self, per_test: list[dict]) -> None:
        """Fill the table from a per-test metric list.

        Caches the list on ``self._per_test_cache`` parallel to the
        table rows so the selection handler can look up the active
        test's dict by row index — saves re-parsing cell text and
        guarantees the plot and label always agree about which test
        is selected even if the user sorts the table.

        Sorting is disabled during the insert loop (Qt resorts on
        every ``insertRow`` — with sorting on mid-insert only the row
        at the current sort position survives) and re-enabled
        afterwards.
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
    # Selection → plot
    # ------------------------------------------------------------------

    def _on_row_changed(
        self,
        current_row: int,
        current_col: int,
        previous_row: int,
        previous_col: int,
    ) -> None:
        """React to row selection by re-rendering the overlay plot.

        ``currentCellChanged`` fires for both row *and* column moves;
        we ignore column-only moves to avoid re-rendering on header
        clicks or arrow-key navigation within the same row.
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
        self._render_overlay(metrics)

    def _update_selection_label(self, metrics: dict) -> None:
        """Update the info strip with the active test's headline numbers."""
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
        # White font — selection-info strip sits on the wizard's dark
        # status panel where the default black/gray washes out.
        self._selection_label.setStyleSheet("color: white; padding: 4px;")

    def _render_overlay(self, metrics: dict) -> None:
        """Load the selected test's residual CSV and render the overlay."""
        if self._plot is None:
            return
        self._plot.clear()

        artefact_dir = self._resolve_artefact_dir()
        if artefact_dir is None:
            self._plot.refresh()
            return

        test_id = metrics.get("test_id", "")
        slug = test_id.replace("-", "_").replace(" ", "_")
        csv_path = artefact_dir / "assessment" / "residuals" / f"{slug}_residual.csv"
        if not csv_path.exists():
            logger.warning(
                "Residual CSV missing for %s at %s", test_id, csv_path,
            )
            self._plot.set_title(f"Residual CSV not found for {test_id}")
            self._plot.refresh()
            return

        try:
            import numpy as np

            strain: list[float] = []
            sigma_obs: list[float] = []
            sigma_nn: list[float] = []
            sigma_jc: list[float] = []
            in_window: list[int] = []
            with open(csv_path, "r", newline="") as f:
                for row in csv.DictReader(f):
                    strain.append(float(row["strain"]))
                    sigma_obs.append(float(row["sigma_obs"]))
                    sigma_nn.append(float(row["sigma_nn"]))
                    sigma_jc.append(float(row["sigma_jc"]))
                    try:
                        in_window.append(int(float(row["in_window"])))
                    except (KeyError, ValueError):
                        in_window.append(0)

            if not strain:
                return

            strain_arr = np.asarray(strain)
            signals = [
                SignalSpec(
                    label="Observed",
                    x=strain_arr, y=np.asarray(sigma_obs),
                    color="#000000",
                    linestyle="-", linewidth=1.0,
                ),
                SignalSpec(
                    label="NN",
                    x=strain_arr, y=np.asarray(sigma_nn),
                    color="#1f77b4",
                    linestyle="-", linewidth=1.0,
                ),
                SignalSpec(
                    label="JC",
                    x=strain_arr, y=np.asarray(sigma_jc),
                    color="#d62728",
                    linestyle="--", linewidth=0.8,
                ),
            ]
            self._plot.plot_traces(multi_signal_specs(signals))

            # Loading-window markers — two vertical reference lines at
            # the first / last sample whose in_window flag is 1.  The
            # plot widget has no axvspan-equivalent across backends, so
            # bracketing lines are the portable substitute.
            in_window_arr = np.asarray(in_window)
            window_mask = in_window_arr == 1
            if window_mask.any() and hasattr(self._plot, "add_reference_line"):
                win_strains = strain_arr[window_mask]
                try:
                    self._plot.add_reference_line(
                        "v", float(win_strains[0]),
                        color="green", linestyle=":", alpha=0.5,
                        label="window start",
                    )
                    self._plot.add_reference_line(
                        "v", float(win_strains[-1]),
                        color="green", linestyle=":", alpha=0.5,
                        label="window end",
                    )
                except Exception:
                    pass

            ccc = metrics.get("CCC")
            title = test_id if ccc is None else f"{test_id}  ·  CCC={ccc:.3f}"
            self._plot.set_title(title)
            self._plot.set_xlabel("True Strain")
            self._plot.set_ylabel("Stress (MPa)")
            self._plot.enable_grid()
            self._plot.refresh()
        except Exception as e:
            logger.warning(
                "Failed to render residual overlay for %s: %s", test_id, e,
            )

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset table, label, and plot so stale state doesn't linger after restart."""
        if self._table:
            self._table.setRowCount(0)
        if self._selection_label:
            self._selection_label.setText(
                "Select a test row to render its overlay."
            )
            self._selection_label.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )
        if self._plot:
            self._plot.clear()
        self._per_test_cache = []
