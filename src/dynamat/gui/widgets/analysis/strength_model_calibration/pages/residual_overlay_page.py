"""Residual Overlay Page — per-test observed/NN/JC overlay driven by table selection.

Role
----
Page 6 of the Strength-Model Calibration Wizard.  Where Page 5 (Model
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

- Per-test metrics table is populated from ``state.assessment``;
  ensemble runs route through :class:`EnsembleAssessor` via
  ``state.get_ensemble_assessment()``, so the table shows cross-seed
  medians ± IQR — no median-seed stand-in.
- The ensemble overlay draws the ensemble *itself*, not just its
  members: the pointwise-median NN trace across the seeds (the same
  aggregation the card, the OOD surfaces, and the MAT_224 export
  use) and the consensus parameter vector evaluated through the
  constitutive model along the test's measured trajectory.  The N
  per-seed traces stay visible underneath as context, colored by
  per-seed CCC.
- Each row's overlay is rendered from the in-memory
  ``per_test_arrays`` dict on the same :class:`AssessmentResult`
  (keyed by raw ``test_id``).  The assessor builds these arrays
  every run regardless of whether the user opted into per-test CSV
  persistence at Export time — so this page works without any disk
  artefacts in the trainer tree.  Pre-2026-05-19 versions of this
  page parsed the per-test CSVs back from
  ``<artefact_dir>/assessment/residuals/<slug>_residual.csv``;
  switched to in-memory after the assessor's ``write_residuals``
  flag landed (commit 3d40ed1 — gated the CSV write off by default
  to keep the destination tree free of diagnostic-only artefacts
  that N-scale by tests × ensemble seeds).
- Row selection → plot reload.  The plot widget has no portable
  ``axvspan`` API across the matplotlib / plotly backends, so the
  loading window is marked with two vertical reference lines instead
  of a shaded region.
- **The σ_NN / σ_model traces stop at the window edge; the observed
  trace does not.**  Since 2026-08-07 the assessor leaves the four
  model-derived columns NaN outside the loading window, where a
  prediction is undefined rather than merely unsupervised — see
  :class:`PerTestArrays`.  Nothing here filters: matplotlib breaks a
  line at NaN and drops those samples from autoscale on its own, which
  is what keeps the y-axis on the data.  Before that change the tail of
  ``DYNML_SS316_0009`` plotted a flat 4594.8 MPa against a 1070.9 MPa
  observed peak, and the axis scaled to the artefact.
- Top / bottom CCC rows are tinted green / red on populate so the
  user can spot the best / worst-fit tests at a glance before
  clicking through them — same heuristic as
  :meth:`ModelBrowserPage._apply_ccc_highlights` on Page 7.

Which network the residuals describe
------------------------------------
A run is many networks, and the answer used to be invisible here.  The
Snapshot group names it ("Residuals describe: best_clean") and offers
a Rebuild that re-derives from another stage.

That control is deliberately the **same global action** the Export
page offers, not a page-local preview: a rebuild replaces
``state.assessment`` / ``state.uncertainty`` wholesale and repatches
the :class:`TrainingResult`, so Pages 4, 5, 6, and 12 all move
together and there is one answer to "which network am I looking at".
Both entry points route through :mod:`._snapshot_rebuild`, so the
state transition cannot diverge between them.

Since 2026-08-07 a *fresh* run already lands on its deliverable —
``training_worker._resolve_deliverable`` picks ``best_clean`` (else
``final``) and the assessor, the Hessian, and the surface generator
all run against it — so the group usually opens showing ``best_clean``
with Rebuild disarmed.  Runs trained before that are final-epoch and
can be brought forward here.

Ontology Terms
--------------
- ``dyn:hasExportSnapshot`` — read to display the current stage,
  written when a rebuild completes (via :mod:`._snapshot_rebuild`).
- ``dyn:hasSurfaceTstarRef`` — read for the σ-slice reference
  temperature a rebuild bakes into ``surfaces/``.

Otherwise the page is pure surfacing of the :class:`AssessmentResult`
dict (per-test list) and the per-test residual CSVs produced by
:class:`ModelAssessor`.

Related Modules
---------------
- :mod:`.model_assessor_page` — Page 5; owns the per-test data
  surface this page reads.  The two tables are independent widget
  instances populated from the same source so the data view stays
  consistent across both pages.
- :mod:`dynamat.models.calibration.pinn.assessment.model_assessor` — produces
  the per-test arrays this page renders from.  The assessor's
  ``per_test_arrays`` field is the source of truth; its on-disk
  CSV family is opt-in and not consulted here.

Public API
----------
- :class:`ResidualOverlayPage`
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QLabel, QPushButton,
    QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
# NOTE: ``plot_residual_overlay_arrays`` is imported at its call site in
# :meth:`_render_single_overlay`.  This module is reached from the startup
# path via ``widgets/__init__`` -> ``analysis`` -> ``strength_model_calibration``
# -> ``pages/__init__``, and a module-level import forces the plotting
# facade to resolve immediately.  See the lazy-import contract in
# ``dynamat/gui/widgets/plotting/__init__.py``.
from . import _snapshot_rebuild
from ..constants import DYN_NS
from ._metric_table import (
    TABLE_METRICS, metric_cell_item, metrics_at, tag_row_index,
)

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
            "Per-test observed vs NN vs model overlay — click a row to "
            "switch tests."
        )

        self._table: QTableWidget | None = None
        self._selection_label: QLabel | None = None
        self._plot = None
        self._regen_btn: QPushButton | None = None
        # Snapshot controls — the same global rebuild the Export page
        # offers, surfaced here because this is where the user asks
        # "which network am I looking at?".
        self._snapshot_group: QWidget | None = None
        self._stage_combo: QComboBox | None = None
        self._stage_label: QLabel | None = None
        self._rebuild_btn: QPushButton | None = None
        self._rebuild_worker = None
        self._pending_tstar_ref: float | None = None
        # Cached per_test list in populate order.  Rows point back
        # into it through the ``METRICS_ROLE`` index stamped on each
        # column-0 item — *not* through the row number, which stops
        # matching the moment the table sorts.
        self._per_test_cache: list[dict] = []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left per-test table pane + right single-overlay plot pane."""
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

        # Regenerate button — rebuilds the per-test array bundles from
        # the loaded network + dataset.  Loaded runs drop the arrays at
        # load time because they aren't persisted on disk (the
        # assessor's per-test CSV writes are opt-in and don't capture
        # the full bundle anyway); this button is the manual rebuild
        # path.  Stays interactive in view mode by design — it mutates
        # only in-memory state, never the on-disk run.
        self._regen_btn = QPushButton("Regenerate Residual Arrays")
        self._regen_btn.setToolTip(
            "Re-run the model assessor on the loaded run's network + "
            "dataset to rebuild the per-test array bundles needed for "
            "this overlay.  Safe in read-only mode — writes only to a "
            "tempdir and updates in-memory state, not the loaded run "
            "folder."
        )
        self._regen_btn.clicked.connect(self._on_regenerate_clicked)
        self._regen_btn.setEnabled(False)
        lp.addWidget(self._regen_btn)

        lp.addWidget(self._build_snapshot_group())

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

    def _build_snapshot_group(self) -> QWidget:
        """Stage combo + Rebuild button — the same global action as Page 12.

        A run is many networks, and until now this page gave no hint
        which one its residuals described.  The combo answers that; the
        button re-derives from another stage.

        Deliberately the *same* action the Export page offers, not a
        page-local preview: a rebuild replaces ``state.assessment`` /
        ``state.uncertainty`` wholesale, so Pages 4, 5, 6, and 12 all
        move together and there is one answer to "which network am I
        looking at".  A second, page-local notion of current stage
        could disagree with what the Export page says the artefacts
        describe — which is the confusion this control exists to end.

        Exempt from view mode (``viewModeExempt``) so a loaded run can
        be re-derived; the rebuild rewrites ``assessment/`` and
        ``surfaces/`` in the run folder, which is the point of the
        retrofit path.
        """
        group = self._create_group_box("Snapshot")
        box = QVBoxLayout(group)

        self._stage_label = QLabel("Residuals describe: —")
        self._stage_label.setWordWrap(True)
        self._stage_label.setStyleSheet("color: #cccccc; padding: 2px;")
        box.addWidget(self._stage_label)

        self._stage_combo = QComboBox()
        self._stage_combo.setProperty("viewModeExempt", True)
        self._stage_combo.setToolTip(
            "Checkpoint stage to re-derive the assessment from.  "
            "Rebuilding updates every diagnostic page, not just this one."
        )
        self._stage_combo.currentIndexChanged.connect(self._on_stage_changed)
        box.addWidget(self._stage_combo)

        self._rebuild_btn = QPushButton("Rebuild Artefacts from Snapshot")
        self._rebuild_btn.setProperty("viewModeExempt", True)
        self._rebuild_btn.setEnabled(False)
        self._rebuild_btn.setToolTip(
            "Re-run the assessor, the Hessian, and the surface "
            "generator against the selected checkpoint, rewriting "
            "assessment/ and surfaces/ in the run folder.  Needs the "
            "run's dataset loaded."
        )
        self._rebuild_btn.clicked.connect(self._on_rebuild_clicked)
        box.addWidget(self._rebuild_btn)

        group.setVisible(False)
        self._snapshot_group = group
        return group

    def _populate_snapshot_group(self) -> None:
        """List the run's available stages and show which one is current."""
        if self._stage_combo is None or not self.state.output_dir:
            return
        from dynamat.models.calibration.pinn.assessment.snapshot import (
            available_snapshot_stages,
        )

        try:
            stages = available_snapshot_stages(Path(self.state.output_dir))
        except (OSError, ValueError) as e:
            logger.debug("Could not list snapshot stages: %s", e)
            stages = []
        if self._snapshot_group is not None:
            self._snapshot_group.setVisible(bool(stages))
        if not stages:
            return

        current = _snapshot_rebuild.current_stage(self.state)
        self._stage_combo.blockSignals(True)
        self._stage_combo.clear()
        for stage in stages:
            self._stage_combo.addItem(stage, stage)
        idx = self._stage_combo.findData(current)
        self._stage_combo.setCurrentIndex(max(idx, 0))
        self._stage_combo.blockSignals(False)

        if self._stage_label is not None:
            suffix = " (as trained)" if current == "final" else ""
            self._stage_label.setText(f"Residuals describe: {current}{suffix}")
        self._on_stage_changed()

    def _on_stage_changed(self, _index: int = 0) -> None:
        """Arm Rebuild only when the selection differs from the current stage."""
        if self._rebuild_btn is None or self._stage_combo is None:
            return
        selected = self._stage_combo.currentData()
        pending = (
            selected is not None
            and selected != _snapshot_rebuild.current_stage(self.state)
        )
        self._rebuild_btn.setEnabled(pending and self._rebuild_worker is None)

    def _on_rebuild_clicked(self) -> None:
        """Launch the shared snapshot rebuild for the selected stage."""
        if self._rebuild_worker is not None or self._stage_combo is None:
            return
        stage = self._stage_combo.currentData()
        if not stage:
            return
        if self._rebuild_btn is not None:
            self._rebuild_btn.setEnabled(False)

        self._pending_tstar_ref = self._surface_tstar_ref()
        worker = _snapshot_rebuild.launch_rebuild(
            self, stage, self._pending_tstar_ref, self._seed_dirs(),
        )
        if worker is None:
            self._on_stage_changed()
            return
        worker.finished_ok.connect(self._on_rebuild_done)
        worker.finished_error.connect(self._on_rebuild_error)
        self._rebuild_worker = worker
        self.set_status(f"Rebuilding artefacts from '{stage}' …")

    def _on_rebuild_done(self, bundle) -> None:
        """Fold the rebuilt bundle into state and reload the table + plot."""
        self._rebuild_worker = None
        stage, detail = _snapshot_rebuild.apply_bundle(self.state, bundle)
        _snapshot_rebuild.record_stage(self.state, stage, self._pending_tstar_ref)
        # Repopulates the snapshot group *and* reloads the table + plot
        # from the freshly-patched state.assessment.
        self._on_page_ready()
        self.set_status(
            f"Artefacts rebuilt from '{stage}' ({detail}).  Every "
            "diagnostic page now describes that network."
        )

    def _on_rebuild_error(self, traceback_str: str) -> None:
        """Surface a rebuild failure without leaving the page wedged."""
        self._rebuild_worker = None
        logger.error("Snapshot rebuild failed:\n%s", traceback_str)
        self._on_stage_changed()
        self.set_status("Snapshot rebuild failed — see log.", is_error=True)

    def _surface_tstar_ref(self) -> float:
        """T*_ref for the regenerated σ slices — pinned value, else mid-envelope.

        Mirrors ``ExportPage._resolve_surface_tstar_ref`` so a rebuild
        launched from either page bakes the same reference temperature
        into ``surfaces/``.
        """
        pinned = (self.state.calibration_config_form_data or {}).get(
            f"{DYN_NS}hasSurfaceTstarRef"
        )
        try:
            if pinned is not None:
                return float(pinned)
        except (TypeError, ValueError):
            pass
        try:
            ts_hi = max(float(v) for v in self.state.dataset.T_star_range)
            return round(ts_hi / 2.0, 3)
        except (AttributeError, TypeError, ValueError):
            # The generator's own dataset-blind default.
            return 0.15

    def _seed_dirs(self) -> list[Path]:
        """Per-seed run folders for an ensemble rebuild, empty otherwise."""
        result = self.state.training_result
        if not self.state.is_ensemble() or result is None:
            return []
        dirs = []
        for seed in getattr(result, "seed_results", None) or []:
            out = getattr(seed, "output_dir", None)
            if out:
                dirs.append(Path(out))
        return dirs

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
        self._populate_snapshot_group()
        if not self.state.has_training_result():
            self._update_regenerate_enabled()
            return
        assessment = self._resolve_assessment()
        if not assessment:
            self._update_regenerate_enabled()
            return
        per_test = assessment.get("per_test", [])
        self._populate_table(per_test)
        if per_test:
            self._select_row(0)
        self._update_regenerate_enabled()

    def _select_row(self, row: int) -> None:
        """Highlight ``row`` and render it, in one pass.

        Renders directly instead of leaning on ``setCurrentCell`` to
        emit ``currentCellChanged``: the view can already have made
        row 0 current on its own while the populate loop ran, in
        which case the signal never fires and the landing state
        would show a selected row with an empty plot.  Signals are
        blocked over the selection call so the explicit render below
        is the only one that happens.
        """
        metrics = metrics_at(self._table, row, self._per_test_cache)
        if metrics is None:
            return
        blocked = self._table.blockSignals(True)
        try:
            self._table.setCurrentCell(row, 0)
        finally:
            self._table.blockSignals(blocked)
        self._update_selection_label(metrics)
        self._render_overlay(metrics)

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _resolve_assessment(self) -> dict | None:
        """Single-seed → ``state.assessment``; ensemble → cross-seed assessor.

        Page 6 doesn't host a model browser widget (per UX call —
        the page's value is comparing seeds visually, not picking
        one).  The ensemble path always routes through
        :class:`EnsembleAssessor` via
        ``state.get_ensemble_assessment()`` so the per-test table
        shows cross-seed medians and the overlay reads the
        per-(test, seed) array bundles.

        Returns ``None`` when no assessment is reachable.
        """
        if not self.state.is_ensemble():
            return self.state.assessment
        return self.state.get_ensemble_assessment()

    def _populate_table(self, per_test: list[dict]) -> None:
        """Fill the table — cells switch shape based on assessment source.

        Caches the per-test list on ``self._per_test_cache`` and
        stamps each row's cache index onto its Test ID cell via
        :func:`tag_row_index`, which is what the selection handler
        resolves against.  Sorting is disabled during insert (Qt
        resorts on every ``insertRow``) and re-enabled afterwards,
        then the table is explicitly sorted by Test ID so it lands
        in the same order as Page 5's table instead of relying on
        Qt's implicit "sort by the indicator column when sorting is
        switched on" behaviour.  CCC highlights run before the sort;
        the tints are item-backed so they travel with their rows.
        Ensemble path uses ``CCC_median`` for the ranking.  Metric
        cells are :class:`NumericTableItem`s via
        :func:`metric_cell_item`, so header sorts on RMSE / CCC /
        … compare floats rather than the formatted strings.

        Page 6 doesn't host a model browser (per UX call — the page's
        value is comparing seeds visually).  ``ensemble_mode`` is True
        whenever the active run is an ensemble — every cell uses
        median±IQR regardless of per-seed inspection elsewhere.
        Cell schema + format dispatch live in :mod:`._metric_table`.
        """
        self._per_test_cache = list(per_test)
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        ensemble_mode = self.state.is_ensemble()
        for idx, test_metrics in enumerate(per_test):
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(
                row, 0, tag_row_index(
                    QTableWidgetItem(test_metrics.get("test_id", "")), idx,
                ),
            )
            for col_offset, (field, fmt) in enumerate(TABLE_METRICS):
                self._table.setItem(
                    row, col_offset + 1,
                    metric_cell_item(test_metrics, field, fmt, ensemble_mode),
                )
        self._apply_ccc_highlights(per_test)
        self._table.resizeColumnsToContents()
        self._table.setSortingEnabled(True)
        self._table.sortItems(0, Qt.SortOrder.AscendingOrder)

    def _apply_ccc_highlights(self, per_test: list[dict]) -> None:
        """Tint top / bottom CCC rows green / red for fast visual scan.

        Mirrors :meth:`ModelBrowserPage._apply_ccc_highlights` — same
        ``k = max(1, min(3, N // 4))`` heuristic so a 12-test cohort
        gets 3 green + 3 red while a 4-test cohort gets 1 of each.
        Skipped for fewer than 2 tests (highlighting a single row
        carries no comparative information).  Item-backed tints
        travel with the row when the user sorts the table, so the
        green / red signal stays attached to the right test ID.
        """
        n = len(per_test)
        if n < 2:
            return

        ranked: list[tuple[int, float]] = []
        for idx, metrics in enumerate(per_test):
            # Ensemble rows expose ``CCC_median``; single-seed /
            # per-seed rows expose bare ``CCC``.
            ccc = metrics.get("CCC_median", metrics.get("CCC"))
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
        # Best wins on overlap (very small cohort) so the user still
        # gets a "this is the top" signal instead of a red row that
        # is also the best in the set.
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

        The metrics row is resolved through :func:`metrics_at` (the
        column-0 user-role index), never through ``current_row`` —
        the table sorts, so the row number and the cache position
        are two different things.
        """
        if current_row == previous_row:
            return
        metrics = metrics_at(self._table, current_row, self._per_test_cache)
        if metrics is None:
            return
        self._update_selection_label(metrics)
        self._render_overlay(metrics)

    def _update_selection_label(self, metrics: dict) -> None:
        """Update the info strip with the active test's headline numbers.

        Reads ensemble medians (``CCC_median``) when present and
        falls back to bare ``CCC`` otherwise so a single label
        formatter handles both ensemble + single-seed views.
        """
        test_id = metrics.get("test_id", "?")
        ccc = metrics.get("CCC_median", metrics.get("CCC"))
        rmse = metrics.get("RMSE_median", metrics.get("RMSE"))
        adequacy = metrics.get(
            "adequacy_ratio_median", metrics.get("adequacy_ratio"),
        )
        bits = [f"Selected: {test_id}"]
        if ccc is not None:
            bits.append(f"CCC={ccc:.3f}")
        if rmse is not None:
            bits.append(f"RMSE={rmse:.2f} MPa")
        if adequacy is not None:
            bits.append(f"Adequacy={adequacy:.3f}")
        self._selection_label.setText("  ·  ".join(bits))
        self._selection_label.setStyleSheet("color: white; padding: 4px;")

    def _render_overlay(self, metrics: dict) -> None:
        """Render the selected test's overlay from in-memory arrays.

        Two render modes:

        - **Single-seed**: single observed / NN / JC trace from the
          state's lone assessment — delegates to the shared
          :func:`plot_residual_overlay_arrays` helper.
        - **Ensemble**: observed line + N seed NN traces overlaid,
          each colored by that seed's CCC (RdYlGn colormap, green=
          high CCC, red=low) so the user can see which seeds track
          the data.  JC traces are intentionally **dropped** — the
          parameter card already shows the median JC fit and N JC
          traces would just noise the canvas.  Per-seed arrays come
          from :attr:`EnsembleAssessmentResult.per_test_arrays`'s
          two-deep ``test_id → seed_idx → bundle`` keying.

        Empty-state fallback: when the assessment dict / its arrays
        section / the matching test entry is missing, the plot is
        cleared with a title breadcrumb.
        """
        if self._plot is None:
            return

        test_id = metrics.get("test_id", "")
        ccc = metrics.get("CCC_median", metrics.get("CCC"))
        title = test_id if ccc is None else f"{test_id}  ·  CCC={ccc:.3f}"

        assessment = self._resolve_assessment()
        arrays_section = (assessment or {}).get("per_test_arrays", {})
        bundle = arrays_section.get(test_id)
        if bundle is None:
            self._plot.clear()
            self._plot.set_title(
                f"Residual arrays not available for {test_id} — "
                f"click 'Regenerate Residual Arrays' to rebuild"
            )
            self._plot.refresh()
            return

        if self.state.is_ensemble():
            self._render_ensemble_overlay(test_id, bundle, title)
        else:
            self._render_single_overlay(bundle, title)

    def _render_single_overlay(self, arrays: dict, title: str) -> None:
        """Single-seed render — observed / NN / model traces + window markers."""
        # Deferred — see the module-header note on the plotting import.
        from ....plotting import plot_residual_overlay_arrays

        in_window = arrays.get("in_window")
        # In-memory key is model-agnostic "sigma_model"; legacy fallback.
        sigma_model = arrays.get("sigma_model", arrays.get("sigma_jc"))
        ok = plot_residual_overlay_arrays(
            self._plot,
            strain=np.asarray(arrays["strain"]),
            sigma_obs=np.asarray(arrays["sigma_obs"]),
            sigma_nn=np.asarray(arrays["sigma_nn"]),
            sigma_model=np.asarray(sigma_model),
            in_window=np.asarray(in_window) if in_window is not None else None,
            title=title,
            analytic_label=self.state.model.display_name,
        )
        if not ok:
            self._plot.set_title(
                f"Residual arrays empty for {title.split(' ')[0]}",
            )
            self._plot.refresh()

    def _render_ensemble_overlay(
        self,
        test_id: str,
        seed_bundles: dict[int, dict],
        title: str,
    ) -> None:
        """Overlay the ensemble aggregate over its N seed NN traces.

        ``seed_bundles`` is the ``test_id → seed_idx → PerTestArrays``
        slice from :class:`EnsembleAssessor`.  The observed curve is
        identical across seeds (same measured data), so we draw it
        once from the lowest-indexed seed's bundle.

        The ensemble is drawn as its own pair of traces — the
        **pointwise-median NN** across the seeds (same aggregation the
        card, the OOD surfaces, and the MAT_224 export use) and the
        **consensus parameter vector** evaluated through the
        constitutive model along this test's measured trajectory
        (:meth:`_consensus_model_trace`).  The per-seed NN traces stay
        underneath as context, colored by per-seed CCC via
        :meth:`_per_seed_ccc` (RdYlGn — high CCC → green, low → red);
        per-seed analytic traces remain intentionally dropped (N JC
        curves would just noise the canvas — the consensus trace is
        the one the card reports).  Window markers come from the
        first bundle.
        """
        if not seed_bundles:
            self._plot.clear()
            self._plot.set_title(f"No per-seed arrays for {test_id}")
            self._plot.refresh()
            return

        if not hasattr(self._plot, "get_axes"):
            # Non-matplotlib backend — fall back to the median-seed
            # single overlay so something renders.
            median_idx = min(seed_bundles.keys())
            self._render_single_overlay(seed_bundles[median_idx], title)
            return

        try:
            import matplotlib

            ax = self._plot.get_axes()
            ax.clear()

            # Observed line — same across seeds, draw once.
            first_bundle = seed_bundles[min(seed_bundles.keys())]
            strain = np.asarray(first_bundle["strain"])
            sigma_obs = np.asarray(first_bundle["sigma_obs"])
            ax.plot(
                strain, sigma_obs,
                color="black", linewidth=1.4, label="Observed",
            )

            # Per-seed NN traces — color by per-seed CCC.  RdYlGn
            # maps high-CCC seeds to green, low-CCC seeds to red; we
            # normalise across the seeds present in the bundle so the
            # color spread uses the full palette regardless of the
            # absolute CCC values.
            cccs = {
                idx: self._per_seed_ccc(idx, test_id)
                for idx in seed_bundles
            }
            valid = {idx: c for idx, c in cccs.items() if c is not None}
            cmap = matplotlib.colormaps["RdYlGn"]
            if valid:
                lo = min(valid.values())
                hi = max(valid.values())
                spread = (hi - lo) or 1.0

                def norm(c: float) -> float:
                    return (c - lo) / spread
            else:
                def norm(_c: float) -> float:
                    # Neutral mid-palette color when no CCC available.
                    return 0.5

            for idx in sorted(seed_bundles.keys()):
                bundle = seed_bundles[idx]
                ccc = cccs.get(idx)
                color = cmap(norm(ccc) if ccc is not None else 0.5)
                ccc_str = f"{ccc:.3f}" if ccc is not None else "—"
                ax.plot(
                    np.asarray(bundle["strain"]),
                    np.asarray(bundle["sigma_nn"]),
                    color=color, linewidth=0.9, alpha=0.6,
                    label=f"seed {idx + 1:02d} · CCC={ccc_str}",
                )

            # The ensemble itself, on top of its members.  Plain
            # median is exact here: the model-derived columns are NaN
            # outside the window for every seed by the PerTestArrays
            # contract, and finite for every seed inside it.
            seed_stack = np.stack([
                np.asarray(seed_bundles[idx]["sigma_nn"], dtype=float)
                for idx in sorted(seed_bundles.keys())
            ])
            ax.plot(
                strain, np.median(seed_stack, axis=0),
                color="#1f77b4", linewidth=2.2,
                label=f"Ensemble median NN ({len(seed_bundles)} seeds)",
            )
            consensus = self._consensus_model_trace(first_bundle)
            if consensus is not None:
                abbrev = getattr(self.state.model, "abbrev", "model")
                ax.plot(
                    strain, consensus,
                    color="black", linestyle="--", linewidth=1.4,
                    label=f"{abbrev} (consensus)",
                )

            # Window markers from the first bundle — assessment
            # window is dataset-defined, identical across seeds.
            in_window = first_bundle.get("in_window")
            if in_window is not None:
                mask = np.asarray(in_window).astype(bool)
                if mask.any():
                    strain_arr = np.asarray(first_bundle["strain"])
                    on_idx = np.flatnonzero(mask)
                    if on_idx.size > 0:
                        ax.axvline(
                            strain_arr[on_idx[0]],
                            color="gray", linestyle="--", alpha=0.5,
                        )
                        ax.axvline(
                            strain_arr[on_idx[-1]],
                            color="gray", linestyle="--", alpha=0.5,
                        )

            ax.set_xlabel("Strain")
            ax.set_ylabel("Stress (MPa)")
            ax.set_title(title)
            ax.legend(loc="best", fontsize="small")
            ax.grid(True, alpha=0.3)
            self._plot.refresh()
        except Exception as e:
            logger.warning("Failed to render ensemble overlay: %s", e)

    def _consensus_model_trace(self, bundle: dict) -> np.ndarray | None:
        """σ_model at the consensus vector along one test's trajectory.

        Evaluates ``model.stress_np`` (no NN) with the ensemble card's
        ``consensus_params`` over the bundle's measured ``strain`` /
        ``strain_rate`` / ``T_star`` arrays, then applies the same two
        conventions the per-seed ``sigma_model`` columns carry: the
        elastic cap, and NaN outside the assessment window (out of
        window a flow-stress prediction is outside the model's domain
        of definition — see :class:`PerTestArrays`).

        Returns ``None`` when the consensus vector, the model, or a
        required array is unavailable — the overlay then simply omits
        the trace rather than failing the render.
        """
        consensus = getattr(
            self.state.training_result, "consensus_params", None,
        )
        model = self.state.model
        if not consensus or model is None:
            return None
        try:
            strain = np.asarray(bundle["strain"], dtype=float)
            sigma = np.asarray(model.stress_np(
                consensus,
                strain,
                np.asarray(bundle["strain_rate"], dtype=float),
                np.asarray(bundle["T_star"], dtype=float),
                self.state.model_context(),
            ), dtype=float)
        except Exception as e:  # noqa: BLE001 - optional trace, never fatal
            logger.debug("Consensus model trace unavailable: %s", e)
            return None
        E_mpa = getattr(self.state.dataset, "elastic_modulus", None)
        if E_mpa:
            from dynamat.models.calibration.pinn._elastic import (
                elastic_cap_array,
            )
            sigma = elastic_cap_array(sigma, strain, E_mpa)
        in_window = bundle.get("in_window")
        if in_window is not None:
            sigma = np.array(sigma, dtype=float, copy=True)
            sigma[~np.asarray(in_window).astype(bool)] = np.nan
        return sigma

    def _per_seed_ccc(self, seed_idx: int, test_id: str) -> float | None:
        """Look up one seed's CCC for one test from its per-seed assessment.

        EnsembleAssessor's summary carries cross-seed medians but
        not the per-seed CCC values needed for the color-by-CCC
        overlay — those live on each
        :attr:`SeedResult.assessment["per_test"]` row directly.
        Returns ``None`` when the lookup fails (missing seed, missing
        test, non-numeric CCC).
        """
        result = self.state.training_result
        if result is None:
            return None
        try:
            sr = result.seed_results[seed_idx]
        except (IndexError, AttributeError):
            return None
        per_test = (getattr(sr, "assessment", None) or {}).get("per_test", [])
        for row in per_test:
            if row.get("test_id") == test_id:
                try:
                    return float(row.get("CCC"))
                except (TypeError, ValueError):
                    return None
        return None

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

    # ------------------------------------------------------------------
    # Regenerate residual arrays
    # ------------------------------------------------------------------

    def _update_regenerate_enabled(self) -> None:
        """Enable the regenerate button only when there's work to do.

        Disabled when no training result is loaded (nothing to assess)
        or when the active assessment already carries ``per_test_arrays``
        (the live training path; nothing to rebuild).  Enabled when the
        Load action just dropped us into a run whose arrays are missing
        — the common "loaded a saved run, want to see overlays" path.
        """
        if self._regen_btn is None:
            return
        if not self.state.has_training_result():
            self._regen_btn.setEnabled(False)
            return
        if getattr(self.state, "dataset", None) is None:
            self._regen_btn.setEnabled(False)
            return
        assessment = self._resolve_assessment()
        has_arrays = bool(assessment and assessment.get("per_test_arrays"))
        self._regen_btn.setEnabled(not has_arrays)

    def _on_regenerate_clicked(self) -> None:
        """Re-run :class:`ModelAssessor` on the loaded run and refresh.

        Writes only to a tempdir so the loaded read-only run stays
        untouched on disk; the assessor's per-test array bundles are
        transplanted into the existing ``state.assessment`` dict
        in-place (or into each ``sr.assessment`` for ensemble runs).
        Ensemble runs also clear ``state.ensemble_assessment`` so the
        next ``get_ensemble_assessment()`` call re-aggregates from the
        freshly-arrayed per-seed assessments.

        The whole pass runs on the GUI thread under a wait cursor —
        ``ModelAssessor.assess`` is forward-pass-only under
        ``torch.no_grad`` so it completes in seconds even for an
        ensemble with multiple seeds + a dozen tests.
        """
        if not self.state.has_training_result():
            self.show_warning("No Model", "No training result loaded to assess.")
            return
        if getattr(self.state, "dataset", None) is None:
            self.show_warning(
                "No Dataset",
                "Dataset not available — cannot recompute per-test arrays.",
            )
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            n_regenerated = self._regenerate_arrays()
        except Exception as exc:
            logger.error("Regenerate failed: %s", exc, exc_info=True)
            QApplication.restoreOverrideCursor()
            self.show_error(
                "Regenerate Failed",
                f"Could not rebuild per-test arrays: {exc}",
                details=str(exc),
            )
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.set_status(
            f"Rebuilt residual arrays for {n_regenerated} "
            f"{'seed' if n_regenerated == 1 else 'seeds'}."
        )
        # Re-render with the fresh arrays in place.
        self._on_page_ready()

    def _regenerate_arrays(self) -> int:
        """Rebuild per_test_arrays for single-seed or every ensemble seed.

        Returns the number of (network, parameter_layer) pairs assessed —
        ``1`` for single-seed, ``len(seed_results)`` for ensemble.
        """
        import tempfile
        from pathlib import Path
        from dynamat.models.calibration.pinn.assessment import ModelAssessor

        E_mpa = getattr(self.state.dataset, "elastic_modulus", None)
        device = "cpu"

        with tempfile.TemporaryDirectory(prefix="dynamat_regen_") as td:
            scratch = Path(td)
            if self.state.is_ensemble():
                seed_results = getattr(
                    self.state.training_result, "seed_results", None,
                ) or []
                n = 0
                for idx, sr in enumerate(seed_results):
                    # The models live on the seed's TrainingResult, not
                    # on the SeedResult itself — reading ``sr.network``
                    # here used to skip every seed, so Regenerate on a
                    # loaded ensemble silently rebuilt nothing.
                    tr = getattr(sr, "training_result", None)
                    network = getattr(tr, "network", None)
                    parameter_layer = getattr(tr, "parameter_layer", None)
                    if network is None or parameter_layer is None:
                        logger.warning(
                            "Seed %d missing network or parameter_layer; skipping.", idx,
                        )
                        continue
                    seed_scratch = scratch / f"seed_{idx:03d}"
                    seed_scratch.mkdir(parents=True, exist_ok=True)
                    result = ModelAssessor(
                        network, parameter_layer, self.state.dataset,
                        seed_scratch, device, elastic_modulus=E_mpa,
                    ).assess()
                    if sr.assessment is None:
                        sr.assessment = result
                    else:
                        sr.assessment["per_test_arrays"] = result.get(
                            "per_test_arrays", {},
                        )
                    n += 1
                # Invalidate the cross-seed aggregate so the next read
                # rebuilds it with the new arrays.
                self.state.ensemble_assessment = None
                return n

            # Single-seed
            tr = self.state.training_result
            network = getattr(tr, "network", None)
            parameter_layer = getattr(tr, "parameter_layer", None)
            if network is None or parameter_layer is None:
                raise ValueError(
                    "Loaded training result has no network / parameter_layer to assess.",
                )
            result = ModelAssessor(
                network, parameter_layer, self.state.dataset,
                scratch, device, elastic_modulus=E_mpa,
            ).assess()
            if self.state.assessment is None:
                self.state.assessment = result
            else:
                self.state.assessment["per_test_arrays"] = result.get(
                    "per_test_arrays", {},
                )
            return 1
