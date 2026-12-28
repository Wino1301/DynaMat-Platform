"""
``FEABatchRunnerWidget`` — pick specimens, verdict readiness, run SHPB sims.

Role
----
The "FEA Batch Runner" activity. Lists specimens (all, or a manufacturing
batch's members) with a per-row sim-readiness verdict (mesh boundary sets
/ active calibration card / incident-velocity CSV), then assembles +
solves the selected ones through the SHPB-sim pipeline off the UI thread.

Flow
----
Batch combo -> :func:`...readiness_rows.list_specimen_ids` ->
:func:`...readiness_rows.build_readiness_rows` -> table. "Inspect Deck"
runs :func:`...sim.run_batch` with ``solve=False`` (assemble + write a
Planned bundle, no LS-DYNA); "Run Selected" runs it with ``solve=True``
(full solve + post-process), both via :class:`SimRunWorker`. Solver exe /
cores / memory are configured through :class:`SolverSettingsDialog`.

Each written bundle also gets a ``<specimen> dyn:hasSimulation <activity>``
link appended onto the specimen TTL (by the writer), so the specimen form's
read-only "Simulations" group lists it; "Delete Sim Run…" removes a run
folder and strips that link (round-trip pair).

Ontology Terms
--------------
- ``dyn:hasSimulation`` — the specimen → activity back-link appended on
  write and stripped by "Delete Sim Run…" (round-trip pair)
- ``dyn:TrueStress`` / ``dyn:TrueStrain`` — the series plotted against
  the measured curve

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.readiness_rows` — data layer
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.sim_run_worker` — background run
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.solver_settings_dialog` — config
- :mod:`dynamat.mechanical.shpb.sim.runner` — ``run_batch``
"""
from __future__ import annotations

import logging
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QProgressBar, QTextEdit,
    QAbstractItemView, QMessageBox, QSplitter,
)

from .....config import Config
from .....mechanical.shpb.sim import MeshCandidate, list_batch_mesh_candidates
from .....ontology.core.namespace_manager import NamespaceManager
from .....ontology.kept_analyses import kept_copies
from ....sync_ui import push_saved_paths
from .comparison_curves import load_comparison_curves
from .readiness_rows import (
    ReadinessRow, build_readiness_rows, list_specimen_ids,
)
from .sim_run_worker import SimRunWorker
from .solver_settings_dialog import SolverSettingsDialog

#: Experiment trace colour for the comparison plot.
_EXP_COLOR = "#1f77b4"   # blue
#: Cycled sim-trace colours (one per model overlaid); experiment blue excluded.
_SIM_COLORS = [
    "#d62728", "#2ca02c", "#9467bd", "#ff7f0e",
    "#8c564b", "#e377c2", "#17becf", "#bcbd22",
]
#: Above this many (specimen x mesh) runs, confirm before launching a solve.
_BIG_RUN_THRESHOLD = 20

logger = logging.getLogger(__name__)

_BATCH_CLASS = "https://dynamat.utep.edu/ontology#SpecimenBatchID"
#: Combo sentinel for the unselected placeholder (distinct from None = all).
_NO_SCOPE = "__select_scope__"
_COLS = ["Run", "Specimen", "Material", "Mesh", "Card", "Processed", "Readiness"]
_CHECK, _SPECIMEN, _MATERIAL, _MESH, _CARD, _PROCESSED, _VERDICT = range(7)
#: Mesh-variant panel columns.
_VAR_COLS = ["Run", "Model", "Source", "Sets"]
_V_CHECK, _V_MODEL, _V_SOURCE, _V_SETS = range(4)
_OK = "✓"   # check mark
_NO = "✗"   # ballot x
#: Verdict colours: ready, ready but outside the card's ranges, not ready.
_READY_COLOR, _CAUTION_COLOR, _BLOCKED_COLOR = "#2e7d32", "#b26a00", "#b00020"


class FEABatchRunnerWidget(QWidget):
    """Batch combo + specimen readiness table + assemble/solve controls."""

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self._rows: list[ReadinessRow] = []
        self._variant_rows: list[MeshCandidate] = []
        self._worker: SimRunWorker | None = None
        self._row_by_specimen: dict[str, int] = {}
        self._current_plot_specimen: str | None = None
        self._build_ui()
        self._populate_batches()
        self._update_solver_status()
        self._refresh_table()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        left = QWidget()
        layout = QVBoxLayout(left)

        # Header: batch combo + solver status + configure
        header = QHBoxLayout()
        header.addWidget(QLabel("Scope:"))
        self._batch_combo = QComboBox()
        self._batch_combo.setMinimumWidth(260)
        self._batch_combo.currentIndexChanged.connect(self._on_batch_changed)
        header.addWidget(self._batch_combo)
        self._refresh_btn = QPushButton("Refresh")
        self._refresh_btn.clicked.connect(self._refresh_table)
        header.addWidget(self._refresh_btn)
        header.addStretch(1)
        self._solver_label = QLabel("")
        header.addWidget(self._solver_label)
        self._configure_btn = QPushButton("Configure solver...")
        self._configure_btn.clicked.connect(self._open_solver_settings)
        header.addWidget(self._configure_btn)
        layout.addLayout(header)

        # Select-all / none
        sel_row = QHBoxLayout()
        self._select_all_btn = QPushButton("Select ready")
        self._select_all_btn.clicked.connect(lambda: self._set_all_checked(True))
        self._select_none_btn = QPushButton("Clear")
        self._select_none_btn.clicked.connect(lambda: self._set_all_checked(False))
        sel_row.addWidget(self._select_all_btn)
        sel_row.addWidget(self._select_none_btn)
        sel_row.addStretch(1)
        layout.addLayout(sel_row)

        # Specimens table | mesh-variants table, side by side.
        tables = QSplitter(Qt.Orientation.Horizontal)
        self._table = QTableWidget(0, len(_COLS))
        self._table.setHorizontalHeaderLabels(_COLS)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(_VERDICT, QHeaderView.ResizeMode.Stretch)
        for c in (_CHECK, _MESH, _CARD, _PROCESSED):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemChanged.connect(self._on_check_changed)
        tables.addWidget(self._table)

        var_panel = QWidget()
        var_layout = QVBoxLayout(var_panel)
        var_layout.setContentsMargins(0, 0, 0, 0)
        var_layout.addWidget(QLabel("Mesh variants (batch scope):"))
        self._var_table = QTableWidget(0, len(_VAR_COLS))
        self._var_table.setHorizontalHeaderLabels(_VAR_COLS)
        self._var_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._var_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        vhdr = self._var_table.horizontalHeader()
        vhdr.setSectionResizeMode(_V_MODEL, QHeaderView.ResizeMode.Stretch)
        for c in (_V_CHECK, _V_SOURCE, _V_SETS):
            vhdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        self._var_table.itemChanged.connect(self._on_check_changed)
        var_layout.addWidget(self._var_table)
        tables.addWidget(var_panel)
        tables.setStretchFactor(0, 3)
        tables.setStretchFactor(1, 2)
        layout.addWidget(tables, stretch=1)

        # Run-count + actions
        self._count_label = QLabel("")
        layout.addWidget(self._count_label)
        actions = QHBoxLayout()
        actions.addStretch(1)
        self._inspect_btn = QPushButton("Inspect Deck (no solve)")
        self._inspect_btn.setToolTip(
            "Assemble the deck + write a Planned bundle without running LS-DYNA"
        )
        self._inspect_btn.clicked.connect(lambda: self._start_run(solve=False))
        actions.addWidget(self._inspect_btn)
        self._run_btn = QPushButton("Run Selected")
        self._run_btn.clicked.connect(lambda: self._start_run(solve=True))
        actions.addWidget(self._run_btn)
        layout.addLayout(actions)

        # Progress + log
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        layout.addWidget(self._progress)
        self._summary = QLabel("")
        layout.addWidget(self._summary)
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(160)
        layout.addWidget(self._log)

        # Right: experiment-vs-simulation comparison plot.
        splitter.addWidget(left)
        splitter.addWidget(self._build_plot_panel())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        # Plot the clicked row's specimen (selection mode is None, so use clicks).
        self._table.cellClicked.connect(self._on_row_clicked)

    def _build_plot_panel(self) -> QWidget:
        panel = QWidget()
        v = QVBoxLayout(panel)
        head = QHBoxLayout()
        self._plot_title = QLabel("Select a specimen to compare experiment vs. simulation")
        self._plot_title.setWordWrap(True)
        head.addWidget(self._plot_title, stretch=1)
        self._delete_btn = QPushButton("Delete Sim Run…")
        self._delete_btn.setToolTip(
            "Delete a SimRun folder of the plotted specimen and drop its "
            "dyn:hasSimulation link from the specimen TTL"
        )
        self._delete_btn.clicked.connect(self._on_delete_sim_run)
        head.addWidget(self._delete_btn)
        v.addLayout(head)
        self._plot = None
        try:
            from ....widgets.plotting.plot_widget_factory import create_plot_widget
            self._plot = create_plot_widget(
                self.ontology_manager, self.ontology_manager.qudt_manager,
                show_toolbar=True, parent=panel,
            )
            self._plot.controlled_materials = self._controlled_materials
            v.addWidget(self._plot, stretch=1)
        except Exception as exc:
            logger.error("Could not create comparison plot widget: %s", exc, exc_info=True)
            v.addWidget(QLabel(f"Plot unavailable: {exc}"))
        return panel

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _populate_batches(self) -> None:
        self._batch_combo.blockSignals(True)
        self._batch_combo.clear()
        self._batch_combo.addItem("— Select scope —", _NO_SCOPE)
        self._batch_combo.addItem("All specimens", None)
        try:
            batches = self.ontology_manager.domain_queries.get_instances_of_class(
                _BATCH_CLASS
            )
            for b in batches or ():
                uri = b.get("uri")
                if not uri:
                    continue
                label = b.get("name") or b.get("label") \
                    or NamespaceManager.extract_local_name(uri)
                self._batch_combo.addItem(label, uri)
        except Exception as exc:
            logger.warning("Failed to populate batch combo: %s", exc)
        self._batch_combo.blockSignals(False)

    def _on_batch_changed(self, _index: int) -> None:
        self._refresh_table()

    def _refresh_table(self) -> None:
        batch_uri = self._batch_combo.currentData()
        if batch_uri == _NO_SCOPE:
            self._rows = []
            self._populate_variants(_NO_SCOPE)
            self._fill_table()
            return
        try:
            from PyQt6.QtWidgets import QApplication
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                ids = list_specimen_ids(self.ontology_manager, batch_uri)
                self._rows = build_readiness_rows(self.ontology_manager, ids)
                self._populate_variants(batch_uri)
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:
            logger.error("Failed to build readiness rows: %s", exc, exc_info=True)
            self._rows = []
            self._variant_rows = []
        self._fill_table()

    @staticmethod
    def _specimen_selectable(row: ReadinessRow) -> bool:
        """Card + processed CSV present — mesh readiness is per-variant now."""
        return row.has_card and row.has_processed

    def _fill_table(self) -> None:
        self._row_by_specimen.clear()
        self._table.blockSignals(True)
        self._table.setRowCount(len(self._rows))
        for i, row in enumerate(self._rows):
            self._row_by_specimen[row.specimen_id] = i

            check = QTableWidgetItem()
            if self._specimen_selectable(row):
                check.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                )
                check.setCheckState(Qt.CheckState.Checked)
            else:
                # Missing card / processed CSV -> nothing to run -> non-checkable.
                check.setFlags(Qt.ItemFlag.ItemIsEnabled)
                check.setCheckState(Qt.CheckState.Unchecked)
            self._table.setItem(i, _CHECK, check)

            self._table.setItem(i, _SPECIMEN, QTableWidgetItem(row.specimen_id))
            self._table.setItem(i, _MATERIAL, QTableWidgetItem(row.material))
            mesh_item = self._flag_item(row.has_mesh_sets)
            if row.has_mesh_sets and row.mesh_source:
                # Mark a shared batch mesh distinctly from a per-specimen one.
                if row.mesh_source == "batch":
                    mesh_item.setText(f"{_OK} (batch)")
                mesh_item.setToolTip(f"mesh source: {row.mesh_source}")
            self._table.setItem(i, _MESH, mesh_item)
            # Name the calibration, don't just flag that one exists — the
            # deck is only as trustworthy as the card the Model Browser
            # last promoted, and a bare check mark hides which that was.
            card_item = self._flag_item(row.has_card)
            if row.has_card and row.card_run_name:
                card_item.setText(f"{_OK} {row.card_run_name}")
                card_item.setTextAlignment(Qt.AlignmentFlag.AlignLeft
                                           | Qt.AlignmentFlag.AlignVCenter)
                card_item.setToolTip(f"active calibration: {row.card_run_name}")
            elif not row.has_card:
                card_item.setToolTip(
                    "No active calibration card for this material — promote "
                    "one in the Model Browser (Set Active)."
                )
            self._table.setItem(i, _CARD, card_item)
            self._table.setItem(i, _PROCESSED, self._flag_item(row.has_processed))

            verdict = QTableWidgetItem(row.verdict)
            verdict.setForeground(QColor(
                _BLOCKED_COLOR if not row.is_ready
                else _CAUTION_COLOR if row.range_warnings else _READY_COLOR))
            if row.warnings and row.is_ready:
                verdict.setToolTip("\n".join(row.warnings))
            elif row.issues:
                verdict.setToolTip("\n".join(row.issues))
            self._table.setItem(i, _VERDICT, verdict)
        self._table.blockSignals(False)
        self._update_run_count()

    def _populate_variants(self, batch_uri: str | None) -> None:
        """Fill the mesh-variant table for a batch scope (empty otherwise).

        Lists the batch's shared ``*_ModelGen_*`` variants. Sets-ready
        variants are checkable + checked by default; variants lacking the P3
        boundary sets are shown but non-checkable. ``None`` (All specimens) or
        the no-scope sentinel clears the panel — the runner then auto-resolves
        one mesh per specimen.
        """
        if batch_uri in (None, _NO_SCOPE):
            self._variant_rows = []
        else:
            try:
                self._variant_rows = list_batch_mesh_candidates(
                    self.ontology_manager, batch_uri,
                )
            except Exception as exc:
                logger.error("Failed to list mesh variants: %s", exc, exc_info=True)
                self._variant_rows = []

        self._var_table.blockSignals(True)
        self._var_table.setRowCount(len(self._variant_rows))
        for i, cand in enumerate(self._variant_rows):
            check = QTableWidgetItem()
            if cand.has_sets:
                check.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                )
                check.setCheckState(Qt.CheckState.Checked)
            else:
                check.setFlags(Qt.ItemFlag.ItemIsEnabled)
                check.setCheckState(Qt.CheckState.Unchecked)
            self._var_table.setItem(i, _V_CHECK, check)
            self._var_table.setItem(i, _V_MODEL, QTableWidgetItem(cand.label))
            self._var_table.setItem(i, _V_SOURCE, QTableWidgetItem(cand.source))
            sets_item = self._flag_item(cand.has_sets)
            if not cand.has_sets:
                sets_item.setToolTip("No P3 boundary sets — regenerate the mesh")
            self._var_table.setItem(i, _V_SETS, sets_item)
        self._var_table.blockSignals(False)

    def _on_check_changed(self, _item) -> None:
        """A checkbox toggled in either table — refresh the run count."""
        self._update_run_count()

    @staticmethod
    def _flag_item(ok: bool) -> QTableWidgetItem:
        item = QTableWidgetItem(_OK if ok else _NO)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setForeground(QColor("#2e7d32") if ok else QColor("#b00020"))
        return item

    # ------------------------------------------------------------------
    # Comparison plot
    # ------------------------------------------------------------------

    def _on_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._rows):
            self._plot_specimen(self._rows[row].specimen_id)

    def _controlled_materials(self) -> list[str]:
        """The plotted specimen's material, when it is export controlled."""
        from .....ontology.query import export_controlled_names

        return export_controlled_names(
            self.ontology_manager, specimens=[self._current_plot_specimen])

    def _plot_specimen(self, specimen_id: str) -> None:
        """Overlay the specimen's experimental + simulated true stress-strain."""
        if self._plot is None:
            return
        self._current_plot_specimen = specimen_id
        try:
            curves = load_comparison_curves(specimen_id)
            self._plot.clear_traces()
            if curves is None:
                self._plot_title.setText(
                    f"{specimen_id}: no experimental stress-strain data"
                )
                self._plot.refresh()
                return
            self._plot.add_trace(
                curves.exp_strain, curves.exp_stress,
                label="Experiment", color=_EXP_COLOR,
            )
            for j, sim in enumerate(curves.sims):
                self._plot.add_trace(
                    sim.strain, sim.stress,
                    label=sim.label, color=_SIM_COLORS[j % len(_SIM_COLORS)],
                )
            note = "" if curves.has_sim else " (no completed simulation yet)"
            self._plot.set_axis_series("dyn:TrueStrain", "dyn:TrueStress")
            self._plot.enable_legend(visible=True, loc="lower right")
            self._plot.refresh()
            self._plot_title.setText(
                f"{specimen_id} — experiment vs. simulation{note}"
            )
        except Exception as exc:
            logger.error("Failed to plot %s: %s", specimen_id, exc, exc_info=True)
            self._plot_title.setText(f"{specimen_id}: plot error — {exc}")

    # ------------------------------------------------------------------
    # Delete a sim run
    # ------------------------------------------------------------------

    def _on_delete_sim_run(self) -> None:
        """Delete a SimRun folder of the plotted specimen + unlink it.

        Mirrors :meth:`SpecimenFEAModelWidget._on_delete_model`: guarded
        :func:`rdf_core.safe_delete_path` on the run folder, then
        :func:`...simulation_writer.unlink_specimen_simulation` strips the
        specimen TTL's ``dyn:hasSimulation`` link (the round-trip pair of the
        write-time append). Operates on the specimen currently in the plot.
        """
        from PyQt6.QtWidgets import QInputDialog

        from .....config import config
        from ....parsers import rdf_core
        from ....parsers.simulation_writer import unlink_specimen_simulation

        specimen_id = self._current_plot_specimen
        if not specimen_id:
            QMessageBox.information(
                self, "No specimen", "Click a specimen row first to pick its runs.",
            )
            return
        specimen_dir = config.resolve_specimen_dir(specimen_id)
        runs = sorted(
            p.name for p in specimen_dir.glob(f"{specimen_id}_SimRun_*") if p.is_dir()
        )
        if not runs:
            QMessageBox.information(
                self, "No sim runs", f"{specimen_id} has no SimRun folders.",
            )
            return
        choice, ok = QInputDialog.getItem(
            self, "Delete Sim Run",
            f"Select a SimRun of {specimen_id} to delete:",
            runs, 0, False,
        )
        if not ok or not choice:
            return
        folder = specimen_dir / choice
        reply = QMessageBox.question(
            self, "Confirm Delete",
            f"Permanently delete {choice}?\n\nFolder: {folder}\n\n"
            "The whole run folder (TTL, deck, solver outputs) is removed and "
            "the specimen's dyn:hasSimulation link is dropped.\n\n"
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            rdf_core.safe_delete_path(folder)
            activity_uri = str(rdf_core.create_instance_uri(
                choice, self.ontology_manager.namespace_manager,
            ))
            unlink_specimen_simulation(self.ontology_manager, specimen_id, activity_uri)
            self.ontology_manager.bump_disk_reload_count()
        except Exception as exc:
            logger.error("Failed to delete sim run %s: %s", choice, exc, exc_info=True)
            QMessageBox.critical(self, "Delete Failed", str(exc))
            return
        self._append_log(f"Deleted {choice} and dropped its dyn:hasSimulation link.")
        push_saved_paths(
            self.main_window, f"sim: delete {choice}",
            [folder, specimen_dir / f"{specimen_id}_specimen.ttl"],
        )
        # The latest sim curve may have changed; re-plot.
        self._plot_specimen(specimen_id)

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _set_all_checked(self, checked: bool) -> None:
        for i, row in enumerate(self._rows):
            if not self._specimen_selectable(row):
                continue
            item = self._table.item(i, _CHECK)
            if item is not None:
                item.setCheckState(
                    Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                )

    def _selected_ready_ids(self) -> list[str]:
        out: list[str] = []
        for i, row in enumerate(self._rows):
            item = self._table.item(i, _CHECK)
            if (
                self._specimen_selectable(row) and item is not None
                and item.checkState() == Qt.CheckState.Checked
            ):
                out.append(row.specimen_id)
        return out

    def _selected_variant_bundles(self) -> list:
        """Checked, sets-ready mesh-variant bundle paths (panel order)."""
        out = []
        for i, cand in enumerate(self._variant_rows):
            item = self._var_table.item(i, _V_CHECK)
            if (
                cand.has_sets and item is not None
                and item.checkState() == Qt.CheckState.Checked
            ):
                out.append(cand.bundle)
        return out

    def _run_plan_size(self) -> tuple[int, list]:
        """Return (run count, selected mesh bundles or None) for the current selection.

        Batch scope (variants present): count = specimens × selected variants
        (per-specimen override meshes add a few more, not counted here).
        All-specimens scope (no variants): one auto-resolved run per specimen,
        and ``mesh_bundles`` is ``None``.
        """
        n_spec = len(self._selected_ready_ids())
        if not self._variant_rows:
            return n_spec, None
        bundles = self._selected_variant_bundles()
        return n_spec * len(bundles), bundles

    def _update_run_count(self) -> None:
        count, bundles = self._run_plan_size()
        n_spec = len(self._selected_ready_ids())
        if bundles is None:
            self._count_label.setText(f"Will run {count} simulation(s)")
        else:
            self._count_label.setText(
                f"Will run {n_spec} specimen(s) × {len(bundles)} mesh(es) "
                f"= {count} simulation(s) (+ any per-specimen override meshes)"
            )

    # ------------------------------------------------------------------
    # Solver settings
    # ------------------------------------------------------------------

    def _update_solver_status(self) -> None:
        exe = Config.lsdyna_exe()
        if exe is None:
            self._solver_label.setText("Solver: not configured")
            self._solver_label.setStyleSheet("color: #b00020;")
        elif not exe.exists():
            self._solver_label.setText("Solver: exe missing on disk")
            self._solver_label.setStyleSheet("color: #b00020;")
        else:
            self._solver_label.setText(
                f"Solver: {exe.name}  |  {Config.sim_ncpu()} cores / "
                f"{Config.sim_memory_gb()} GB"
            )
            self._solver_label.setStyleSheet("color: #2e7d32;")

    def _open_solver_settings(self) -> None:
        dlg = SolverSettingsDialog(self)
        if dlg.exec():
            self._update_solver_status()

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def _start_run(self, *, solve: bool) -> None:
        if self._worker is not None:
            return
        ids = self._selected_ready_ids()
        if not ids:
            QMessageBox.information(
                self, "Nothing selected",
                "Select at least one ready specimen to run.",
            )
            return
        count, mesh_bundles = self._run_plan_size()
        if self._variant_rows and not mesh_bundles:
            QMessageBox.information(
                self, "No mesh selected",
                "Select at least one sets-ready mesh variant to run.",
            )
            return
        if solve:
            exe = Config.lsdyna_exe()
            if exe is None or not exe.exists():
                QMessageBox.warning(
                    self, "Solver not configured",
                    "The LS-DYNA executable is not set (or missing on disk).\n"
                    "Use 'Configure solver...' before running a solve.",
                )
                return
            if count > _BIG_RUN_THRESHOLD:
                reply = QMessageBox.question(
                    self, "Large run",
                    f"This will launch {count} LS-DYNA solves "
                    f"(plus any per-specimen override meshes).\n\nProceed?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return

        operator_uri = None
        if self.main_window is not None and hasattr(self.main_window, "get_current_user"):
            try:
                operator_uri = self.main_window.get_current_user()
            except Exception:
                operator_uri = None
        # Block before any solve when no user is selected: every SimRun
        # activity records its operator (dyn:hasUser) and creator, and
        # run_batch refuses to start without one. Mirrors the lattice
        # tabs' "No User Selected" guard.
        if not operator_uri:
            QMessageBox.warning(
                self, "No User Selected",
                "Select a user from the action panel before running - "
                "each simulation run records the user who ran it for "
                "provenance.",
            )
            return

        verb = "Solving" if solve else "Assembling decks for"
        self._log.clear()
        self._summary.setText("")
        self._append_log(f"{verb} {len(ids)} specimen(s): {', '.join(ids)}")
        self._progress.setRange(0, max(count, 1))
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._set_running(True)

        self._worker = SimRunWorker(
            self.ontology_manager, ids, solve=solve, mesh_bundles=mesh_bundles,
            operator_uri=operator_uri, app_version=Config.VERSION,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_done)
        self._worker.start()

    def _on_progress(self, i: int, n: int, outcome: Any) -> None:
        # n is the real plan size (includes per-specimen override meshes).
        self._progress.setMaximum(max(n, 1))
        self._progress.setValue(i)
        self._append_log(
            f"[{i}/{n}] {outcome.specimen_id}: {outcome.status} - {outcome.message}"
        )
        idx = self._row_by_specimen.get(outcome.specimen_id)
        if idx is not None:
            item = self._table.item(idx, _VERDICT)
            if item is not None:
                item.setText(f"{outcome.status}: {outcome.message}")

    def _on_finished(self, outcomes: list) -> None:
        from collections import Counter
        counts = Counter(o.status for o in outcomes)
        self._summary.setText(
            "Done - "
            + ", ".join(f"{n} {s}" for s, n in counts.items())
        )
        # Refresh the comparison plot — the run that just finished may now
        # have a simulated curve for the specimen on display.
        if self._current_plot_specimen is not None:
            self._plot_specimen(self._current_plot_specimen)

        # Push the FAIR artifacts of each run that wrote a bundle (Planned
        # + Completed): the SimRun *.ttl and, for a solve, the
        # stress-strain CSV. The solver result binaries in the same folder
        # are gitignored, so only the small artifacts reach the hub. Routed
        # through the shared fail-soft forwarder — a no-op when sync is
        # unwired (detached widget / --no-sync) or the path is restricted.
        runs = [o.ttl_path.parent for o in outcomes if o.ttl_path is not None]
        if runs:
            # Also push each touched specimen TTL — write_sim_run_bundle
            # appended a dyn:hasSimulation link to it (specimen TTL sits two
            # levels up from the bundle: {specimen}/{SimRun_NNN}/bundle.ttl).
            # The copies of the test files the runs read go along.
            push_paths = [*runs, *dict.fromkeys(copy for run in runs for copy in kept_copies(run))]
            seen: set = set()
            for o in outcomes:
                if o.ttl_path is None:
                    continue
                specimen_ttl = (
                    o.ttl_path.parent.parent / f"{o.specimen_id}_specimen.ttl"
                )
                if specimen_ttl.exists() and specimen_ttl not in seen:
                    seen.add(specimen_ttl)
                    push_paths.append(specimen_ttl)
            push_saved_paths(
                self.main_window, f"sim: {len(runs)} SHPB run(s)", push_paths,
            )

    def _on_failed(self, message: str) -> None:
        self._append_log(f"ERROR: {message}")
        QMessageBox.critical(self, "Batch run failed", message)

    def _on_worker_done(self) -> None:
        self._worker = None
        self._set_running(False)
        self._progress.setVisible(False)

    def _set_running(self, running: bool) -> None:
        for w in (
            self._run_btn, self._inspect_btn, self._refresh_btn,
            self._batch_combo, self._configure_btn,
            self._select_all_btn, self._select_none_btn, self._delete_btn,
            self._table, self._var_table,
        ):
            w.setEnabled(not running)

    def _append_log(self, msg: str) -> None:
        self._log.append(msg)
