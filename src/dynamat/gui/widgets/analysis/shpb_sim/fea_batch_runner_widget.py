"""
``FEABatchRunnerWidget`` — pick specimens, verdict readiness, run SHPB sims.

Role
----
The "FEA Batch Runner" activity. Lists specimens (all, or a manufacturing
batch's members) with a per-row sim-readiness verdict (mesh boundary sets
/ active calibration card / incident-velocity parquet), then assembles +
solves the selected ones through the SHPB-sim pipeline off the UI thread.

Flow
----
Batch combo -> :func:`...readiness_rows.list_specimen_ids` ->
:func:`...readiness_rows.build_readiness_rows` -> table. "Inspect Deck"
runs :func:`...sim.run_batch` with ``solve=False`` (assemble + write a
Planned bundle, no LS-DYNA); "Run Selected" runs it with ``solve=True``
(full solve + post-process), both via :class:`SimRunWorker`. Solver exe /
cores / memory are configured through :class:`SolverSettingsDialog`.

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
    QAbstractItemView, QMessageBox,
)

from .....config import Config
from .....ontology.core.namespace_manager import NamespaceManager
from .readiness_rows import (
    ReadinessRow, build_readiness_rows, list_specimen_ids,
)
from .sim_run_worker import SimRunWorker
from .solver_settings_dialog import SolverSettingsDialog

logger = logging.getLogger(__name__)

_BATCH_CLASS = "https://dynamat.utep.edu/ontology#SpecimenBatchID"
#: Combo sentinel for the unselected placeholder (distinct from None = all).
_NO_SCOPE = "__select_scope__"
_COLS = ["Run", "Specimen", "Material", "Mesh", "Card", "Parquet", "Readiness"]
_CHECK, _SPECIMEN, _MATERIAL, _MESH, _CARD, _PARQUET, _VERDICT = range(7)
_OK = "✓"   # check mark
_NO = "✗"   # ballot x


class FEABatchRunnerWidget(QWidget):
    """Batch combo + specimen readiness table + assemble/solve controls."""

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self._rows: list[ReadinessRow] = []
        self._worker: SimRunWorker | None = None
        self._row_by_specimen: dict[str, int] = {}
        self._build_ui()
        self._populate_batches()
        self._update_solver_status()
        self._refresh_table()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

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

        # Table
        self._table = QTableWidget(0, len(_COLS))
        self._table.setHorizontalHeaderLabels(_COLS)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(_VERDICT, QHeaderView.ResizeMode.Stretch)
        for c in (_CHECK, _MESH, _CARD, _PARQUET):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._table, stretch=1)

        # Actions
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
            self._fill_table()
            return
        try:
            from PyQt6.QtWidgets import QApplication
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                ids = list_specimen_ids(self.ontology_manager, batch_uri)
                self._rows = build_readiness_rows(self.ontology_manager, ids)
            finally:
                QApplication.restoreOverrideCursor()
        except Exception as exc:
            logger.error("Failed to build readiness rows: %s", exc, exc_info=True)
            self._rows = []
        self._fill_table()

    def _fill_table(self) -> None:
        self._row_by_specimen.clear()
        self._table.setRowCount(len(self._rows))
        for i, row in enumerate(self._rows):
            self._row_by_specimen[row.specimen_id] = i

            check = QTableWidgetItem()
            if row.is_ready:
                check.setFlags(
                    Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                )
                check.setCheckState(Qt.CheckState.Checked)
            else:
                # Not runnable -> non-checkable, unchecked.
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
            self._table.setItem(i, _CARD, self._flag_item(row.has_card))
            self._table.setItem(i, _PARQUET, self._flag_item(row.has_parquet))

            verdict = QTableWidgetItem(row.verdict)
            verdict.setForeground(
                QColor("#2e7d32") if row.is_ready else QColor("#b00020")
            )
            if row.warnings and row.is_ready:
                verdict.setToolTip("\n".join(row.warnings))
            elif row.issues:
                verdict.setToolTip("\n".join(row.issues))
            self._table.setItem(i, _VERDICT, verdict)

    @staticmethod
    def _flag_item(ok: bool) -> QTableWidgetItem:
        item = QTableWidgetItem(_OK if ok else _NO)
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        item.setForeground(QColor("#2e7d32") if ok else QColor("#b00020"))
        return item

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _set_all_checked(self, checked: bool) -> None:
        for i, row in enumerate(self._rows):
            if not row.is_ready:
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
                row.is_ready and item is not None
                and item.checkState() == Qt.CheckState.Checked
            ):
                out.append(row.specimen_id)
        return out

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
        if solve:
            exe = Config.lsdyna_exe()
            if exe is None or not exe.exists():
                QMessageBox.warning(
                    self, "Solver not configured",
                    "The LS-DYNA executable is not set (or missing on disk).\n"
                    "Use 'Configure solver...' before running a solve.",
                )
                return

        operator_uri = None
        if self.main_window is not None and hasattr(self.main_window, "get_current_user"):
            try:
                operator_uri = self.main_window.get_current_user()
            except Exception:
                operator_uri = None

        verb = "Solving" if solve else "Assembling decks for"
        self._log.clear()
        self._summary.setText("")
        self._append_log(f"{verb} {len(ids)} specimen(s): {', '.join(ids)}")
        self._progress.setRange(0, len(ids))
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._set_running(True)

        self._worker = SimRunWorker(
            self.ontology_manager, ids, solve=solve,
            operator_uri=operator_uri, app_version=getattr(Config, "APP_VERSION", None),
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_done)
        self._worker.start()

    def _on_progress(self, i: int, n: int, outcome: Any) -> None:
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
            self._select_all_btn, self._select_none_btn,
        ):
            w.setEnabled(not running)

    def _append_log(self, msg: str) -> None:
        self._log.append(msg)
