"""SHPB Forward Solver — standalone ribbon activity.

Role
----
Top-level activity widget (sibling of Calibration / FEA Batch Runner /
Visualize / Inspect) that drives the **Level-2** SHPB forward solver
:func:`dynamat.models.calibration.pinn.forward.solver.shpb_predict`.  Mirrors
notebook ``JC_PINN_Evaluation.ipynb`` Section 8.2 (cells 31-33): pick a
saved PINN calibration run, select one of its tests, and predict the
full SHPB experiment — incident / reflected / transmitted bar pulses —
in two modes:

- **Planning** (:class:`StrikerPulse`) — synthetic trapezoidal incident
  pulse from striker velocity / length / rise-time.  Edit the striker
  velocity to run a what-if before testing.
- **Measured** (:class:`MeasuredPulse`) — the real incident pulse from
  the specimen's processed CSV, compared against the observed result.
  The whole pulse is the input; the integration stops at ``2 L / c`` or
  at the operator's response end (``dyn:hasResponseEndIndex``, read
  from the test record beside the CSV; 2026-12-10), whichever comes
  first, so the prediction covers the response the observed curve keeps.

Unlike the calibration wizard's Level-1 forward pages (which read a live
``CalibrationState``), this tab is self-contained: it reconstructs a
state from an on-disk run via
:meth:`CalibrationState.from_run_folder`.  The run picker is a compact
material-combo + run-table built in-widget (no TTL / loss detail
viewers), fed by :class:`CalibrationBrowseQueries`.  Bar / striker /
specimen parameters are seeded from the
selected test's equipment graph via
:attr:`OntologyManager.shpb_queries` and converted to SI through
:meth:`DomainQueries.convert_property_to_si`, then exposed as editable
fields.  The heavy solve is button-gated and dispatched to a
:class:`SHPBForwardWorker` off the GUI thread.

Ontology Terms
--------------
Reads (per selected test, via :attr:`OntologyManager.shpb_queries`):
``dyn:hasStrikerVelocity``, ``dyn:hasStrikerBar`` / ``dyn:hasIncidentBar``
/ ``dyn:performedOn`` (equipment links), ``dyn:hasOriginalLength``,
``dyn:hasWaveSpeed`` / ``dyn:hasElasticModulus`` / ``dyn:hasDensity`` /
``dyn:hasOriginalCrossSection``, ``dyn:hasOriginalHeight`` /
``dyn:hasOriginalDiameter``, ``dyn:hasResponseEndIndex`` (the measured
mode's end).  Writes nothing — the tab is plot-only.

Related Modules
---------------
- :mod:`.shpb_forward_worker` — the off-thread solver.
- :mod:`dynamat.models.calibration.pinn.forward.solver` — :func:`shpb_predict`.
- :mod:`dynamat.models.calibration.pinn.forward.inputs` — input dataclasses.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`material_from_dataset`.
- :mod:`...strength_model_calibration.state.calibration_state` —
  :meth:`CalibrationState.from_run_folder` reconstructs the model +
  dataset from disk.
- :mod:`...strength_model_calibration.widgets.calibration_browse_panel`
  — source of the :class:`CalibrationRunSummary` row dataclass.
- :mod:`dynamat.ontology.query.calibration_browse_queries` — the
  disk-walking run-summary query feeding the run table.

Public API
----------
- :class:`ShpbForwardSolverWidget`
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QMessageBox,
    QPushButton, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from ...plotting import TraceSpec, create_plot_widget
from ..strength_model_calibration.constants import MATERIAL_URI
from ..strength_model_calibration.state.calibration_state import (
    CalibrationState,
)
from ..strength_model_calibration.widgets.calibration_browse_panel import (
    CalibrationRunSummary,
)
from .shpb_forward_worker import SHPBForwardWorker

logger = logging.getLogger(__name__)

# Dense-output grid handed to both shpb_predict solves (matches the
# notebook's Section 8.2 calls).  Plot-only — no on-disk artefact to
# reproduce, so not pinned in the ontology.
_N_EVAL: int = 1000

# Display ↔ SI scale factors for the editable parameter spinboxes — GUI
# presentation only (the solver consumes SI dataclasses).  Ontology → SI
# seeding goes through DomainQueries.convert_property_to_si.
_M_TO_MM: float = 1.0e3
_S_TO_US: float = 1.0e6
_PA_TO_GPA: float = 1.0e-9
_M2_TO_MM2: float = 1.0e6

# Default pulse-shaper rise time (µs); matches notebook Section 8.2.
_DEFAULT_RISE_US: float = 14.0


class ShpbForwardSolverWidget(QWidget):
    """Standalone SHPB Level-2 forward-solver activity.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active ontology manager.  Supplies ``shpb_queries`` /
        ``domain_queries`` for parameter seeding, the material combo,
        and the run-browse query.
    main_window : QMainWindow or None, optional
        Host window (for logging / user context); unused beyond storage.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    _state : CalibrationState or None
        Reconstructed run state (dataset + trained network) after Load;
        ``None`` until a run is loaded.
    _param_inputs : dict[str, QDoubleSpinBox]
        Editable solver-parameter fields keyed by logical name.
    _plots : dict[str, BasePlotWidget]
        Four output tabs keyed by plot id.
    _prediction_cache : dict[str, dict]
        ``test_id`` → ``{'planning': result, 'measured': result}``.
    """

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.qudt_manager = getattr(ontology_manager, "qudt_manager", None)

        self._state: CalibrationState | None = None
        self._materials: list[dict] = []
        self._selected_summary: CalibrationRunSummary | None = None

        # Run browse query — disk-walking summary fetcher for the panel.
        try:
            from .....ontology.query import CalibrationBrowseQueries
            self._browse_queries = CalibrationBrowseQueries(ontology_manager)
            self._query_fn = self._browse_queries.list_runs_for_material
        except Exception as exc:  # noqa: BLE001
            logger.warning("CalibrationBrowseQueries unavailable: %s", exc)
            self._query_fn = lambda _uri: []

        # Widgets.
        self._material_combo: QComboBox | None = None
        self._run_table: QTableWidget | None = None
        self._summaries: list[CalibrationRunSummary] = []
        self._load_btn: QPushButton | None = None
        self._model_label: QLabel | None = None
        self._table: QTableWidget | None = None
        self._param_inputs: dict[str, QDoubleSpinBox] = {}
        self._planning_chk: QCheckBox | None = None
        self._measured_chk: QCheckBox | None = None
        self._compute_btn: QPushButton | None = None
        self._status_label: QLabel | None = None
        self._tabs: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        self._solver_controls: QWidget | None = None

        # Caches.
        self._tests: list[Any] = []
        self._prediction_cache: dict[str, dict] = {}
        self._measured_cache: dict[str, Any] = {}
        # test_id -> the response end's time after t = 0 (s): the measured
        # mode integrates no further.
        self._measured_end_s: dict[str, float] = {}
        self._worker: Any = None
        self._active_test_id: str | None = None

        self._build_ui()
        self._populate_materials()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        """Scrollable left control column + right plot pane; status strip below."""
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_left_column())
        splitter.addWidget(self._build_plot_pane())
        # Left column keeps its size; the plot pane absorbs window growth.
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([440, 760])
        root.addWidget(splitter, stretch=1)

        self._status_label = QLabel(
            "Select a material and load a calibration run to begin."
        )
        self._status_label.setStyleSheet("color: gray; padding: 2px;")
        root.addWidget(self._status_label)

    def _build_left_column(self) -> QScrollArea:
        """Stack every non-plot panel in a scroll area.

        Model selection, the test table, the parameter form, and the
        mode / compute controls add up to more vertical space than a
        modest window offers — wrapping them in a :class:`QScrollArea`
        keeps the test table usably tall (it has its own minimum height)
        while letting the user scroll to the controls below it.
        """
        container = QWidget()
        col = QVBoxLayout(container)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(8)

        col.addWidget(self._build_model_selection_group())

        # Solver controls — disabled until a model is loaded.
        self._solver_controls = QWidget()
        sc = QVBoxLayout(self._solver_controls)
        sc.setContentsMargins(0, 0, 0, 0)
        sc.setSpacing(8)
        self._build_tests_group(sc)
        self._build_param_panel(sc)
        self._build_modes_and_compute(sc)
        self._solver_controls.setEnabled(False)
        col.addWidget(self._solver_controls)
        col.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(container)
        scroll.setMinimumWidth(420)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return scroll

    def _build_model_selection_group(self) -> QGroupBox:
        """Material combo + run table (no TTL / loss detail viewers)."""
        group = self._group("Model Selection")
        v = QVBoxLayout(group)

        material_row = QHBoxLayout()
        material_row.addWidget(QLabel("Material:"))
        self._material_combo = QComboBox()
        self._material_combo.currentIndexChanged.connect(self._on_material_changed)
        material_row.addWidget(self._material_combo, stretch=1)
        v.addLayout(material_row)

        self._run_table = QTableWidget(0, 5)
        self._run_table.setHorizontalHeaderLabels(
            ["Run", "Type", "CCC", "Tests", "Date"],
        )
        self._run_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._run_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows,
        )
        self._run_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection,
        )
        self._run_table.verticalHeader().setVisible(False)
        self._run_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch,
        )
        self._run_table.currentCellChanged.connect(self._on_run_row_changed)
        self._run_table.setMinimumHeight(150)
        v.addWidget(self._run_table)

        actions = QHBoxLayout()
        self._model_label = QLabel("No model loaded.")
        self._model_label.setStyleSheet("color: #cccccc; font-style: italic;")
        self._model_label.setWordWrap(True)
        actions.addWidget(self._model_label, stretch=1)
        self._load_btn = QPushButton("Load Model")
        self._load_btn.setEnabled(False)
        self._load_btn.setToolTip(
            "Reconstruct the selected calibration run (network + dataset) "
            "from disk and enable the forward solver."
        )
        self._load_btn.clicked.connect(self._on_load_clicked)
        actions.addWidget(self._load_btn)
        v.addLayout(actions)

        return group

    def _build_tests_group(self, parent_layout: QVBoxLayout) -> None:
        """Test-selection table (kept tall enough to pick a row comfortably)."""
        group = self._group("Tests")
        tg = QVBoxLayout(group)
        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Test ID", "Rate (/s)", "Specimen"])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.currentCellChanged.connect(self._on_row_changed)
        self._table.setMinimumHeight(180)
        tg.addWidget(self._table)
        parent_layout.addWidget(group)

    def _build_modes_and_compute(self, parent_layout: QVBoxLayout) -> None:
        """Planning / measured toggles + the Compute button."""
        mode_row = QHBoxLayout()
        self._planning_chk = QCheckBox("Planning (StrikerPulse)")
        self._planning_chk.setChecked(True)
        self._measured_chk = QCheckBox("Measured pulse")
        self._measured_chk.setChecked(True)
        mode_row.addWidget(self._planning_chk)
        mode_row.addWidget(self._measured_chk)
        mode_row.addStretch()
        parent_layout.addLayout(mode_row)

        btn_row = QHBoxLayout()
        self._compute_btn = QPushButton("Compute")
        self._compute_btn.setEnabled(False)
        self._compute_btn.setToolTip(
            "Run shpb_predict for the selected test in the enabled "
            "mode(s).  Heavy (~10-20 s on CPU); cached per test."
        )
        self._compute_btn.clicked.connect(self._on_compute_clicked)
        btn_row.addWidget(self._compute_btn)
        btn_row.addStretch()
        parent_layout.addLayout(btn_row)

    def _build_plot_pane(self) -> QWidget:
        """Right pane — four output tabs."""
        right = QWidget()
        rp = QVBoxLayout(right)
        rp.setContentsMargins(0, 0, 0, 0)
        self._tabs = QTabWidget()
        for plot_id, name in (
            ("sigma", "σ vs ε"),
            ("incident", "Incident Pulse"),
            ("rate", "Strain Rate"),
            ("pulses", "Reflected / Transmitted"),
        ):
            self._plots[plot_id] = self._make_plot(name)
            self._tabs.addTab(self._plots[plot_id] or QLabel("Plot unavailable"), name)
        rp.addWidget(self._tabs, stretch=1)
        return right

    def _build_param_panel(self, parent_layout: QVBoxLayout) -> None:
        """Editable solver-parameter form (display units)."""
        group = self._group("Solver Parameters")
        form = QFormLayout(group)
        specs = [
            ("v_striker", "Striker velocity:", 2, 1.0e4, " m/s"),
            ("L_striker", "Striker length:", 2, 1.0e4, " mm"),
            ("rise_time", "Pulse-shaper rise:", 1, 1.0e3, " µs"),
            ("bar_wave_speed", "Bar wave speed:", 1, 1.0e5, " m/s"),
            ("bar_E", "Bar modulus:", 2, 1.0e3, " GPa"),
            ("bar_area", "Bar cross-section:", 3, 1.0e6, " mm²"),
            ("bar_density", "Bar density:", 1, 1.0e6, " kg/m³"),
            ("spec_height", "Specimen height:", 3, 1.0e3, " mm"),
            ("spec_diameter", "Specimen diameter:", 3, 1.0e3, " mm"),
        ]
        for key, label, decimals, maximum, suffix in specs:
            spin = QDoubleSpinBox()
            spin.setRange(0.0, maximum)
            spin.setDecimals(decimals)
            spin.setSuffix(suffix)
            self._param_inputs[key] = spin
            form.addRow(label, spin)
        parent_layout.addWidget(group)

    def _group(self, title: str) -> QGroupBox:
        """Bold-titled group box helper."""
        group = QGroupBox(title)
        font = QFont()
        font.setBold(True)
        group.setFont(font)
        return group

    def _make_plot(self, label: str):
        """Build a plot widget, returning ``None`` (caller falls back) on error."""
        try:
            return create_plot_widget(
                self.ontology_manager, self.qudt_manager, show_toolbar=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not create %s plot: %s", label, exc)
            return None

    def _set_status(self, message: str, *, error: bool = False) -> None:
        """Update the bottom status strip."""
        if self._status_label is not None:
            self._status_label.setStyleSheet(
                f"color: {'red' if error else 'gray'}; padding: 2px;"
            )
            self._status_label.setText(message)
        (logger.error if error else logger.info)(message)

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------

    def _populate_materials(self) -> None:
        """Fill the material combo from ``dyn:Material`` individuals."""
        try:
            instances = self.ontology_manager.domain_queries.get_instances_of_class(
                MATERIAL_URI, include_subclasses=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to load materials: %s", exc)
            instances = []
        self._materials = instances
        self._material_combo.blockSignals(True)
        self._material_combo.clear()
        self._material_combo.addItem("— Select Material —", None)
        for inst in instances:
            label = (
                inst.get("label") or inst.get("name")
                or inst["uri"].split("#")[-1]
            )
            self._material_combo.addItem(label, inst["uri"])
        self._material_combo.blockSignals(False)

    def _on_material_changed(self) -> None:
        """Re-query the run table for the selected material."""
        uri = self._material_combo.currentData()
        self._selected_summary = None
        if self._load_btn is not None:
            self._load_btn.setEnabled(False)
        summaries: list[CalibrationRunSummary] = []
        if uri:
            try:
                summaries = list(self._query_fn(uri))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Run query failed for %s: %s", uri, exc)
        self._populate_run_table(summaries)

    def _populate_run_table(self, summaries: list[CalibrationRunSummary]) -> None:
        """Fill the run table; selection drives Load."""
        self._summaries = list(summaries)
        self._run_table.setSortingEnabled(False)
        self._run_table.setRowCount(0)
        for s in self._summaries:
            row = self._run_table.rowCount()
            self._run_table.insertRow(row)
            # CCC now travels in the summary's model-agnostic metric
            # dict alongside the other five card metrics; the dedicated
            # ``mean_ccc`` field was folded into it 2026-08-10.
            ccc_value = (s.metrics or {}).get("CCC")
            ccc = "—" if ccc_value is None else f"{ccc_value:.3f}"
            cells = [
                s.run_name,
                "Ensemble" if s.is_ensemble else "Single",
                ccc,
                str(s.n_tests),
                (s.timestamp or "")[:10],
            ]
            for col, text in enumerate(cells):
                self._run_table.setItem(row, col, QTableWidgetItem(text))
        self._run_table.resizeColumnsToContents()
        self._run_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch,
        )

    def _on_run_row_changed(
        self, current_row: int, current_col: int,
        previous_row: int, previous_col: int,
    ) -> None:
        """Cache the picked run summary and enable Load."""
        if current_row == previous_row:
            return
        if 0 <= current_row < len(self._summaries):
            self._selected_summary = self._summaries[current_row]
        else:
            self._selected_summary = None
        if self._load_btn is not None:
            self._load_btn.setEnabled(self._selected_summary is not None)

    def _on_load_clicked(self) -> None:
        """Reconstruct state from the selected run folder and enable the solver."""
        if self._selected_summary is None:
            return
        run_dir = Path(self._selected_summary.run_dir)
        self._set_status(f"Loading model from {run_dir.name} …")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            state = CalibrationState.from_run_folder(run_dir, self.ontology_manager)
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            logger.error("from_run_folder failed for %s: %s", run_dir, exc)
            QMessageBox.critical(
                self, "Load Failed",
                f"Could not reconstruct the calibration run:\n{exc}",
            )
            self._set_status(f"Load failed: {exc}", error=True)
            return
        finally:
            QApplication.restoreOverrideCursor()

        if self._resolve_network(state) is None:
            QMessageBox.warning(
                self, "No Network",
                "The selected run did not yield a trained network.",
            )
            self._set_status("Loaded run has no usable network.", error=True)
            return

        self._state = state
        self._prediction_cache = {}
        self._measured_cache = {}
        self._measured_end_s = {}
        self._clear_plots()
        self._populate_test_table()
        self._solver_controls.setEnabled(True)
        name = getattr(state, "material_name", None) or run_dir.name
        self._model_label.setText(f"Loaded: {name} — {run_dir.name}")
        self._model_label.setStyleSheet("color: white;")
        self._set_status(
            f"Model loaded ({len(self._tests)} tests).  Select a test, "
            "review parameters, then Compute."
        )

    # ------------------------------------------------------------------
    # Test table + parameter seeding
    # ------------------------------------------------------------------

    def _populate_test_table(self) -> None:
        """Fill the test table from the loaded dataset's tests."""
        self._tests = list(getattr(self._state.dataset, "tests", []) or [])
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        for test in self._tests:
            mask = test.w_point > 0
            rate = (
                float(np.mean(np.abs(test.strain_rate[mask])))
                if mask.any() else 0.0
            )
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(row, 0, QTableWidgetItem(test.test_id))
            self._table.setItem(row, 1, QTableWidgetItem(f"{rate:.0f}"))
            self._table.setItem(row, 2, QTableWidgetItem(test.specimen_id))
        self._table.resizeColumnsToContents()
        self._table.setSortingEnabled(True)
        if self._tests:
            self._table.setCurrentCell(0, 0)

    def _on_row_changed(
        self, current_row: int, current_col: int,
        previous_row: int, previous_col: int,
    ) -> None:
        """Seed parameters for the selected test; preview cached results."""
        if current_row == previous_row:
            return
        if current_row < 0 or current_row >= len(self._tests):
            if self._compute_btn is not None:
                self._compute_btn.setEnabled(False)
            return
        test = self._tests[current_row]
        self._active_test_id = test.test_id
        if self._compute_btn is not None:
            self._compute_btn.setEnabled(True)

        self._seed_params(test)
        self._sync_measured_availability(test)

        cached = self._prediction_cache.get(test.test_id)
        if cached:
            self._set_status(f"{test.test_id}: showing cached prediction.")
            self._render_all(test, cached)
        else:
            self._set_status(f"{test.test_id}: click Compute to run the solver.")
            self._clear_plots()

    def _seed_params(self, test) -> None:
        """Seed editable fields from the test's equipment graph (→ SI → display).

        Missing properties leave the existing field value untouched.
        """
        sq = self.ontology_manager.shpb_queries
        dq = self.ontology_manager.domain_queries

        def _to_si(value, prop):
            if value is None:
                return None
            try:
                return dq.convert_property_to_si(float(value), prop)
            except Exception as exc:  # noqa: BLE001 — seeding is best-effort
                logger.debug("convert_property_to_si(%s) failed: %s", prop, exc)
                return None

        def _set(key, value, scale):
            if value is not None:
                self._param_inputs[key].setValue(value * scale)

        try:
            equip = sq.get_test_equipment_uris(test.test_uri)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Equipment seed failed for %s: %s", test.test_id, exc)
            return

        _set("v_striker",
             _to_si(sq.get_property_value(test.test_uri, "hasStrikerVelocity"),
                    "hasStrikerVelocity"), 1.0)

        striker_uri = equip.get("striker_bar")
        if striker_uri:
            _set("L_striker",
                 _to_si(sq.get_property_value(striker_uri, "hasOriginalLength"),
                        "hasOriginalLength"), _M_TO_MM)

        bar_uri = equip.get("incident_bar")
        if bar_uri:
            bar = sq.get_bar_properties(bar_uri)
            _set("bar_wave_speed",
                 _to_si(bar.get("hasWaveSpeed"), "hasWaveSpeed"), 1.0)
            _set("bar_E",
                 _to_si(bar.get("hasElasticModulus"), "hasElasticModulus"),
                 _PA_TO_GPA)
            _set("bar_density",
                 _to_si(bar.get("hasDensity"), "hasDensity"), 1.0)
            _set("bar_area",
                 _to_si(bar.get("hasOriginalCrossSection"),
                        "hasOriginalCrossSection"), _M2_TO_MM2)

        spec_uri = equip.get("specimen") or test.specimen_uri
        if spec_uri:
            geom = sq.get_specimen_geometry(spec_uri)
            _set("spec_height",
                 _to_si(geom.get("hasOriginalHeight"), "hasOriginalHeight"),
                 _M_TO_MM)
            _set("spec_diameter",
                 _to_si(geom.get("hasOriginalDiameter"), "hasOriginalDiameter"),
                 _M_TO_MM)

        if self._param_inputs["rise_time"].value() == 0.0:
            self._param_inputs["rise_time"].setValue(_DEFAULT_RISE_US)

    def _sync_measured_availability(self, test) -> None:
        """Enable / disable the measured toggle based on CSV availability."""
        pulse = self._load_measured_pulse(test)
        self._measured_cache[test.test_id] = pulse
        if self._measured_chk is None:
            return
        if pulse is None:
            self._measured_chk.setChecked(False)
            self._measured_chk.setEnabled(False)
            self._measured_chk.setToolTip(
                "No processed CSV found for this specimen — measured mode "
                "unavailable."
            )
        else:
            self._measured_chk.setEnabled(True)
            self._measured_chk.setToolTip("")

    def _load_measured_pulse(self, test) -> Any:
        """Load the measured incident pulse from the specimen's processed CSV.

        Globs ``<SPECIMENS_DIR>/<specimen>/processed/*processed*.csv`` and
        reads the windowed incident strain + time (ms → s).  ``None`` when
        no CSV / column is found.  The whole pulse is kept (it is the
        loading); the time of the test's response end, when it records
        one, goes to ``_measured_end_s`` (the integration's end).
        """
        try:
            import pandas as pd
            from dynamat.config import config as app_config
            from dynamat.mechanical.shpb.io import response_end as RE
            from dynamat.models.calibration.pinn.forward.inputs import MeasuredPulse
        except Exception as exc:  # noqa: BLE001
            logger.debug("Measured-pulse deps unavailable: %s", exc)
            return None

        folder = test.specimen_id.replace("_", "-")
        specimen_dir = Path(app_config.SPECIMENS_DIR) / folder
        candidates = list(specimen_dir.glob("processed/*processed*.csv"))
        if not candidates:
            logger.debug("No processed CSV under %s", specimen_dir)
            return None
        try:
            df = pd.read_csv(candidates[0])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to read %s: %s", candidates[0], exc)
            return None

        time_col = "time_windowed" if "time_windowed" in df.columns else "time"
        inc_col = (
            "incident_windowed" if "incident_windowed" in df.columns
            else "incident"
        )
        if time_col not in df.columns or inc_col not in df.columns:
            logger.debug("CSV %s missing time/incident columns", candidates[0])
            return None

        time_s = df[time_col].to_numpy() / 1000.0  # ms → s
        end = RE.response_end_for_processed(candidates[0])
        self._measured_end_s.pop(test.test_id, None)
        if end is not None and end < len(time_s):
            self._measured_end_s[test.test_id] = float(time_s[end])
        return MeasuredPulse(time=time_s, strain=df[inc_col].to_numpy())

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def _resolve_network(self, state: CalibrationState):
        """Resolve the trained network (single-seed lone net / ensemble seed)."""
        result = getattr(state, "training_result", None)
        if result is None:
            return None
        if not state.is_ensemble():
            return getattr(result, "network", None)
        seed_idx = state.active_seed_index()
        if seed_idx is None:
            seed_idx = 0
        try:
            sr = result.seed_results[seed_idx]
        except (IndexError, AttributeError):
            return None
        tr = getattr(sr, "training_result", None)
        return getattr(tr, "network", None) if tr else None

    def _on_compute_clicked(self) -> None:
        """Assemble solver inputs from the form and dispatch the worker."""
        row = self._table.currentRow() if self._table else -1
        if row < 0 or row >= len(self._tests):
            return
        test = self._tests[row]

        want_planning = self._planning_chk.isChecked()
        want_measured = self._measured_chk.isChecked()
        if not want_planning and not want_measured:
            QMessageBox.warning(
                self, "No Mode Selected",
                "Enable at least one of Planning / Measured before computing.",
            )
            return

        try:
            import torch
            from dynamat.models.calibration.pinn.forward.checkpoint import (
                material_from_dataset,
            )
            from dynamat.models.calibration.pinn.forward.inputs import (
                BarConfig, SpecimenGeometry, StrikerPulse,
            )
        except ImportError as exc:
            QMessageBox.warning(
                self, "Dependencies Missing",
                f"Could not import PyTorch / PINN modules: {exc}",
            )
            return

        network = self._resolve_network(self._state)
        if network is None:
            self._set_status("No network in the loaded run.", error=True)
            return

        v = self._param_inputs
        v_striker = v["v_striker"].value()
        L_striker_m = v["L_striker"].value() / _M_TO_MM
        rise_s = v["rise_time"].value() / _S_TO_US
        bar_ws = v["bar_wave_speed"].value()
        bar_E_pa = v["bar_E"].value() / _PA_TO_GPA
        bar_area_m2 = v["bar_area"].value() / _M2_TO_MM2
        bar_density = v["bar_density"].value()
        spec_h_m = v["spec_height"].value() / _M_TO_MM
        spec_d_m = v["spec_diameter"].value() / _M_TO_MM

        if min(L_striker_m, bar_ws, bar_E_pa, bar_area_m2,
               spec_h_m, spec_d_m) <= 0.0:
            QMessageBox.warning(
                self, "Incomplete Parameters",
                "One or more bar / specimen parameters is zero.  Seed from "
                "a test row or fill them in before computing.",
            )
            return

        bar = BarConfig(
            wave_speed=bar_ws, elastic_modulus=bar_E_pa,
            area=bar_area_m2, density=bar_density,
        )
        specimen = SpecimenGeometry(
            height=spec_h_m, area=math.pi * (spec_d_m / 2.0) ** 2,
        )
        material = material_from_dataset(self._state.dataset)

        striker_pulse = None
        if want_planning:
            if v_striker <= 0.0:
                QMessageBox.warning(
                    self, "Striker Velocity Required",
                    "Planning mode needs a positive striker velocity.",
                )
                return
            striker_pulse = StrikerPulse(
                v_striker=v_striker, L_striker=L_striker_m,
                bar_wave_speed=bar_ws, rise_time=rise_s,
            )

        measured_pulse = (
            self._measured_cache.get(test.test_id) if want_measured else None
        )
        pulse_duration = 2.0 * L_striker_m / bar_ws if measured_pulse else None
        end_s = self._measured_end_s.get(test.test_id)
        if pulse_duration is not None and end_s is not None and end_s > 0.0:
            # No prediction past the response the operator kept.
            pulse_duration = min(pulse_duration, end_s)

        try:
            device_t = next(network.parameters()).device
        except StopIteration:
            device_t = torch.device("cpu")
        network.eval()

        worker = SHPBForwardWorker(
            network=network, bar=bar, specimen=specimen, material=material,
            striker_pulse=striker_pulse, measured_pulse=measured_pulse,
            pulse_duration=pulse_duration, n_eval=_N_EVAL,
            device=str(device_t), parent=self,
        )
        self._worker = worker
        self._active_test_id = test.test_id
        worker.finished_ok.connect(self._on_solve_finished)
        worker.finished_error.connect(self._on_solve_error)

        self._compute_btn.setEnabled(False)
        self._set_status(f"{test.test_id}: running SHPB forward solver …")
        worker.start()

    def _on_solve_error(self, traceback_str: str) -> None:
        """Surface an unhandled worker exception, restore UI state."""
        self._worker = None
        if self._compute_btn is not None:
            self._compute_btn.setEnabled(True)
        QMessageBox.critical(
            self, "SHPB Forward Solver Crashed", traceback_str[:2000],
        )
        self._set_status("Forward solver crashed.", error=True)

    def _on_solve_finished(self, results: dict) -> None:
        """Cache + render the worker's planning / measured results."""
        self._worker = None
        if self._compute_btn is not None:
            self._compute_btn.setEnabled(True)

        test_id = self._active_test_id
        test = self._find_test(test_id) if test_id else None
        if not results:
            self._set_status(f"{test_id}: no mode produced a result.", error=True)
            self._clear_plots()
            return
        if test is None:
            self._set_status(f"{test_id}: test no longer in dataset.", error=True)
            return

        self._prediction_cache[test_id] = results
        self._render_all(test, results)
        bits = [
            f"{m}: status={results[m].solve_status}, "
            f"max_strain={results[m].strain[-1]:.4f}"
            for m in ("planning", "measured") if m in results
        ]
        self._set_status(f"{test_id}: " + "  ·  ".join(bits))

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_all(self, test, results: dict) -> None:
        """Render the four tabs from the planning / measured results."""
        mask = test.w_point > 0
        self._render_sigma(test, results, mask)
        self._render_incident(results)
        self._render_rate(test, results, mask)
        self._render_pulses(results)

    def _render_sigma(self, test, results: dict, mask: np.ndarray) -> None:
        """σ vs ε — observed scatter behind planning + measured curves."""
        plot = self._plots.get("sigma")
        if plot is None:
            return
        specs = [TraceSpec(
            x=test.strain[mask], y=test.stress[mask], label="Observed",
            style={"color": "#888888", "linestyle": "-",
                   "linewidth": 1.0, "alpha": 0.7},
        )]
        self._append_mode_trace(specs, results, "planning", "stress",
                                x_attr="strain", color="#1f77b4")
        self._append_mode_trace(specs, results, "measured", "stress",
                                x_attr="strain", color="#d62728",
                                linestyle="--")
        self._draw(plot, specs, f"SHPB Forward — {test.test_id}",
                   "Strain", "Stress (MPa)")

    def _render_incident(self, results: dict) -> None:
        """Incident strain pulse vs time (µs) — planning vs measured."""
        plot = self._plots.get("incident")
        if plot is None:
            return
        specs: list[TraceSpec] = []
        self._append_mode_trace(specs, results, "planning", "incident",
                                x_attr="time", x_scale=_S_TO_US, color="#1f77b4")
        self._append_mode_trace(specs, results, "measured", "incident",
                                x_attr="time", x_scale=_S_TO_US, color="#d62728",
                                linestyle="--")
        self._draw(plot, specs, "Incident Pulse", "Time (µs)", "Incident strain")

    def _render_rate(self, test, results: dict, mask: np.ndarray) -> None:
        """Strain-rate history vs time (µs) — predictions + observed."""
        plot = self._plots.get("rate")
        if plot is None:
            return
        specs: list[TraceSpec] = []
        self._append_mode_trace(specs, results, "planning", "strain_rate",
                                x_attr="time", x_scale=_S_TO_US, color="#1f77b4")
        self._append_mode_trace(specs, results, "measured", "strain_rate",
                                x_attr="time", x_scale=_S_TO_US, color="#d62728",
                                linestyle="--")
        specs.append(TraceSpec(
            x=test.time[mask] * _S_TO_US, y=test.strain_rate[mask],
            label="Observed",
            style={"color": "#000000", "linestyle": "-",
                   "linewidth": 1.0, "alpha": 0.5},
        ))
        self._draw(plot, specs, "Strain Rate History",
                   "Time (µs)", "Strain rate (/s)")

    def _render_pulses(self, results: dict) -> None:
        """Reflected + transmitted bar pulses vs time (µs)."""
        plot = self._plots.get("pulses")
        if plot is None:
            return
        specs: list[TraceSpec] = []
        for mode, color in (("planning", "#1f77b4"), ("measured", "#d62728")):
            pred = results.get(mode)
            if pred is None:
                continue
            t_us = pred.time * _S_TO_US
            specs.append(TraceSpec(
                x=t_us, y=pred.reflected, label=f"Reflected ({mode})",
                style={"color": color, "linestyle": "-", "linewidth": 1.5},
            ))
            specs.append(TraceSpec(
                x=t_us, y=pred.transmitted, label=f"Transmitted ({mode})",
                style={"color": color, "linestyle": "--", "linewidth": 1.5},
            ))
        self._draw(plot, specs, "Predicted Pulses", "Time (µs)", "Strain")

    def _append_mode_trace(
        self, specs: list, results: dict, mode: str, y_attr: str,
        *, x_attr: str, color: str, x_scale: float = 1.0,
        linestyle: str = "-",
    ) -> None:
        """Append one mode's (x, y) trace to *specs* when present."""
        pred = results.get(mode)
        if pred is None:
            return
        specs.append(TraceSpec(
            x=getattr(pred, x_attr) * x_scale, y=getattr(pred, y_attr),
            label=mode.capitalize(),
            style={"color": color, "linestyle": linestyle, "linewidth": 1.5},
        ))

    def _draw(self, plot, specs: list, title: str, xlabel: str, ylabel: str) -> None:
        """Clear + plot *specs* with labels, grid, refresh."""
        plot.clear()
        try:
            plot.plot_traces(specs)
            plot.set_title(title)
            plot.set_xlabel(xlabel)
            plot.set_ylabel(ylabel)
            plot.enable_grid()
            plot.refresh()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to render '%s': %s", title, exc)

    def _clear_plots(self) -> None:
        """Clear + refresh every tab."""
        for plot in self._plots.values():
            if plot:
                plot.clear()
                plot.refresh()

    def _find_test(self, test_id: str):
        """Locate a loaded test by id, ``None`` on miss."""
        for test in self._tests:
            if test.test_id == test_id:
                return test
        return None
