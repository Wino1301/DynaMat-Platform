"""Data Selection Page — Specimen filters, test discovery, visualization.

Page 1 of the JC-PINN Calibration Wizard. Lets the user filter specimens
by material and manufacturing method, configure quality gates (DQV metrics
and assessment labels), load experiment data via CalibrationExperimentLoader,
and preview stress-strain curves.

Components removed (to be re-added individually later):
- CalibrationConfig form (auto-generated from ontology, 3 groups)
"""

import logging
from typing import Any, Dict, List, Optional

from PyQt6.QtWidgets import (
    QVBoxLayout, QLabel, QComboBox, QPushButton,
    QTableWidget, QTableWidgetItem, QWidget, QFrame,
    QScrollArea, QAbstractItemView, QListWidget, QListWidgetItem,
    QSplitter,
)
from PyQt6.QtCore import Qt

from ...base.base_wizard_page import BaseWizardPage
from ...metric_gate_widget import MetricGateWidget
from ...assessment_gate_widget import AssessmentGateWidget
from ..constants import DYN_NS, MATERIAL_URI
from ..workers.data_loader_worker import DataLoaderWorker

logger = logging.getLogger(__name__)


class DataSelectionPage(BaseWizardPage):
    """Data selection and visualization page.

    Features:
    - Material selector (ComboBox from ontology individuals)
    - Manufacturing method multi-select filter (checkable list)
    - Test manifest table + stress-strain overlay plot
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Data Selection")
        self.setSubTitle("Filter specimens by material and manufacturing method, then load data.")

        self._material_combo: Optional[QComboBox] = None
        self._mfg_method_list: Optional[QListWidget] = None
        self._metric_gate: Optional[MetricGateWidget] = None
        self._assessment_gate: Optional[AssessmentGateWidget] = None
        self._bounds_table: Optional[QTableWidget] = None
        self._manifest_table: Optional[QTableWidget] = None
        self._summary_label: Optional[QLabel] = None
        self._load_btn: Optional[QPushButton] = None
        self._plot = None
        self._worker: Optional[DataLoaderWorker] = None
        self._materials: List[Dict[str, Any]] = []

        # Cache: material_uri -> [{batch_uri, label, methods: [{uri, label}]}]
        self._batch_cache: Dict[str, List[Dict[str, Any]]] = {}

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── Left panel: scroll area directly in splitter ──
        self._left_scroll = QScrollArea()
        self._left_scroll.setWidgetResizable(True)
        self._left_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._left_scroll.setMinimumWidth(360)
        splitter.addWidget(self._left_scroll)
        self._build_left_panel()

        # ── Right panel ──
        right_frame = QFrame()
        right_layout = QVBoxLayout(right_frame)
        splitter.addWidget(right_frame)
        self._build_right_panel(right_layout)

        splitter.setSizes([400, 600])
        layout.addWidget(splitter)

        self._add_status_area()

    def _build_left_panel(self) -> None:
        """Build specimen filters, quality gates, and bounds in the scrollable left panel."""
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(4, 4, 4, 4)
        scroll_layout.setSpacing(6)

        # ── Specimen Filters group ──
        filter_group = self._create_group_box("Specimen Filters")
        filter_layout = QVBoxLayout(filter_group)

        # Material selector
        filter_layout.addWidget(QLabel("Material:"))
        self._material_combo = QComboBox()
        self._material_combo.currentIndexChanged.connect(self._on_material_changed)
        filter_layout.addWidget(self._material_combo)

        # Manufacturing Method multi-select
        filter_layout.addWidget(QLabel("Manufacturing Method:"))
        self._mfg_method_list = QListWidget()
        self._mfg_method_list.setMaximumHeight(120)
        self._mfg_method_list.setToolTip(
            "Check one or more methods to filter by batch.\n"
            "Leave all unchecked to include all batches."
        )
        filter_layout.addWidget(self._mfg_method_list)

        scroll_layout.addWidget(filter_group)

        # ── Assessment Label Gates ──
        assess_group = self._create_group_box("Assessment Label Gates")
        assess_layout = QVBoxLayout(assess_group)
        self._assessment_gate = AssessmentGateWidget(self.ontology_manager)
        assess_layout.addWidget(self._assessment_gate)
        scroll_layout.addWidget(assess_group)

        # ── Quality Metric Gates ──
        gate_group = self._create_group_box("Quality Metric Gates")
        gate_layout = QVBoxLayout(gate_group)
        self._metric_gate = MetricGateWidget(self.ontology_manager)
        gate_layout.addWidget(self._metric_gate)
        scroll_layout.addWidget(gate_group)

        # ── JC Parameter Bounds (read-only, populated on material change) ──
        bounds_group = self._create_group_box("JC Parameter Bounds")
        bounds_layout = QVBoxLayout(bounds_group)
        self._bounds_table = QTableWidget(5, 3)
        self._bounds_table.setHorizontalHeaderLabels(["Parameter", "Lower", "Upper"])
        self._bounds_table.horizontalHeader().setStretchLastSection(True)
        self._bounds_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._bounds_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # Fixed height: header + 5 rows (no internal scrolling)
        row_h = self._bounds_table.verticalHeader().defaultSectionSize()
        header_h = self._bounds_table.horizontalHeader().height() or 25
        self._bounds_table.setFixedHeight(header_h + row_h * 5 + 4)
        for row, param in enumerate(["A (MPa)", "B (MPa)", "n", "C", "m"]):
            self._bounds_table.setItem(row, 0, QTableWidgetItem(param))
            self._bounds_table.setItem(row, 1, QTableWidgetItem("—"))
            self._bounds_table.setItem(row, 2, QTableWidgetItem("—"))
        bounds_layout.addWidget(self._bounds_table)
        scroll_layout.addWidget(bounds_group)

        # Load button
        self._load_btn = QPushButton("Load Data")
        self._load_btn.clicked.connect(self._on_load_data)
        self._load_btn.setEnabled(False)
        scroll_layout.addWidget(self._load_btn)

        scroll_layout.addStretch()
        self._left_scroll.setWidget(scroll_content)

    def _build_right_panel(self, layout: QVBoxLayout) -> None:
        """Build test manifest table and stress-strain plot."""
        # Test manifest table
        table_group = self._create_group_box("Discovered Tests")
        table_layout = QVBoxLayout(table_group)

        self._manifest_table = QTableWidget(0, 6)
        self._manifest_table.setHorizontalHeaderLabels([
            "Test ID", "Specimen", "Strain Rate", "FBC", "Included", "Reason",
        ])
        self._manifest_table.horizontalHeader().setStretchLastSection(True)
        self._manifest_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._manifest_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table_layout.addWidget(self._manifest_table)

        self._summary_label = QLabel("No data loaded")
        self._summary_label.setStyleSheet("color: gray;")
        table_layout.addWidget(self._summary_label)
        layout.addWidget(table_group)

        # Stress-strain overlay plot
        plot_group = self._create_group_box("Stress-Strain Preview")
        plot_layout = QVBoxLayout(plot_group)
        self._plot = self._create_plot(layout=plot_layout, label="Stress-Strain")
        layout.addWidget(plot_group)

    # ==================== INITIALIZATION ====================

    def initializePage(self) -> None:
        super().initializePage()
        if not self._materials:
            self._populate_materials()

    def _populate_materials(self) -> None:
        """Populate material combo from ontology individuals."""
        try:
            instances = self.ontology_manager.domain_queries.get_instances_of_class(
                MATERIAL_URI, include_subclasses=True,
            )
            self._materials = instances
            self._material_combo.blockSignals(True)
            self._material_combo.clear()
            self._material_combo.addItem("— Select Material —", None)
            for inst in instances:
                label = inst.get("label") or inst.get("name") or inst["uri"].split("#")[-1]
                self._material_combo.addItem(label, inst["uri"])
            self._material_combo.blockSignals(False)

            # Restore from state if returning via Back
            if self.state.material_uri:
                for i in range(self._material_combo.count()):
                    if self._material_combo.itemData(i) == self.state.material_uri:
                        self._material_combo.setCurrentIndex(i)
                        break
        except Exception as e:
            logger.error(f"Failed to load materials: {e}")
            self.set_status(f"Error loading materials: {e}", is_error=True)

    # ==================== EVENT HANDLERS ====================

    def _on_material_changed(self, index: int) -> None:
        """Handle material selection change — populate filters and bounds."""
        uri = self._material_combo.currentData()
        if uri is None:
            self._load_btn.setEnabled(False)
            self._mfg_method_list.clear()
            self._clear_bounds()
            return

        self.state.material_uri = uri
        self.state.material_name = self._material_combo.currentText()
        self._load_btn.setEnabled(True)
        self._populate_manufacturing_methods(uri)
        self._update_bounds_display(uri)

    # ==================== BATCH / MANUFACTURING QUERIES ====================

    def _query_batches_for_material(self, material_uri: str) -> List[Dict[str, Any]]:
        """Query SpecimenBatchID individuals for a material.

        Returns list of dicts: {uri, label, methods: [{uri, label}]}
        """
        if material_uri in self._batch_cache:
            return self._batch_cache[material_uri]

        query = f"""
        SELECT ?batch ?batchLabel ?method ?methodLabel WHERE {{
            ?batch a dyn:SpecimenBatchID .
            ?batch dyn:hasMaterial <{material_uri}> .
            ?batch dyn:hasManufacturingMethod ?method .
            OPTIONAL {{ ?batch rdfs:label ?batchLabel }}
            OPTIONAL {{ ?method rdfs:label ?methodLabel }}
        }}
        ORDER BY ?batchLabel ?methodLabel
        """
        try:
            rows = self.ontology_manager.sparql_executor.execute_query(query)
        except Exception as e:
            logger.error(f"Failed to query batches: {e}")
            self._batch_cache[material_uri] = []
            return []

        # Group by batch URI
        batches_map: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            b_uri = str(row["batch"])
            if b_uri not in batches_map:
                b_label = str(row.get("batchLabel") or b_uri.split("#")[-1])
                batches_map[b_uri] = {"uri": b_uri, "label": b_label, "methods": []}
            m_uri = str(row["method"])
            m_label = str(row.get("methodLabel") or m_uri.split("#")[-1])
            # Avoid duplicate methods on the same batch
            if not any(m["uri"] == m_uri for m in batches_map[b_uri]["methods"]):
                batches_map[b_uri]["methods"].append({"uri": m_uri, "label": m_label})

        result = list(batches_map.values())
        self._batch_cache[material_uri] = result
        return result

    def _populate_manufacturing_methods(self, material_uri: str) -> None:
        """Populate the manufacturing method checklist from batches of a material."""
        self._mfg_method_list.clear()

        batches = self._query_batches_for_material(material_uri)

        # Collect unique methods across all batches
        seen: Dict[str, str] = {}  # uri -> label
        for batch in batches:
            for method in batch["methods"]:
                if method["uri"] not in seen:
                    seen[method["uri"]] = method["label"]

        if not seen:
            item = QListWidgetItem("No manufacturing methods found")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self._mfg_method_list.addItem(item)
            return

        for uri, label in sorted(seen.items(), key=lambda x: x[1]):
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, uri)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self._mfg_method_list.addItem(item)

    def _get_selected_method_uris(self) -> List[str]:
        """Return URIs of checked manufacturing methods (empty = no filter)."""
        selected = []
        for i in range(self._mfg_method_list.count()):
            item = self._mfg_method_list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                uri = item.data(Qt.ItemDataRole.UserRole)
                if uri:
                    selected.append(uri)
        return selected

    def _resolve_batch_uris_for_methods(
        self, material_uri: str, method_uris: List[str]
    ) -> Optional[List[str]]:
        """Find batch URIs whose manufacturing methods include ANY of the selected methods.

        Returns None if no methods are selected (meaning "all batches").
        """
        if not method_uris:
            return None

        batches = self._query_batches_for_material(material_uri)
        method_set = set(method_uris)
        matching = []
        for batch in batches:
            batch_methods = {m["uri"] for m in batch["methods"]}
            if batch_methods & method_set:
                matching.append(batch["uri"])
        return matching or None

    # ==================== JC BOUNDS ====================

    def _update_bounds_display(self, material_uri: str) -> None:
        """Update the JC bounds table from the ontology."""
        try:
            from dynamat.ontology.query.calibration_experiment_loader import (
                CalibrationExperimentLoader,
            )
            loader = CalibrationExperimentLoader(self.ontology_manager)
            bounds = loader._resolve_jc_bounds(material_uri)
            if bounds:
                param_names = ["A", "B", "n", "C", "m"]
                for row, name in enumerate(param_names):
                    lo, hi = getattr(bounds, name)
                    self._bounds_table.setItem(row, 1, QTableWidgetItem(f"{lo:.4g}"))
                    self._bounds_table.setItem(row, 2, QTableWidgetItem(f"{hi:.4g}"))
                self.set_status(f"Bounds loaded (Level {bounds.level})")
            else:
                self._clear_bounds()
                self.set_status("No bounds found for this material", is_error=True)
        except Exception as e:
            logger.warning(f"Could not resolve bounds: {e}")
            self._clear_bounds()

    def _clear_bounds(self) -> None:
        if not self._bounds_table:
            return
        for row in range(5):
            self._bounds_table.setItem(row, 1, QTableWidgetItem("—"))
            self._bounds_table.setItem(row, 2, QTableWidgetItem("—"))

    # ==================== DATA LOADING ====================

    def _on_load_data(self) -> None:
        """Start loading calibration data in a background thread."""
        material_uri = self._material_combo.currentData()
        if not material_uri:
            return

        # Resolve batch filter from selected manufacturing methods
        selected_methods = self._get_selected_method_uris()
        batch_uris = self._resolve_batch_uris_for_methods(material_uri, selected_methods)

        # Quality gate criteria
        qm_criteria = self._metric_gate.get_criteria() or None
        qa_criteria = self._assessment_gate.get_criteria() or None

        self._load_btn.setEnabled(False)
        self.show_progress(indeterminate=True)
        self.set_status("Loading data...")

        self._worker = DataLoaderWorker(
            self.ontology_manager,
            material_uri,
            quality_measurement_criteria=qm_criteria,
            quality_assessment_criteria=qa_criteria,
            batch_uris=batch_uris,
            parent=self,
        )
        self._worker.finished_ok.connect(self._on_data_loaded)
        self._worker.finished_error.connect(self._on_data_error)
        self._worker.status.connect(lambda msg: self.set_status(msg))
        self._worker.start()

    def _on_data_loaded(self, dataset) -> None:
        """Handle successful data loading."""
        self.hide_progress()
        self._load_btn.setEnabled(True)
        self.state.dataset = dataset

        # Populate manifest table
        self._manifest_table.setRowCount(0)
        for entry in dataset.manifest:
            row = self._manifest_table.rowCount()
            self._manifest_table.insertRow(row)
            self._manifest_table.setItem(row, 0, QTableWidgetItem(entry.test_id))
            self._manifest_table.setItem(row, 1, QTableWidgetItem(entry.specimen_id))
            rate_str = f"{entry.strain_rate_mean:.0f}" if entry.strain_rate_mean else "—"
            self._manifest_table.setItem(row, 2, QTableWidgetItem(rate_str))
            fbc_val = (entry.dqv_metrics or {}).get(f"{DYN_NS}Metric_FBC_Plateau")
            fbc_str = f"{fbc_val:.3f}" if fbc_val is not None else "—"
            self._manifest_table.setItem(row, 3, QTableWidgetItem(fbc_str))
            included_item = QTableWidgetItem("Yes" if entry.included else "No")
            if not entry.included:
                included_item.setForeground(Qt.GlobalColor.red)
            self._manifest_table.setItem(row, 4, included_item)
            self._manifest_table.setItem(row, 5, QTableWidgetItem(entry.exclusion_reason or ""))

        self._manifest_table.resizeColumnsToContents()

        n_included = len(dataset.tests)
        n_total = len(dataset.manifest)
        self._summary_label.setText(
            f"{n_included} tests included, {n_total - n_included} excluded "
            f"({n_total} total)"
        )
        self._summary_label.setStyleSheet("color: green;" if n_included > 0 else "color: red;")

        # Plot stress-strain overlay
        self._plot_stress_strain(dataset)
        self.set_status(f"Loaded {n_included} tests for {self.state.material_name}")

    def _on_data_error(self, error_msg: str) -> None:
        """Handle data loading error."""
        self.hide_progress()
        self._load_btn.setEnabled(True)
        self.show_error("Data Loading Error", "Failed to load calibration data.", error_msg)

    def _plot_stress_strain(self, dataset) -> None:
        """Plot stress-strain curves for all included tests."""
        if not self._plot:
            return

        self._plot.clear()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

        for i, test in enumerate(dataset.tests):
            color = colors[i % len(colors)]
            self._plot.add_trace(
                test.strain, test.stress,
                label=test.test_id,
                color=color,
            )

        self._plot.set_xlabel("True Strain")
        self._plot.set_ylabel("True Stress (MPa)")
        self._plot.enable_grid()
        self._plot.refresh()

    # ==================== VALIDATION ====================

    def validatePage(self) -> bool:
        """Require dataset loaded before advancing."""
        if not self.state.has_dataset():
            self.show_warning("No Data", "Please load experiment data before continuing.")
            return False

        if len(self.state.dataset.tests) == 0:
            self.show_warning(
                "No Tests",
                "No tests passed quality gates. Adjust thresholds and reload.",
            )
            return False

        return True

    def _clear_display(self) -> None:
        """Reset display widgets."""
        if self._manifest_table:
            self._manifest_table.setRowCount(0)
        if self._summary_label:
            self._summary_label.setText("No data loaded")
            self._summary_label.setStyleSheet("color: gray;")
        if self._plot:
            self._plot.clear()
