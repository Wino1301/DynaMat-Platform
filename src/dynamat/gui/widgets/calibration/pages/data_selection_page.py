"""Data Selection Page — Material, quality gates, test discovery, visualization.

Page 1 of the JC-PINN Calibration Wizard. Lets the user select a material,
configure CalibrationConfig thresholds, load experiment data via
CalibrationExperimentLoader, and preview stress-strain curves.
"""

import logging
from typing import Any, Dict, List, Optional

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QPushButton,
    QTableWidget, QTableWidgetItem, QHeaderView, QWidget,
    QScrollArea, QAbstractItemView,
)
from PyQt6.QtCore import Qt

from ...base.base_wizard_page import BaseWizardPage
from ....builders.customizable_form_builder import CustomizableFormBuilder
from ..constants import (
    DYN_NS, CALIBRATION_CONFIG_URI, MATERIAL_URI,
)
from ..workers.data_loader_worker import DataLoaderWorker

logger = logging.getLogger(__name__)


class DataSelectionPage(BaseWizardPage):
    """Data selection and visualization page.

    Features:
    - Material selector (ComboBox from ontology individuals)
    - CalibrationConfig form (auto-generated, 3 groups)
    - JC bounds display (read-only table)
    - Test manifest table + stress-strain overlay plot
    """

    _state_form_field = "calibration_config_form_data"

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Data Selection")
        self.setSubTitle("Select material, configure quality gates, and load experiment data.")

        self.form_builder: Optional[CustomizableFormBuilder] = None
        self._form_widget: Optional[QWidget] = None
        self._material_combo: Optional[QComboBox] = None
        self._bounds_table: Optional[QTableWidget] = None
        self._manifest_table: Optional[QTableWidget] = None
        self._summary_label: Optional[QLabel] = None
        self._load_btn: Optional[QPushButton] = None
        self._plot = None
        self._worker: Optional[DataLoaderWorker] = None
        self._materials: List[Dict[str, Any]] = []

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        splitter, left_layout, right_layout = self._create_splitter_layout([380, 620])
        layout.addWidget(splitter)

        # ── Left panel ──
        self._build_left_panel(left_layout)

        # ── Right panel ──
        self._build_right_panel(right_layout)

        self._add_status_area()

    def _build_left_panel(self, layout: QVBoxLayout) -> None:
        """Build material selector, config form, bounds table, load button."""
        # Wrap in scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(0, 0, 4, 0)

        # Material selector
        mat_group = self._create_group_box("Material")
        mat_layout = QVBoxLayout(mat_group)
        self._material_combo = QComboBox()
        self._material_combo.currentIndexChanged.connect(self._on_material_changed)
        mat_layout.addWidget(self._material_combo)
        scroll_layout.addWidget(mat_group)

        # CalibrationConfig form (auto-generated from ontology)
        self.form_builder = CustomizableFormBuilder(self.ontology_manager)
        try:
            self._form_widget = self.form_builder.build_form(
                CALIBRATION_CONFIG_URI,
                parent=self,
                use_scroll_area=False,
            )
            if self._form_widget:
                scroll_layout.addWidget(self._form_widget)
        except Exception as e:
            logger.warning(f"Failed to build CalibrationConfig form: {e}")
            scroll_layout.addWidget(QLabel(f"Config form unavailable: {e}"))

        # JC Bounds display
        bounds_group = self._create_group_box("JC Parameter Bounds")
        bounds_layout = QVBoxLayout(bounds_group)
        self._bounds_table = QTableWidget(5, 3)
        self._bounds_table.setHorizontalHeaderLabels(["Parameter", "Lower", "Upper"])
        self._bounds_table.horizontalHeader().setStretchLastSection(True)
        self._bounds_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._bounds_table.setMaximumHeight(180)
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
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll)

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
        """Handle material selection change."""
        uri = self._material_combo.currentData()
        if uri is None:
            self._load_btn.setEnabled(False)
            self._clear_bounds()
            return

        self.state.material_uri = uri
        self.state.material_name = self._material_combo.currentText()
        self._load_btn.setEnabled(True)
        self._update_bounds_display(uri)

    def _update_bounds_display(self, material_uri: str) -> None:
        """Update the JC bounds table from the ontology."""
        try:
            from dynamat.ontology.query.calibration_experiment_loader import (
                CalibrationExperimentLoader,
            )
            loader = CalibrationExperimentLoader(self.ontology_manager)
            bounds = loader._resolve_bounds(material_uri)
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
        for row in range(5):
            self._bounds_table.setItem(row, 1, QTableWidgetItem("—"))
            self._bounds_table.setItem(row, 2, QTableWidgetItem("—"))

    def _on_load_data(self) -> None:
        """Start loading calibration data in a background thread."""
        material_uri = self._material_combo.currentData()
        if not material_uri:
            return

        # Save current form data before loading
        self._save_params()

        # Build quality criteria from form data
        stress_drop = None
        config_data = self.state.calibration_config_form_data or {}
        drop_val = config_data.get(f"{DYN_NS}hasStressDropFraction")
        if drop_val is not None:
            try:
                stress_drop = float(drop_val)
            except (ValueError, TypeError):
                pass

        self._load_btn.setEnabled(False)
        self.show_progress(indeterminate=True)
        self.set_status("Loading data...")

        self._worker = DataLoaderWorker(
            self.ontology_manager,
            material_uri,
            stress_drop_fraction=stress_drop,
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
            fbc_str = f"{entry.fbc_plateau:.3f}" if entry.fbc_plateau is not None else "—"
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
        self._plot.enable_legend()
        self._plot.enable_grid()
        self._plot.refresh()

    # ==================== VALIDATION ====================

    def validatePage(self) -> bool:
        """Require dataset loaded before advancing."""
        self._save_params()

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
