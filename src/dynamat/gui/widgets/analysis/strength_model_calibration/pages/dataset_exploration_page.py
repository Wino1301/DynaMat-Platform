"""Dataset Exploration Page — Load calibration data, preview, summarise.

Page 2 of the JC-PINN Calibration Wizard.  Consumes the filter +
gate state populated by :class:`DQVSetupPage`, calls the data-loader
worker, and renders the loaded :class:`CalibrationDataset` as a
manifest table + stress-strain overlay.  Going Back to Page 1
preserves all gate / filter selections; clicking Load Data re-runs
the loader with whatever Page 1 currently holds.

Reads from :class:`CalibrationState`:

- ``material_uri``
- ``quality_measurement_criteria``
- ``quality_assessment_criteria``
- ``batch_uris``

Writes:

- ``dataset`` (set by the worker on success)
"""

import logging
from typing import Optional

from PyQt6.QtWidgets import (
    QVBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem,
    QAbstractItemView,
)
from PyQt6.QtCore import Qt

from ....base.base_wizard_page import BaseWizardPage
from ..constants import DYN_NS
from ..workers.data_loader_worker import DataLoaderWorker

logger = logging.getLogger(__name__)


class DatasetExplorationPage(BaseWizardPage):
    """Loads the calibration dataset and previews it.

    The gates and filter come from :class:`DQVSetupPage` via state;
    the user iterates by clicking Back + adjusting gates, then
    returning here and clicking Load Data again.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Dataset Exploration")
        self.setSubTitle(
            "Load the calibration tests under the gates from the previous "
            "page, then review which tests are included or excluded."
        )

        self._load_btn: Optional[QPushButton] = None
        self._manifest_table: Optional[QTableWidget] = None
        self._summary_label: Optional[QLabel] = None
        self._gate_summary_label: Optional[QLabel] = None
        self._plot = None
        self._worker: Optional[DataLoaderWorker] = None

    # ==================== UI ====================

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        # Gate summary header (read-only echo of Page 1's settings so
        # the user can see what's about to be applied before clicking Load)
        self._gate_summary_label = QLabel("No gates configured yet")
        self._gate_summary_label.setStyleSheet("color: gray; font-style: italic;")
        self._gate_summary_label.setWordWrap(True)
        layout.addWidget(self._gate_summary_label)

        # Load button
        self._load_btn = QPushButton("Load Data")
        self._load_btn.setToolTip("Load tests matching the gates from the previous page.")
        self._load_btn.clicked.connect(self._on_load_data)
        layout.addWidget(self._load_btn)

        # Test manifest
        table_group = self._create_group_box("Discovered Tests")
        tg = QVBoxLayout(table_group)

        self._manifest_table = QTableWidget(0, 6)
        self._manifest_table.setHorizontalHeaderLabels([
            "Test ID", "Specimen", "Strain Rate", "FBC", "Included", "Reason",
        ])
        self._manifest_table.horizontalHeader().setStretchLastSection(True)
        self._manifest_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._manifest_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tg.addWidget(self._manifest_table)

        self._summary_label = QLabel("No data loaded")
        self._summary_label.setStyleSheet("color: gray;")
        tg.addWidget(self._summary_label)
        layout.addWidget(table_group)

        # Stress-strain preview
        plot_group = self._create_group_box("Stress-Strain Preview")
        pg = QVBoxLayout(plot_group)
        self._plot = self._create_plot(layout=pg, label="Stress-Strain")
        layout.addWidget(plot_group)

        self._add_status_area()

    # ==================== INITIALIZATION ====================

    def initializePage(self) -> None:
        super().initializePage()
        self._refresh_gate_summary()
        # If the dataset was loaded previously and the user just clicked
        # Back+Next without changing anything on Page 1, the manifest is
        # still valid — render it.
        if self.state.has_dataset():
            self._render_dataset(self.state.dataset)

    def _refresh_gate_summary(self) -> None:
        """Update the gate-summary header from the state Page 1 just populated."""
        if not self.state.material_uri:
            self._gate_summary_label.setText("No material selected.")
            self._load_btn.setEnabled(False)
            return

        self._load_btn.setEnabled(True)
        n_qm = len(self.state.quality_measurement_criteria or {})
        n_qa = len(self.state.quality_assessment_criteria or {})
        n_methods = len(self.state.selected_method_uris or [])

        bits = [f"Material: {self.state.material_name or self.state.material_uri}"]
        if n_methods:
            bits.append(f"{n_methods} manufacturing method(s)")
        if n_qm:
            bits.append(f"{n_qm} metric gate(s)")
        if n_qa:
            bits.append(f"{n_qa} assessment gate(s)")
        self._gate_summary_label.setText("  •  ".join(bits))

    # ==================== DATA LOADING ====================

    def _on_load_data(self) -> None:
        """Kick off the background loader using Page 1's gate configuration."""
        if not self.state.material_uri:
            self.show_warning(
                "No Material",
                "Go back to the DQV Setup page and select a material.",
            )
            return

        self._load_btn.setEnabled(False)
        self.show_progress(indeterminate=True)
        self.set_status("Loading data...")

        self._worker = DataLoaderWorker(
            self.ontology_manager,
            self.state.material_uri,
            quality_measurement_criteria=self.state.quality_measurement_criteria,
            quality_assessment_criteria=self.state.quality_assessment_criteria,
            batch_uris=self.state.batch_uris,
            parent=self,
        )
        self._worker.finished_ok.connect(self._on_data_loaded)
        self._worker.finished_error.connect(self._on_data_error)
        self._worker.status.connect(lambda msg: self.set_status(msg))
        self._worker.start()

    def _on_data_loaded(self, dataset) -> None:
        """Loader succeeded — stash + render."""
        self.hide_progress()
        self._load_btn.setEnabled(True)
        self.state.dataset = dataset
        self._render_dataset(dataset)

        n_included = len(dataset.tests)
        n_total = len(dataset.manifest)
        self.set_status(
            f"Loaded {n_included} tests for {self.state.material_name}"
        )

    def _on_data_error(self, error_msg: str) -> None:
        """Loader failed — surface error + leave manifest/plot intact."""
        self.hide_progress()
        self._load_btn.setEnabled(True)
        self.show_error("Data Loading Error", "Failed to load calibration data.", error_msg)

    # ==================== RENDER ====================

    def _render_dataset(self, dataset) -> None:
        """Populate the manifest table + stress-strain preview from a dataset."""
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

        self._plot_stress_strain(dataset)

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

    def _clear_display(self) -> None:
        """Reset display when the wizard restarts."""
        if self._manifest_table:
            self._manifest_table.setRowCount(0)
        if self._summary_label:
            self._summary_label.setText("No data loaded")
            self._summary_label.setStyleSheet("color: gray;")
        if self._plot:
            self._plot.clear()

    # ==================== VALIDATION ====================

    def validatePage(self) -> bool:
        """Require dataset loaded + at least one included test before advancing."""
        if not self.state.has_dataset():
            self.show_warning("No Data", "Please load experiment data before continuing.")
            return False

        if len(self.state.dataset.tests) == 0:
            self.show_warning(
                "No Tests",
                "No tests passed quality gates. Go back to DQV Setup and "
                "adjust thresholds, then reload.",
            )
            return False

        return True
