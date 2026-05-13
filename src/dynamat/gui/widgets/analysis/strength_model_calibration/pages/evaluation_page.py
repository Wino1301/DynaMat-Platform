"""Evaluation Page — Parameter card, assessment metrics, visualizations, export.

Page 4 (final) of the JC-PINN Calibration Wizard. Displays fitted JC
parameters, quality metrics, and visualization tabs. Exports results
through the shared :mod:`dynamat.models.calibration_io` writers.

Renamed from ``results_page.py`` in the 4-page split (Commit A of the
strength-model calibration refactor); the bespoke TTL emission in
:meth:`EvaluationPage._on_save_card` is replaced by a unified-writer
call in the next commit (Commit B — export rewrite).
"""

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QGroupBox, QGridLayout, QTableWidget, QTableWidgetItem,
    QTabWidget, QWidget, QHeaderView, QAbstractItemView,
    QFileDialog,
)
from PyQt6.QtCore import Qt

from ....base.base_wizard_page import BaseWizardPage
from ...shared.components import SignalSpec, multi_signal_specs
from ..constants import DYN_NS

logger = logging.getLogger(__name__)

JC_PARAM_NAMES = ["A", "B", "n", "C", "m"]
JC_PARAM_UNITS = ["MPa", "MPa", "—", "—", "—"]


class EvaluationPage(BaseWizardPage):
    """Model evaluation + export page.

    Features:
    - JC parameter card (values, SE, sigmoid, identifiability)
    - Per-test assessment table (RMSE, CCC, adequacy)
    - Visualization tabs: stress-strain, surfaces, residuals, convergence, ensemble
    - Export button for TTL + JSON output (bespoke today; rewritten in Commit B)
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Evaluation")
        self.setSubTitle("Review fitted parameters, quality metrics, and save results.")

        self._param_table: Optional[QTableWidget] = None
        self._ident_label: Optional[QLabel] = None
        self._summary_labels: Dict[str, QLabel] = {}
        self._assessment_table: Optional[QTableWidget] = None
        self._viz_tabs: Optional[QTabWidget] = None
        self._plots: Dict[str, Any] = {}
        self._save_btn: Optional[QPushButton] = None

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        # ── Parameter Card ──
        param_group = self._create_group_box("JC Parameter Card")
        param_layout = QVBoxLayout(param_group)
        self._build_param_card(param_layout)
        layout.addWidget(param_group)

        # ── Assessment Summary ──
        summary_group = self._create_group_box("Assessment Summary")
        summary_layout = QGridLayout(summary_group)
        self._build_summary(summary_layout)
        layout.addWidget(summary_group)

        # ── Per-test Assessment Table ──
        table_group = self._create_group_box("Per-Test Metrics")
        table_layout = QVBoxLayout(table_group)
        self._build_assessment_table(table_layout)
        layout.addWidget(table_group)

        # ── Visualization Tabs ──
        self._viz_tabs = QTabWidget()
        self._build_viz_tabs()
        layout.addWidget(self._viz_tabs, stretch=1)

        # ── Export Button ──
        export_layout = QHBoxLayout()
        export_layout.addStretch()
        self._save_btn = QPushButton("Save Parameter Card")
        self._save_btn.clicked.connect(self._on_save_card)
        export_layout.addWidget(self._save_btn)
        layout.addLayout(export_layout)

        self._add_status_area()

    def _build_param_card(self, layout: QVBoxLayout) -> None:
        """Build parameter card table."""
        self._param_table = QTableWidget(5, 4)
        self._param_table.setHorizontalHeaderLabels(["Parameter", "Value", "± SE", "Sigmoid"])
        self._param_table.horizontalHeader().setStretchLastSection(True)
        self._param_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._param_table.setMaximumHeight(180)

        for row, (name, unit) in enumerate(zip(JC_PARAM_NAMES, JC_PARAM_UNITS)):
            label = f"{name} ({unit})" if unit != "—" else name
            self._param_table.setItem(row, 0, QTableWidgetItem(label))
            self._param_table.setItem(row, 1, QTableWidgetItem("—"))
            self._param_table.setItem(row, 2, QTableWidgetItem("—"))
            self._param_table.setItem(row, 3, QTableWidgetItem("—"))

        layout.addWidget(self._param_table)

        self._ident_label = QLabel("")
        layout.addWidget(self._ident_label)

    def _build_summary(self, layout: QGridLayout) -> None:
        """Build summary metrics grid."""
        metrics = [
            ("RMSE (median)", "rmse"),
            ("CCC (median)", "ccc"),
            ("Adequacy Ratio", "adequacy"),
        ]
        for col, (label, key) in enumerate(metrics):
            layout.addWidget(QLabel(f"{label}:"), 0, col * 2)
            value_label = QLabel("—")
            value_label.setStyleSheet("font-weight: bold;")
            self._summary_labels[key] = value_label
            layout.addWidget(value_label, 0, col * 2 + 1)

    def _build_assessment_table(self, layout: QVBoxLayout) -> None:
        """Build per-test assessment table."""
        cols = ["Test ID", "RMSE", "NRMSE", "CCC", "Mean Bias", "rho_e", "Adequacy"]
        self._assessment_table = QTableWidget(0, len(cols))
        self._assessment_table.setHorizontalHeaderLabels(cols)
        self._assessment_table.horizontalHeader().setStretchLastSection(True)
        self._assessment_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._assessment_table.setSortingEnabled(True)
        self._assessment_table.setMaximumHeight(200)
        layout.addWidget(self._assessment_table)

    def _build_viz_tabs(self) -> None:
        """Build visualization tabs."""
        # Tab 1: Stress-strain
        self._plots["stress_strain"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Stress-Strain",
        )

        # Tab 2: Surfaces (heatmap)
        self._plots["surfaces"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Surfaces",
        )

        # Tab 3: Residuals
        self._plots["residuals"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Residuals",
        )

        # Tab 4: Convergence (loss curves)
        self._plots["convergence"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Convergence",
        )

    # ==================== POPULATE FROM STATE ====================

    def _on_page_ready(self) -> None:
        """Populate all displays from training results."""
        if not self.state.has_training_result():
            return

        self._populate_param_card()
        self._populate_assessment()
        self._plot_convergence()
        self._plot_stress_strain()

    def _populate_param_card(self) -> None:
        """Fill parameter card table."""
        jc = self.state.get_jc_params()
        if not jc:
            return

        se = self.state.get_standard_errors() or {}
        sigmoid = {}
        result = self.state.training_result
        if hasattr(result, 'sigmoid_values'):
            sigmoid = result.sigmoid_values or {}

        for row, name in enumerate(JC_PARAM_NAMES):
            val = jc.get(name, 0.0)
            self._param_table.setItem(row, 1, QTableWidgetItem(f"{val:.4g}"))

            se_val = se.get(name)
            se_text = f"± {se_val:.4g}" if se_val is not None else "—"
            self._param_table.setItem(row, 2, QTableWidgetItem(se_text))

            sig_val = sigmoid.get(name)
            sig_text = f"{sig_val:.3f}" if sig_val is not None else "—"
            self._param_table.setItem(row, 3, QTableWidgetItem(sig_text))

        self._param_table.resizeColumnsToContents()

        # Identifiability flag
        unc = self.state.uncertainty or {}
        flag = unc.get("identifiability_flag_m", "")
        if flag:
            color = "#2e7d32" if flag == "identified" else "#c62828"
            self._ident_label.setText(f"Thermal softening (m): {flag}")
            self._ident_label.setStyleSheet(f"color: {color}; font-weight: bold;")

        # Ensemble IQR
        if self.state.is_ensemble() and hasattr(result, 'param_iqr'):
            # Add IQR column for ensemble
            self._param_table.setColumnCount(5)
            self._param_table.setHorizontalHeaderLabels(
                ["Parameter", "Median", "± SE", "Sigmoid", "IQR"]
            )
            for row, name in enumerate(JC_PARAM_NAMES):
                iqr_val = result.param_iqr.get(name, 0.0)
                self._param_table.setItem(row, 4, QTableWidgetItem(f"{iqr_val:.4g}"))

    def _populate_assessment(self) -> None:
        """Fill assessment tables from state."""
        assessment = self.state.assessment
        if not assessment:
            return

        per_test = assessment.get("per_test", [])
        summary = assessment.get("summary", {})

        # Summary labels
        self._summary_labels["rmse"].setText(
            f"{summary.get('RMSE_median', 0):.2f} ± {summary.get('RMSE_iqr', 0):.2f}"
        )
        self._summary_labels["ccc"].setText(
            f"{summary.get('CCC_median', 0):.4f}"
        )
        self._summary_labels["adequacy"].setText(
            f"{summary.get('adequacy_ratio_median', 0):.3f}"
        )

        # Per-test table
        self._assessment_table.setRowCount(0)
        for test_metrics in per_test:
            row = self._assessment_table.rowCount()
            self._assessment_table.insertRow(row)
            self._assessment_table.setItem(row, 0, QTableWidgetItem(test_metrics.get("test_id", "")))
            self._assessment_table.setItem(row, 1, QTableWidgetItem(f"{test_metrics.get('RMSE', 0):.2f}"))
            self._assessment_table.setItem(row, 2, QTableWidgetItem(f"{test_metrics.get('NRMSE', 0):.4f}"))
            self._assessment_table.setItem(row, 3, QTableWidgetItem(f"{test_metrics.get('CCC', 0):.4f}"))
            self._assessment_table.setItem(row, 4, QTableWidgetItem(f"{test_metrics.get('mean_bias', 0):.2f}"))
            self._assessment_table.setItem(row, 5, QTableWidgetItem(f"{test_metrics.get('rho_e', 0):.3f}"))
            self._assessment_table.setItem(row, 6, QTableWidgetItem(f"{test_metrics.get('adequacy_ratio', 0):.3f}"))

        self._assessment_table.resizeColumnsToContents()

    # ==================== VISUALIZATION ====================

    def _plot_convergence(self) -> None:
        """Plot loss curves from epoch_metrics.csv."""
        plot = self._plots.get("convergence")
        if not plot or not self.state.output_dir:
            return

        plot.clear()

        # Find the CSV — single seed or ensemble median
        csv_path = self.state.output_dir / "logs" / "epoch_metrics.csv"
        if not csv_path.exists():
            # Try ensemble median seed directory
            result = self.state.training_result
            if hasattr(result, 'median_seed_index') and hasattr(result, 'seed_results'):
                median_sr = result.seed_results[result.median_seed_index]
                csv_path = median_sr.output_dir / "logs" / "epoch_metrics.csv"

        if not csv_path.exists():
            return

        try:
            import numpy as np
            epochs, l_data, l_phys, l_total = [], [], [], []
            with open(csv_path, "r", newline="") as f:
                for row in csv.DictReader(f):
                    epochs.append(int(row["epoch"]))
                    l_data.append(float(row["L_data_raw"]))
                    l_phys.append(float(row["L_phys_raw"]))
                    l_total.append(float(row["L_total"]))

            epochs_arr = np.asarray(epochs)
            signals = [
                SignalSpec(label="L_data", y=np.asarray(l_data), color="#1f77b4"),
                SignalSpec(label="L_phys", y=np.asarray(l_phys), color="#ff7f0e"),
                SignalSpec(label="L_total", y=np.asarray(l_total), color="#2ca02c"),
            ]
            plot.plot_traces(multi_signal_specs(signals, default_x=epochs_arr))
            # Epoch / Loss are not ontology series — set the labels
            # explicitly after plot_traces.
            plot.set_xlabel("Epoch")
            plot.set_ylabel("Loss")
            plot.refresh()
        except Exception as e:
            logger.warning(f"Failed to plot convergence: {e}")

    def _plot_stress_strain(self) -> None:
        """Plot stress-strain: observed vs NN vs JC per test."""
        plot = self._plots.get("stress_strain")
        if not plot or not self.state.output_dir:
            return

        plot.clear()

        # Try to read trajectory predictions
        traj_path = self.state.output_dir / "surfaces" / "trajectory_predictions.csv"
        if not traj_path.exists():
            # Ensemble: try median seed
            result = self.state.training_result
            if hasattr(result, 'median_seed_index') and hasattr(result, 'seed_results'):
                median_sr = result.seed_results[result.median_seed_index]
                traj_path = median_sr.output_dir / "surfaces" / "trajectory_predictions.csv"

        import numpy as np

        if not traj_path.exists():
            # Fallback: plot raw data from dataset
            signals: list[SignalSpec] = []
            if self.state.dataset:
                colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
                for i, test in enumerate(self.state.dataset.tests):
                    signals.append(SignalSpec(
                        label=test.test_id,
                        x=np.asarray(test.strain), y=np.asarray(test.stress),
                        color=colors[i % len(colors)],
                    ))
            plot.plot_traces(multi_signal_specs(signals))
            # True Strain / True Stress (MPa) are not yet ontology
            # series in the calibration pathway — labels set manually.
            plot.set_xlabel("True Strain")
            plot.set_ylabel("True Stress (MPa)")
            plot.refresh()
            return

        try:
            # Parse trajectory CSV — grouped by test_id
            tests_data: Dict[str, Dict[str, list]] = {}
            with open(traj_path, "r", newline="") as f:
                for row in csv.DictReader(f):
                    tid = row.get("test_id", "unknown")
                    if tid not in tests_data:
                        tests_data[tid] = {
                            "strain": [], "sigma_obs": [], "sigma_nn": [], "sigma_jc": [],
                        }
                    tests_data[tid]["strain"].append(float(row["strain"]))
                    tests_data[tid]["sigma_obs"].append(float(row["sigma_obs"]))
                    tests_data[tid]["sigma_nn"].append(float(row["sigma_nn"]))
                    tests_data[tid]["sigma_jc"].append(float(row["sigma_jc"]))

            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
            signals = []
            for i, (tid, data) in enumerate(tests_data.items()):
                color = colors[i % len(colors)]
                strain = np.asarray(data["strain"])
                signals.append(SignalSpec(
                    label=f"{tid} (obs)", x=strain,
                    y=np.asarray(data["sigma_obs"]), color=color, linestyle="-",
                ))
                signals.append(SignalSpec(
                    label=f"{tid} (NN)", x=strain,
                    y=np.asarray(data["sigma_nn"]), color=color, linestyle="--",
                ))
                signals.append(SignalSpec(
                    label=f"{tid} (JC)", x=strain,
                    y=np.asarray(data["sigma_jc"]), color=color, linestyle=":",
                ))

            plot.plot_traces(multi_signal_specs(signals))
            plot.set_xlabel("True Strain")
            plot.set_ylabel("True Stress (MPa)")
            plot.refresh()
        except Exception as e:
            logger.warning(f"Failed to plot stress-strain: {e}")

    # ==================== EXPORT ====================

    def _on_save_card(self) -> None:
        """Export parameter card as TTL."""
        if not self.state.has_training_result():
            self.show_warning("No Results", "No training results to save.")
            return

        dir_path = QFileDialog.getExistingDirectory(
            self, "Select output directory for TTL files",
        )
        if not dir_path:
            return

        try:
            from dynamat.models.calibration_io.ttl_writer import CalibrationTTLWriter
            writer = CalibrationTTLWriter(self.ontology_manager)

            output_path = Path(dir_path)
            material_name = self.state.material_name or "unknown"

            # Build writer data from state
            jc = self.state.get_jc_params() or {}
            se = self.state.get_standard_errors() or {}
            unc = self.state.uncertainty or {}

            activity_data = {
                "activity_id": f"CALIB_{material_name}",
                "method": "PINN",
                "seed": jc.get("seed", 42),
                "material_uri": self.state.material_uri,
                "test_uris": [t.test_uri for t in self.state.dataset.tests],
                "card_uri": f"{DYN_NS}PARAM_{material_name}",
                "timestamp": "",
                "config": {},
                "training_config": self.state.training_config,
            }

            card_data = {
                "card_id": f"PARAM_{material_name}",
                "material_uri": self.state.material_uri,
                "seed": jc.get("seed", 42),
                "is_active": True,
                "jc_params": jc,
                "standard_errors": se,
                "identifiability_flag_m": unc.get("identifiability_flag_m", ""),
                "activity_uri": f"{DYN_NS}CALIB_{material_name}",
                "applicability": [],
                "dqv_metrics": [],
            }

            writer.write_activity(activity_data, output_path / "calibration_activity.ttl")
            writer.write_parameter_card(card_data, output_path / "parameter_card.ttl")

            self.state.exported_file_path = output_path
            self.set_status(f"Saved to {output_path}")

        except Exception as e:
            self.show_error("Export Error", f"Failed to save: {e}")

    # ==================== VALIDATION ====================

    def validatePage(self) -> bool:
        """Final page — always allow Finish."""
        return True

    def _clear_display(self) -> None:
        """Reset all displays."""
        if self._param_table:
            for row in range(5):
                for col in range(1, self._param_table.columnCount()):
                    self._param_table.setItem(row, col, QTableWidgetItem("—"))
        if self._ident_label:
            self._ident_label.setText("")
        for label in self._summary_labels.values():
            label.setText("—")
        if self._assessment_table:
            self._assessment_table.setRowCount(0)
        for plot in self._plots.values():
            if plot:
                plot.clear()
