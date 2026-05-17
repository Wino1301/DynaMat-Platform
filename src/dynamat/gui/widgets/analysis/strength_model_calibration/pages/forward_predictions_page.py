"""Forward Predictions Page — synthetic-rate trajectories + MAT_224 export.

Role
----
Page 10 of the JC-PINN Calibration Wizard.  Mirrors notebook cells
``28`` / ``29`` (Section 8 first half): runs the constitutive ODE
solver at a fixed set of synthetic strain rates spanning the
dataset's rate envelope, plots the three resulting trajectory views
(stress-strain, stress vs time, adiabatic heating), and writes the
MAT_224 tabulation CSVs for LS-DYNA consumption.

Heavy compared to the residual / surface pages — one ODE integration
per rate, ~7 rates typical — so the work is button-gated rather than
auto-triggered on page entry.  The user clicks **Compute
Predictions** once, the three plots populate, the **Export MAT_224**
button unlocks for the CSV write.

Rate range is auto-detected from the dataset's per-test mean rates,
rounded to a configurable ``RATE_STEP`` (default 500/s).  The user
can override the step and the target plastic strain via the form
fields up top before clicking Compute.

Ontology Terms
--------------
None directly read or written.  Inputs are pure in-memory state
(:class:`TrainingResult.network`, :class:`CalibrationDataset`); the
MAT_224 CSV write is a flat numeric export, not an RDF emission.

Related Modules
---------------
- :mod:`.forward_validation_page` — Page 11; the per-test
  counterpart to this page's synthetic-rate view.
- :mod:`dynamat.models.JC_PINN.forward.solver` —
  :func:`constitutive_predict` is the ODE backend.
- :mod:`dynamat.models.JC_PINN.forward.checkpoint` —
  :func:`material_from_dataset` adapts the dataset into
  :class:`MaterialProperties`.
- :mod:`dynamat.gui.widgets.plotting.colormap_legend` —
  :class:`ColormapLegend` strip drives the rate encoding under each
  tab.

Public API
----------
- :class:`ForwardPredictionsPage`
"""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import ColormapLegend, TraceSpec

logger = logging.getLogger(__name__)


class ForwardPredictionsPage(BaseWizardPage):
    """Synthetic-rate forward predictions + MAT_224 export.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.training_result`` for the
        trained network and ``state.dataset`` for the rate envelope +
        material properties.  Ensembles use the median seed's network,
        same fallback as Pages 5 / 6 / 7 / 8 / 9.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _target_strain_input : QDoubleSpinBox
        Target plastic strain — caps each ODE integration via
        ``t_end = TARGET_STRAIN / rate``.
    _rate_step_input : QSpinBox
        Step (/s) used when snapping the floor / ceiling of the
        dataset rate range to the prediction grid.
    _T0_input : QDoubleSpinBox
        Initial absolute temperature handed to the solver.
    _rate_range_label : QLabel
        Read-only echo of the detected rates list after Compute.
    _compute_btn, _export_btn : QPushButton
        Compute predictions / export MAT_224 CSVs.
    _plots : dict[str, BasePlotWidget]
        Three tabs keyed by plot id.
    _legends : dict[str, ColormapLegend]
        Plasma-colormap rate legend under each tab.
    _predictions : dict[int, Any]
        Cached predictions keyed by rate (/s) — populated by Compute,
        consumed by Export.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Forward Predictions")
        self.setSubTitle(
            "Synthetic-rate forward trajectories + MAT_224 tabulation. "
            "Set the target strain and rate step, click Compute, then "
            "Export to write the LS-DYNA-ready CSVs."
        )

        self._target_strain_input: QDoubleSpinBox | None = None
        self._rate_step_input: QSpinBox | None = None
        self._T0_input: QDoubleSpinBox | None = None
        self._rate_range_label: QLabel | None = None
        self._compute_btn: QPushButton | None = None
        self._export_btn: QPushButton | None = None
        self._plots: dict[str, Any] = {}
        self._legends: dict[str, ColormapLegend] = {}
        self._predictions: dict[int, Any] = {}

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left parameter / button pane + right three-tab rate-coded plot pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: parameters + buttons + rate echo ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        param_group = self._create_group_box("Solver Parameters")
        pg = QFormLayout(param_group)
        self._target_strain_input = QDoubleSpinBox()
        self._target_strain_input.setRange(0.05, 5.0)
        self._target_strain_input.setSingleStep(0.05)
        self._target_strain_input.setDecimals(3)
        self._target_strain_input.setValue(0.75)
        pg.addRow("Target strain (ε):", self._target_strain_input)

        self._rate_step_input = QSpinBox()
        self._rate_step_input.setRange(50, 10000)
        self._rate_step_input.setSingleStep(100)
        self._rate_step_input.setValue(500)
        self._rate_step_input.setSuffix(" /s")
        pg.addRow("Rate step:", self._rate_step_input)

        self._T0_input = QDoubleSpinBox()
        self._T0_input.setRange(77.0, 800.0)
        self._T0_input.setSingleStep(1.0)
        self._T0_input.setDecimals(1)
        self._T0_input.setValue(293.0)
        self._T0_input.setSuffix(" K")
        pg.addRow("Initial temperature (T₀):", self._T0_input)
        lp.addWidget(param_group)

        echo_group = self._create_group_box("Detected Rates")
        eg = QVBoxLayout(echo_group)
        self._rate_range_label = QLabel("Click Compute Predictions to populate.")
        self._rate_range_label.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        self._rate_range_label.setWordWrap(True)
        eg.addWidget(self._rate_range_label)
        lp.addWidget(echo_group)

        btn_layout = QHBoxLayout()
        self._compute_btn = QPushButton("Compute Predictions")
        self._compute_btn.setToolTip(
            "Detect the dataset rate range, snap to the configured "
            "step, run constitutive_predict at each rate, then "
            "populate the three plots."
        )
        self._compute_btn.clicked.connect(self._on_compute_predictions)
        btn_layout.addWidget(self._compute_btn)

        self._export_btn = QPushButton("Export MAT_224")
        self._export_btn.setToolTip(
            "Write per-rate load-curve CSVs and one combined "
            "MAT_224 Table 1 CSV under <output_dir>/mat224/.  "
            "Disabled until Compute Predictions has run."
        )
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._on_export_mat224)
        btn_layout.addWidget(self._export_btn)
        btn_layout.addStretch()
        lp.addLayout(btn_layout)
        lp.addStretch()

        splitter.addWidget(left_pane)

        # ── Right pane: three rate-coded tabs + colormap legends ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        tabs = QTabWidget()
        for plot_id, tab_label, x_axis, y_axis in (
            ("stress_strain",   "Stress-Strain",     "Strain",      "Stress (MPa)"),
            ("stress_time",     "Stress vs Time",    "Time (μs)",   "Stress (MPa)"),
            ("adiabatic",       "Adiabatic Heating", "Strain",      "T*"),
        ):
            tab = QWidget()
            tl = QVBoxLayout(tab)
            tl.setContentsMargins(2, 2, 2, 2)
            self._plots[plot_id] = self._create_plot(layout=tl, label=tab_label)
            legend = ColormapLegend(
                cmap_name="plasma",
                quantity_label="Strain rate (/s)",
                value_format="{:.0f}",
                caption=None,
            )
            self._legends[plot_id] = legend
            tl.addWidget(legend)
            tabs.addTab(tab, tab_label)
        rp.addWidget(tabs, stretch=1)

        splitter.addWidget(right_pane)

        # 35 / 65 split — parameters + buttons fit in a narrow strip;
        # the three rate-coded plots benefit from the wider canvas.
        splitter.setStretchFactor(0, 35)
        splitter.setStretchFactor(1, 65)
        splitter.setSizes([390, 710])

        self._add_status_area()

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    def _on_compute_predictions(self) -> None:
        """Detect rate range, run predictions, populate plots.

        Form fields read once at click time so the user can adjust
        target strain / rate step / T₀ between clicks without the
        cached predictions interfering.  Predictions cache on
        ``self._predictions`` for the Export button.
        """
        if not self.state.has_training_result():
            self.show_warning("No Results", "No training results in state yet.")
            return
        if not self.state.dataset or not self.state.dataset.tests:
            self.show_warning("No Dataset", "Dataset not loaded.")
            return

        try:
            import torch
            from dynamat.models.JC_PINN.forward.solver import constitutive_predict
            from dynamat.models.JC_PINN.forward.checkpoint import material_from_dataset
        except ImportError as e:
            self.show_warning(
                "Dependencies Missing",
                f"Could not import PyTorch / JC-PINN modules: {e}",
            )
            return

        network = self._resolve_network()
        if network is None:
            self.show_warning(
                "No Network",
                "Could not resolve a trained network from state.",
            )
            return

        # ── Snap dataset rate range to the step grid ──
        rate_step = int(self._rate_step_input.value())
        target_strain = float(self._target_strain_input.value())
        T0 = float(self._T0_input.value())

        per_test_rates = np.array([
            float(np.mean(np.abs(t.strain_rate[t.w_point > 0])))
            for t in self.state.dataset.tests
            if (t.w_point > 0).any()
        ])
        if per_test_rates.size == 0:
            self.show_warning(
                "No Loading Windows",
                "None of the dataset tests have a positive w_point mask.",
            )
            return

        rate_lo = max(
            math.floor(per_test_rates.min() / rate_step) * rate_step,
            rate_step,
        )
        rate_hi = math.ceil(per_test_rates.max() / rate_step) * rate_step
        rates = list(range(rate_lo, rate_hi + rate_step, rate_step))

        # Match the network's device — training may have left it on
        # CUDA and feeding CPU tensors raises a runtime error.  Same
        # idiom as the aggregate σ-ε plot on Page 4.
        try:
            device_t = next(network.parameters()).device
        except StopIteration:
            device_t = torch.device("cpu")
        device_str = str(device_t)

        material = material_from_dataset(self.state.dataset)
        network.eval()

        self._predictions = {}
        for rate in rates:
            t_end = target_strain / rate
            try:
                pred = constitutive_predict(
                    network=network,
                    strain_rate_profile=float(rate),
                    material=material,
                    t_span=(0.0, t_end),
                    T0=T0,
                    n_eval=1000,
                    device=device_str,
                )
            except Exception as e:
                logger.warning("Forward solve failed at %s/s: %s", rate, e)
                continue
            self._predictions[rate] = pred

        if not self._predictions:
            self._rate_range_label.setText("No rates solved successfully.")
            self._export_btn.setEnabled(False)
            return

        self._rate_range_label.setText(
            f"Dataset rates: {per_test_rates.min():.0f} – "
            f"{per_test_rates.max():.0f} /s\n"
            f"Prediction rates: {list(self._predictions.keys())} /s"
        )
        self._render_plots()
        self._export_btn.setEnabled(True)
        self.set_status(
            f"Solved {len(self._predictions)} / {len(rates)} rates "
            f"to ε={target_strain:.3f}"
        )

    def _resolve_network(self):
        """Single-run → ensemble median-seed fallback for the network."""
        result = self.state.training_result
        if result is None:
            return None
        if hasattr(result, "network"):
            return result.network
        if hasattr(result, "median_seed_index") and hasattr(result, "seed_results"):
            try:
                sr = result.seed_results[result.median_seed_index]
            except (IndexError, AttributeError):
                return None
            tr = getattr(sr, "training_result", None)
            return getattr(tr, "network", None) if tr else None
        return None

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _render_plots(self) -> None:
        """Render the three rate-coded tabs from ``self._predictions``."""
        rates = sorted(self._predictions.keys())
        if not rates:
            return
        try:
            from matplotlib import colormaps
        except ImportError:
            return
        cmap = colormaps["plasma"]
        colors = []
        for i, _ in enumerate(rates):
            t = (i / max(len(rates) - 1, 1)) * 0.8 + 0.1
            r, g, b, _a = cmap(t)
            colors.append(f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}")

        # ── Tab 1: stress-strain w/ training data underlay ──
        plot = self._plots.get("stress_strain")
        if plot is not None:
            plot.clear()
            specs: list[TraceSpec] = []
            # Faded grey scatter of all test points behind the lines.
            if self.state.dataset and self.state.dataset.tests:
                obs_eps_all = np.concatenate([
                    t.strain[t.w_point > 0] for t in self.state.dataset.tests
                    if (t.w_point > 0).any()
                ])
                obs_sig_all = np.concatenate([
                    t.stress[t.w_point > 0] for t in self.state.dataset.tests
                    if (t.w_point > 0).any()
                ])
                if obs_eps_all.size:
                    specs.append(TraceSpec(
                        x=obs_eps_all, y=obs_sig_all,
                        label="Training data",
                        style={
                            "color": "#aaaaaa", "marker": ".",
                            "linestyle": "None", "alpha": 0.2,
                        },
                    ))
            for color, rate in zip(colors, rates):
                pred = self._predictions[rate]
                specs.append(TraceSpec(
                    x=pred.strain, y=pred.stress,
                    label=f"{rate}/s",
                    style={"color": color, "linestyle": "-", "linewidth": 1.5},
                ))
            plot.plot_traces(specs)
            plot.set_title("Forward Predictions + Training Data")
            plot.set_xlabel("Strain")
            plot.set_ylabel("Stress (MPa)")
            plot.enable_grid()
            plot.refresh()

        # ── Tab 2: stress vs time (μs) ──
        plot = self._plots.get("stress_time")
        if plot is not None:
            plot.clear()
            specs = []
            for color, rate in zip(colors, rates):
                pred = self._predictions[rate]
                specs.append(TraceSpec(
                    x=pred.time * 1e6, y=pred.stress,
                    label=f"{rate}/s",
                    style={"color": color, "linestyle": "-", "linewidth": 1.5},
                ))
            plot.plot_traces(specs)
            plot.set_title("Stress vs Time")
            plot.set_xlabel("Time (μs)")
            plot.set_ylabel("Stress (MPa)")
            plot.enable_grid()
            plot.refresh()

        # ── Tab 3: T* vs strain ──
        plot = self._plots.get("adiabatic")
        if plot is not None:
            plot.clear()
            specs = []
            for color, rate in zip(colors, rates):
                pred = self._predictions[rate]
                specs.append(TraceSpec(
                    x=pred.strain, y=pred.T_star,
                    label=f"{rate}/s",
                    style={"color": color, "linestyle": "-", "linewidth": 1.5},
                ))
            plot.plot_traces(specs)
            plot.set_title("Adiabatic Heating")
            plot.set_xlabel("Strain")
            plot.set_ylabel("T*")
            plot.enable_grid()
            plot.refresh()

        # Colormap-legend ranges sync once per Compute.
        for legend in self._legends.values():
            legend.set_range(float(rates[0]), float(rates[-1]))

    # ------------------------------------------------------------------
    # Export MAT_224
    # ------------------------------------------------------------------

    def _on_export_mat224(self) -> None:
        """Write per-rate load curves + the combined Table 1 CSV.

        Writes under ``<output_dir>/mat224/`` — single-seed runs use
        ``state.output_dir``; ensembles use the median seed's
        ``output_dir`` so the export sits alongside the median's
        TTL / JSON parameter card.
        """
        if not self._predictions:
            self.show_warning("Nothing to Export", "Run Compute Predictions first.")
            return
        artefact_dir = self._resolve_artefact_dir()
        if artefact_dir is None:
            self.show_warning(
                "No Output Directory",
                "state.output_dir is not set — cannot pick an export target.",
            )
            return
        mat224_dir = artefact_dir / "mat224"
        try:
            mat224_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.show_warning("MkDir Failed", f"Could not create {mat224_dir}: {e}")
            return

        # Per-rate load curves.
        for rate, pred in self._predictions.items():
            path = mat224_dir / f"load_curve_{rate}s.csv"
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "effective_plastic_strain", "effective_stress_MPa", "T_star",
                ])
                for eps, sig, ts in zip(pred.strain, pred.stress, pred.T_star):
                    w.writerow([eps, sig, ts])

        # Combined Table 1.
        path = mat224_dir / "mat224_table1.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "strain_rate", "effective_plastic_strain",
                "effective_stress_MPa", "T_star",
            ])
            for rate, pred in self._predictions.items():
                for eps, sig, ts in zip(pred.strain, pred.stress, pred.T_star):
                    w.writerow([rate, eps, sig, ts])

        self.set_status(
            f"MAT_224 exported to {mat224_dir} "
            f"({len(self._predictions)} rates, "
            f"{len(next(iter(self._predictions.values())).strain)} pts each)"
        )

    def _resolve_artefact_dir(self) -> Path | None:
        """Same ensemble median-seed fallback as Pages 5 / 6 / 7 / 8 / 9."""
        if not self.state.output_dir:
            return None
        root = Path(self.state.output_dir)
        if root.exists():
            return root
        result = self.state.training_result
        if hasattr(result, "median_seed_index") and hasattr(result, "seed_results"):
            try:
                return Path(result.seed_results[result.median_seed_index].output_dir)
            except (IndexError, AttributeError):
                return None
        return root

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset plots + cached predictions + buttons after a restart."""
        for plot in self._plots.values():
            if plot:
                plot.clear()
        for legend in self._legends.values():
            if legend:
                legend.set_range(0.0, 0.0)
        if self._rate_range_label:
            self._rate_range_label.setText(
                "Click Compute Predictions to populate."
            )
        if self._export_btn:
            self._export_btn.setEnabled(False)
        self._predictions = {}
