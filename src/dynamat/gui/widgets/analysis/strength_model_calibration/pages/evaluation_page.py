"""Evaluation Page — Parameter card, training diagnostics, export.

Role
----
Page 4 of the JC-PINN Calibration Wizard.  Surfaces the headline JC
parameter values and seven visualization tabs — the four
training-diagnostic plots that come directly out of
``epoch_metrics.csv`` (Loss Curves, JC Trajectories, RMSE Tracking,
Parameter Position in bounds) plus three end-of-run snapshots
(Aggregate Stress-Strain, Parameter Uncertainty, Parameter
Correlation).  Mirrors the
convergence figure block of
``notebooks/JC-PINN/JC_PINN_Calibration.ipynb`` (cell ``32bd5925``).

The per-test metrics table + assessor scatter plots used to live
here; they moved to :class:`ModelAssessorPage` (Page 5) so this page
stays focused on "did training converge?" while Page 5 owns "how does
the fit look per test?".  The Assessment Summary header is kept on
both pages — same numbers, deliberate redundancy so the user has the
medians visible while reviewing either view.

Ontology Terms
--------------
None directly read or written by this page UI code.  Parameter card
labels come from the :class:`TrainingResult` / :class:`EnsembleResult`
dataclasses; the export delegates ontology emission to
:func:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer.export_calibration_session`.

Related Modules
---------------
- :mod:`.model_assessor_page` — Page 5; owns the per-test metrics
  table and feeds its scatter / histogram plots from the same
  ``state.assessment`` (or ensemble median-seed fallback) this page's
  summary labels read.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer`
  — :func:`export_calibration_session` invoked from the dedicated
  Export page (Save Parameter Card button no longer lives here).

Public API
----------
- :class:`EvaluationPage`
"""

import csv
import logging
from pathlib import Path
from typing import Any

from PyQt6.QtWidgets import (
    QVBoxLayout, QLabel,
    QGroupBox, QGridLayout, QTableWidget, QTableWidgetItem,
    QTabWidget, QWidget, QHeaderView, QAbstractItemView, QSplitter,
)
from PyQt6.QtCore import Qt

from ....base.base_wizard_page import BaseWizardPage
from ...shared.components import SignalSpec, multi_signal_specs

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

        self._param_table: QTableWidget | None = None
        self._ident_label: QLabel | None = None
        self._summary_labels: dict[str, QLabel] = {}
        self._viz_tabs: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        # Tracked matplotlib colorbar reference for the Parameter
        # Correlation heatmap.  Colorbar axes live outside the tracked-
        # axes list, so each re-render would otherwise append a fresh
        # colorbar and stack them (see commit 0fb43e5 — same bug pattern
        # as the OOD Surfaces page).
        self._param_correlation_cbar = None

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        # Horizontal split: parameter card + assessment tables + action
        # buttons on the left, visualization tabs on the right.  Same
        # pattern as the dataset-exploration page (Page 2) so the plots
        # get full vertical real estate instead of being clamped under
        # the tables.
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: parameter card + summary + per-test table + buttons ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        param_group = self._create_group_box("JC Parameter Card")
        param_layout = QVBoxLayout(param_group)
        self._build_param_card(param_layout)
        lp.addWidget(param_group)

        summary_group = self._create_group_box("Assessment Summary")
        summary_layout = QGridLayout(summary_group)
        self._build_summary(summary_layout)
        lp.addWidget(summary_group)

        # Vertical stretch fills the space the per-test table used to
        # occupy — the table moved to Page 5 (ModelAssessorPage) along
        # with the Compute Metrics button.  No action buttons on this
        # page either: Save Parameter Card moved to the dedicated
        # Export page.
        lp.addStretch(1)

        splitter.addWidget(left_pane)

        # ── Right pane: visualization tabs ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        self._viz_tabs = QTabWidget()
        self._build_viz_tabs()
        rp.addWidget(self._viz_tabs, stretch=1)

        splitter.addWidget(right_pane)

        # 30 / 70 split — the 4 diagnostic plots benefit from a wider
        # canvas than the param card + summary header on the left.
        # Page 2 stays at 40/60 because its left pane holds the
        # manifest table (lots of columns); this page's left pane is
        # information-dense in height, not width.
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 7)
        splitter.setSizes([300, 700])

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

    def _build_viz_tabs(self) -> None:
        """Build the seven visualization tabs (4 training + 3 snapshot).

        Mirrors the convergence-figure block of
        ``notebooks/JC-PINN/JC_PINN_Calibration.ipynb`` (cell
        ``32bd5925``): the first four panels read the same
        ``epoch_metrics.csv`` and provide complementary views on the
        same training run.  The trailing three (Aggregate Stress-
        Strain, Parameter Uncertainty, Parameter Correlation) show
        the end state of the run rather than its evolution.  Per-test
        metrics + per-test stress/residual/surface plots have moved
        (or will move) to dedicated downstream pages in the
        evaluation workflow.
        """
        self._plots["losses"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Loss Curves",
        )
        self._plots["jc_trajectories"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="JC Trajectories",
        )
        self._plots["rmse_tracking"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="RMSE Tracking",
        )
        self._plots["param_position"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Parameter Position",
        )
        # Two notebook-parity snapshots that complement the four
        # training-trajectory tabs above — they show the *end* state
        # of the run rather than its evolution.
        self._plots["aggregate_ss"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Aggregate Stress-Strain",
        )
        self._plots["param_uncertainty"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Parameter Uncertainty",
        )
        self._plots["param_correlation"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Parameter Correlation",
        )

    def _on_page_ready(self) -> None:
        """Populate the parameter card, summary header, and four diagnostic plots.

        Read-only auto-population — no buttons to click.  The
        per-test metrics table that used to live on this page
        (button-driven) moved to :class:`ModelAssessorPage`; only the
        summary header (RMSE / CCC / Adequacy medians) is kept here as
        a quick reference while reviewing the training diagnostics.
        """
        logger.info(
            "Page 4 entering _on_page_ready: has_training_result=%s, "
            "is_ensemble=%s, output_dir=%s",
            self.state.has_training_result(),
            self.state.is_ensemble(),
            self.state.output_dir,
        )
        if not self.state.has_training_result():
            return

        self._populate_param_card()
        self._populate_assessment()
        self._plot_losses()
        self._plot_jc_trajectories()
        self._plot_rmse_tracking()
        self._plot_parameter_position()
        self._plot_aggregate_stress_strain()
        self._plot_parameter_uncertainty()
        self._plot_parameter_correlation()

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
        """Fill the Assessment Summary header from state.

        Sets the three median labels (RMSE, CCC, Adequacy) from
        ``state.assessment`` for single-seed runs, falling back to the
        ensemble's median seed via :meth:`_ensemble_assessment_fallback`
        when the worker left ``state.assessment`` empty (ensemble runs
        keep per-seed assessments on each :class:`SeedResult`).  The
        per-test table that used to be populated alongside has moved
        to :class:`ModelAssessorPage`; the same fallback runs there.
        """
        assessment = self.state.assessment
        if not assessment:
            assessment = self._ensemble_assessment_fallback()
        if not assessment:
            return

        summary = assessment.get("summary", {})
        self._summary_labels["rmse"].setText(
            f"{summary.get('RMSE_median', 0):.2f} ± {summary.get('RMSE_iqr', 0):.2f}"
        )
        self._summary_labels["ccc"].setText(
            f"{summary.get('CCC_median', 0):.4f}"
        )
        self._summary_labels["adequacy"].setText(
            f"{summary.get('adequacy_ratio_median', 0):.3f}"
        )

    def _ensemble_assessment_fallback(self) -> dict | None:
        """Pick the median seed's assessment for ensemble runs.

        Returns the same dict shape ``state.assessment`` would carry
        (``{"per_test": [...], "summary": {...}}``), or ``None`` when
        the training result isn't an ensemble or the median seed isn't
        resolvable.  Used to populate the per-test table for ensemble
        runs — the actual median consensus parameters land on the
        parameter card separately via :meth:`_populate_param_card`.
        """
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
        """Pick the right directory under which trainer/assessor artefacts live.

        Single-seed runs write directly into ``state.output_dir``;
        ensemble runs write per-seed CSVs under
        ``state.output_dir / <seed_label>`` and the most representative
        single view is the median-seed directory.  Returns ``None`` when
        no usable directory is found so callers can no-op cleanly.
        """
        if not self.state.output_dir:
            return None
        root = self.state.output_dir
        # Heuristic: if a single-seed artefact exists at the root,
        # we're in single-seed mode.  Otherwise fall back to the
        # median seed directory exposed on the EnsembleResult.
        if (root / "logs" / "epoch_metrics.csv").exists():
            return root
        result = self.state.training_result
        if hasattr(result, "median_seed_index") and hasattr(result, "seed_results"):
            try:
                return result.seed_results[result.median_seed_index].output_dir
            except (IndexError, AttributeError):
                return None
        return None

    def _read_epoch_metrics(self) -> dict | None:
        """Read every column of ``epoch_metrics.csv`` into numpy arrays.

        Returns
        -------
        dict or None
            ``{column_name: np.ndarray}`` covering every numeric
            column in the CSV, or ``None`` when the file isn't
            present (no training yet, or
            :meth:`_resolve_artefact_dir` couldn't find a usable
            directory).  All four diagnostic-plot methods share this
            reader so the file is parsed once per page render rather
            than four times.

        Notes
        -----
        Verbose INFO-level logging on every branch is intentional
        instrumentation — the user has been hitting an empty-plot
        symptom and the application logger truncates per launch
        (see ``__main__.setup_logging``), so one launch + one paste
        of ``logs/dynamat.log`` is enough to pinpoint exactly which
        step bailed.  When the symptom is resolved this can be
        demoted to ``logger.debug``.
        """
        if not self.state.output_dir:
            logger.info(
                "Page 4 plot data: state.output_dir is None; "
                "training result not yet stashed on the state."
            )
            return None
        artefact_dir = self._resolve_artefact_dir()
        if artefact_dir is None:
            logger.info(
                "Page 4 plot data: _resolve_artefact_dir returned None "
                "(state.output_dir=%s, output_dir/logs/epoch_metrics.csv "
                "exists=%s, training_result type=%s)",
                self.state.output_dir,
                (self.state.output_dir / "logs" / "epoch_metrics.csv").exists(),
                type(self.state.training_result).__name__,
            )
            return None
        csv_path = artefact_dir / "logs" / "epoch_metrics.csv"
        logger.info(
            "Page 4 plot data: reading %s (exists=%s)",
            csv_path, csv_path.exists(),
        )
        if not csv_path.exists():
            return None
        try:
            import numpy as np

            columns: dict[str, list] = {}
            with open(csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                header = reader.fieldnames or []
                for row in reader:
                    for k, v in row.items():
                        if k is None:
                            continue
                        try:
                            value: float | int = float(v)
                        except (TypeError, ValueError):
                            continue
                        columns.setdefault(k, []).append(value)
            result = {k: np.asarray(v) for k, v in columns.items()}
            n_rows = len(result.get("epoch", []))
            logger.info(
                "Page 4 plot data: parsed %d epochs, columns=%s "
                "(CSV header had %d cols)",
                n_rows, sorted(result.keys()), len(header),
            )
            return result
        except Exception as e:
            logger.warning("Failed to read epoch_metrics.csv: %s", e)
            return None

    def _phase_boundary_epochs(self) -> tuple[int | None, int | None]:
        """Return ``(phase1_epochs, phase3_start)`` from the live config.

        These get drawn as dashed vertical lines on every diagnostic
        plot so the user can see when each curriculum phase took over.
        Returns ``(None, None)`` for non-PINN configs (the
        SimplifiedFit dataclass doesn't carry these fields).
        """
        cfg = self.state.training_config
        if cfg is None:
            return None, None
        return (
            getattr(cfg, "phase1_epochs", None),
            getattr(cfg, "phase3_start", None),
        )

    def _add_phase_reference_lines(self, plot) -> None:
        """Overlay phase-1/2 and phase-2/3 vertical guides on a plot.

        No-ops cleanly when the boundaries aren't resolvable (e.g.
        SimplifiedFit run) or when the plot backend doesn't expose
        :meth:`add_reference_line` — the diagnostic stays readable
        without them, they're just visual aids.
        """
        if not hasattr(plot, "add_reference_line"):
            return
        p1, p3 = self._phase_boundary_epochs()
        if p1 is not None:
            try:
                plot.add_reference_line(
                    "v", p1, color="gray", linestyle="--",
                    alpha=0.5, label="P1/P2",
                )
            except Exception:
                pass
        if p3 is not None:
            try:
                plot.add_reference_line(
                    "v", p3, color="gray", linestyle=":",
                    alpha=0.5, label="P2/P3",
                )
            except Exception:
                pass

    def _plot_losses(self) -> None:
        """Loss curves on a log y-axis: L_data, L_phys, L_jc_direct, L_energy.

        Mirrors the top-left panel of the notebook's convergence
        figure (cell ``32bd5925``).  Reads the raw (un-normalised)
        loss columns from ``epoch_metrics.csv`` so the absolute
        magnitudes are comparable across runs; only positive values
        are plotted because the log scale otherwise drops them.
        Phase boundaries are overlaid as vertical reference lines.
        """
        plot = self._plots.get("losses")
        if not plot:
            return
        plot.clear()

        cols = self._read_epoch_metrics()
        if cols is None or "epoch" not in cols:
            return
        epochs = cols["epoch"]

        try:
            import numpy as np

            loss_specs = [
                ("L_data_raw",      "L_data (NN)",          "#1f77b4"),
                ("L_phys_raw",      "L_phys (NN↔JC)",       "#d62728"),
                ("L_jc_direct_raw", "L_jc_direct (JC→data)", "#ff7f0e"),
                ("L_phys_off_raw",  "L_phys_off (off-traj)", "#9467bd"),
                ("L_bound_raw",     "L_bound (soft-wall)",   "#2ca02c"),
            ]
            signals: list[SignalSpec] = []
            for col, label, color in loss_specs:
                arr = cols.get(col)
                if arr is None:
                    continue
                # Log scale drops zero / negative values silently —
                # filter to positives so the trace doesn't render as
                # phantom flatlines along the bottom.
                mask = arr > 0
                if not mask.any():
                    continue
                signals.append(SignalSpec(
                    label=label,
                    x=epochs[mask], y=arr[mask],
                    color=color, linewidth=0.9,
                ))

            if not signals:
                return
            plot.plot_traces(multi_signal_specs(signals))
            if hasattr(plot, "set_yscale"):
                try:
                    plot.set_yscale("log")
                except Exception:
                    pass
            self._add_phase_reference_lines(plot)
            plot.set_xlabel("Epoch")
            plot.set_ylabel("Loss (log scale)")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot loss curves: %s", e)

    def _plot_jc_trajectories(self) -> None:
        """JC parameter trajectories vs epoch — A, B, n, C, m.

        Mirrors the top-right panel of the notebook figure.  The
        notebook uses a twin-axis layout because A/B (MPa, 100s) and
        n/C/m (dimensionless, <1) have wildly different scales; the
        platform plot widgets don't expose a portable twinx API, so
        we normalise each parameter by its midpoint range — every
        trace ends up on a comparable y-scale showing relative
        motion rather than absolute value.  The parameter card up
        top carries the absolute values for users who need them.
        """
        plot = self._plots.get("jc_trajectories")
        if not plot:
            return
        plot.clear()

        cols = self._read_epoch_metrics()
        if cols is None or "epoch" not in cols:
            return
        epochs = cols["epoch"]

        try:
            import numpy as np

            param_colors = {
                "A": "#1f77b4", "B": "#d62728", "n": "#2ca02c",
                "C": "#9467bd", "m": "#000000",
            }
            signals: list[SignalSpec] = []
            for name, color in param_colors.items():
                arr = cols.get(name)
                if arr is None or len(arr) == 0:
                    continue
                # Normalise so all five fit on one axis; mean ≈ 1.
                mid = np.median(np.abs(arr)) or 1.0
                signals.append(SignalSpec(
                    label=name,
                    x=epochs, y=arr / mid,
                    color=color, linewidth=0.9,
                ))

            if not signals:
                return
            plot.plot_traces(multi_signal_specs(signals))
            self._add_phase_reference_lines(plot)
            plot.set_xlabel("Epoch")
            plot.set_ylabel("Parameter / median (normalised)")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot JC trajectories: %s", e)

    def _plot_rmse_tracking(self) -> None:
        """RMSE tracking for all four stress-domain losses.

        Mirrors the bottom-left panel of the notebook figure.  Shows
        RMSE_NN (data fit), RMSE_JC (JC-only fit), RMSE_PHYS
        (on-trajectory physics), and RMSE_PHYS_OFF (off-trajectory
        physics) on a linear y-axis in MPa.  Zero-valued curves
        (typical for off-trajectory loss in phase 1) are dropped so
        the y-axis isn't crushed by the eventual large values.
        """
        plot = self._plots.get("rmse_tracking")
        if not plot:
            return
        plot.clear()

        cols = self._read_epoch_metrics()
        if cols is None or "epoch" not in cols:
            return
        epochs = cols["epoch"]

        try:
            import numpy as np

            rmse_specs = [
                ("RMSE_NN",       "RMSE_NN",   "#1f77b4"),
                ("RMSE_JC",       "RMSE_JC",   "#ff7f0e"),
                ("RMSE_PHYS",     "RMSE_PHYS", "#d62728"),
                ("RMSE_PHYS_OFF", "RMSE_OFF",  "#9467bd"),
            ]
            signals: list[SignalSpec] = []
            for col, label, color in rmse_specs:
                arr = cols.get(col)
                if arr is None:
                    continue
                mask = arr > 0
                if not mask.any():
                    continue
                signals.append(SignalSpec(
                    label=label,
                    x=epochs[mask], y=arr[mask],
                    color=color, linewidth=0.9,
                ))

            if not signals:
                return
            plot.plot_traces(multi_signal_specs(signals))
            self._add_phase_reference_lines(plot)
            plot.set_xlabel("Epoch")
            plot.set_ylabel("RMSE (MPa)")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot RMSE tracking: %s", e)

    def _plot_parameter_position(self) -> None:
        """Parameter position in their sigmoid bounds, with the soft-wall corridor.

        Mirrors the bottom-right panel of the notebook figure.  Each
        JC parameter is constrained between fixed bounds by a sigmoid
        over the raw ``delta_i`` value; this plot shows
        ``sigmoid(delta_i) ∈ [0, 1]`` against epoch so the user can
        see whether any parameter is saturating against its bound.
        The two horizontal dashed lines mark the configured
        sigmoid-corridor — values outside the band trigger the
        prior-dominated identifiability flag.
        """
        plot = self._plots.get("param_position")
        if not plot:
            return
        plot.clear()

        cols = self._read_epoch_metrics()
        if cols is None or "epoch" not in cols:
            return
        epochs = cols["epoch"]

        try:
            import numpy as np

            param_specs = [
                ("delta_0", "A", "#1f77b4"),
                ("delta_1", "B", "#d62728"),
                ("delta_2", "n", "#2ca02c"),
                ("delta_3", "C", "#9467bd"),
                ("delta_4", "m", "#000000"),
            ]
            signals: list[SignalSpec] = []
            for col, label, color in param_specs:
                arr = cols.get(col)
                if arr is None:
                    continue
                # σ(δ) = 1 / (1 + e^{-δ}); maps the unconstrained
                # raw parameter to the [0, 1] bound fraction the
                # trainer's soft-wall penalty acts on.
                sig = 1.0 / (1.0 + np.exp(-arr))
                signals.append(SignalSpec(
                    label=label,
                    x=epochs, y=sig,
                    color=color, linewidth=0.9,
                ))

            if not signals:
                return
            plot.plot_traces(multi_signal_specs(signals))

            cfg = self.state.training_config
            corridor = getattr(cfg, "sigmoid_corridor", None) if cfg else None
            if corridor and hasattr(plot, "add_reference_line"):
                lo, hi = corridor
                try:
                    plot.add_reference_line(
                        "h", lo, color="orange", linestyle="--",
                        alpha=0.6, label=f"Corridor [{lo:.2f}, {hi:.2f}]",
                    )
                    plot.add_reference_line(
                        "h", hi, color="orange", linestyle="--", alpha=0.6,
                    )
                except Exception:
                    pass

            self._add_phase_reference_lines(plot)
            plot.set_xlabel("Epoch")
            plot.set_ylabel("σ(δ) — bound fraction")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot parameter position: %s", e)

    # ------------------------------------------------------------------
    # End-of-training snapshot plots (notebook parity)
    # ------------------------------------------------------------------

    def _resolve_active_run(self):
        """Return ``(network, jc_layer, sigmoid_values)`` for the active run.

        Single-run pipelines stash the trained models directly on
        :class:`TrainingResult`.  Ensemble pipelines hand back an
        :class:`EnsembleResult` with no top-level network — we fall
        back to the median seed's :class:`TrainingResult` to stay
        consistent with how Pages 5 / 6 / 7 pick a representative run
        for ensemble views.  Returns ``(None, None, None)`` when no
        run is in scope.
        """
        result = self.state.training_result
        if result is None:
            return None, None, None
        if hasattr(result, "network") and hasattr(result, "jc_layer"):
            return (
                result.network,
                result.jc_layer,
                getattr(result, "sigmoid_values", None),
            )
        # Ensemble path — median seed is the canonical single-view
        # fallback throughout the wizard.
        if hasattr(result, "median_seed_index") and hasattr(result, "seed_results"):
            try:
                sr = result.seed_results[result.median_seed_index]
            except (IndexError, AttributeError):
                return None, None, None
            tr = getattr(sr, "training_result", None)
            if tr is None:
                return None, None, None
            return (
                getattr(tr, "network", None),
                getattr(tr, "jc_layer", None),
                getattr(tr, "sigmoid_values", None),
            )
        return None, None, None

    def _plot_aggregate_stress_strain(self) -> None:
        """Aggregate σ(ε) — nanmean ± std across tests with NN / JC overlay.

        Mirrors notebook cell ``11``: interpolate every test's
        observed / NN / JC stress onto a common strain grid spanning
        the dataset's union range, take ``nanmean`` per ε bin, smooth
        with a small gaussian, and overlay the three traces on a
        single axes with a ±1σ ribbon around the observed mean.

        Heavy compared to the four trajectory tabs (one torch forward
        per test) but still O(milliseconds) on typical 10-20-test
        cohorts; runs at page-entry along with the rest.  Errors fall
        back to a warning log + empty canvas so a missing scipy or
        torch dep doesn't break the page.
        """
        plot = self._plots.get("aggregate_ss")
        if plot is None:
            return
        plot.clear()

        network, jc_layer, _ = self._resolve_active_run()
        if network is None or jc_layer is None:
            plot.refresh()
            return
        if not self.state.dataset or not self.state.dataset.tests:
            plot.refresh()
            return

        try:
            import numpy as np
            import torch
            from scipy.interpolate import interp1d
            from scipy.ndimage import gaussian_filter1d
        except ImportError as e:
            logger.warning("Aggregate σ-ε needs scipy + torch: %s", e)
            plot.refresh()
            return

        try:
            tests = self.state.dataset.tests
            # Strain grid spans the loading-window union across all
            # tests; per-test interpolation returns NaN outside each
            # test's own range so nanmean handles ragged coverage.
            eps_min = min(
                t.strain[t.w_point > 0].min()
                for t in tests if (t.w_point > 0).any()
            )
            eps_max = max(
                t.strain[t.w_point > 0].max()
                for t in tests if (t.w_point > 0).any()
            )
            eps_grid = np.linspace(eps_min, eps_max, 1000)

            obs_interp: list[np.ndarray] = []
            nn_interp: list[np.ndarray] = []
            jc_interp: list[np.ndarray] = []
            # Match the network's device — training may have left it on
            # CUDA and feeding CPU tensors raises a runtime error.
            try:
                device_t = next(network.parameters()).device
            except StopIteration:
                device_t = torch.device("cpu")
            E_mpa = getattr(self.state.dataset, "elastic_modulus", None)

            network.eval()
            jc_layer.eval()
            for test in tests:
                mask = test.w_point > 0
                if mask.sum() < 10:
                    continue
                eps = test.strain[mask]
                obs_interp.append(interp1d(
                    eps, test.stress[mask],
                    bounds_error=False, fill_value=np.nan,
                )(eps_grid))

                eps_t = torch.tensor(eps,                      dtype=torch.float32, device=device_t)
                edot_t = torch.tensor(test.strain_rate[mask],  dtype=torch.float32, device=device_t)
                Ts_t = torch.tensor(test.T_star[mask],         dtype=torch.float32, device=device_t)
                with torch.no_grad():
                    s_nn = network(eps_t, edot_t, Ts_t).cpu().numpy()
                    s_jc = jc_layer(eps_t, edot_t, Ts_t).cpu().numpy()
                if E_mpa is not None:
                    elastic = E_mpa * np.maximum(eps, 0.0)
                    s_nn = np.minimum(elastic, s_nn)
                    s_jc = np.minimum(elastic, s_jc)
                nn_interp.append(interp1d(
                    eps, s_nn, bounds_error=False, fill_value=np.nan,
                )(eps_grid))
                jc_interp.append(interp1d(
                    eps, s_jc, bounds_error=False, fill_value=np.nan,
                )(eps_grid))

            if not obs_interp:
                plot.refresh()
                return

            obs_arr = np.array(obs_interp)
            nn_arr = np.array(nn_interp)
            jc_arr = np.array(jc_interp)

            obs_mean = gaussian_filter1d(np.nanmean(obs_arr, axis=0), 10)
            obs_std = np.nanstd(obs_arr, axis=0)
            nn_mean = gaussian_filter1d(np.nanmean(nn_arr, axis=0), 10)
            jc_mean = gaussian_filter1d(np.nanmean(jc_arr, axis=0), 10)

            # Drop into matplotlib for the ribbon — fill_between is a
            # native Axes call and the plot widget's plot_traces path
            # has no portable axvspan/fill ribbon equivalent.
            if not hasattr(plot, "get_axes"):
                logger.info(
                    "Aggregate σ-ε needs matplotlib backend; skipping.",
                )
                plot.refresh()
                return
            ax = plot.get_axes()
            ax.fill_between(
                eps_grid, obs_mean - obs_std, obs_mean + obs_std,
                alpha=0.25, color="gray", label="Data ± 1σ",
            )
            ax.plot(eps_grid, obs_mean, "k-", linewidth=1.5, label="Data (mean)")
            ax.plot(eps_grid, nn_mean, "b-", linewidth=1.5, label="NN (mean)")
            ax.plot(eps_grid, jc_mean, "r--", linewidth=1.5, label="JC (mean)")
            ax.set_xlabel("Strain")
            ax.set_ylabel("Stress (MPa)")
            ax.set_title(f"Aggregate Stress-Strain ({len(obs_interp)} tests)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot aggregate stress-strain: %s", e)

    def _plot_parameter_uncertainty(self) -> None:
        """Horizontal bars of σ(δ) per JC parameter with ±2·SE error bars.

        Mirrors the left subplot of notebook cell ``14``: a snapshot
        of where each parameter ended up inside its sigmoid corridor
        plus an error bar scaled by ``2 · SE / span`` so corridor
        position and uncertainty are in the same normalised units.

        Two orange dashed lines mark the ``[0.05, 0.95]`` soft-wall
        corridor and a light green fill highlights the "safe" band;
        parameters falling outside that band are saturating their
        bounds and the prior is doing the work.  Renders via
        :meth:`Axes.barh` directly — the plot widget has no native
        bar API.
        """
        plot = self._plots.get("param_uncertainty")
        if plot is None:
            return
        plot.clear()

        _, _, sigmoid_values = self._resolve_active_run()
        if not sigmoid_values:
            plot.refresh()
            return
        ses = self.state.get_standard_errors() or {}
        bounds = getattr(self.state.dataset, "jc_bounds", None) if self.state.dataset else None
        if bounds is None:
            plot.refresh()
            return

        try:
            import numpy as np
        except ImportError:
            plot.refresh()
            return

        try:
            param_names = ["A", "B", "n", "C", "m"]
            sig_vals = [float(sigmoid_values.get(p, 0.0)) for p in param_names]
            se_norm = []
            for p in param_names:
                try:
                    lo, hi = getattr(bounds, p)
                except AttributeError:
                    se_norm.append(0.0)
                    continue
                span = float(hi) - float(lo)
                se = ses.get(p)
                se_norm.append(
                    2.0 * float(se) / span if (span > 0 and se is not None) else 0.0
                )

            if not hasattr(plot, "get_axes"):
                logger.info(
                    "Parameter Uncertainty needs matplotlib backend; skipping.",
                )
                plot.refresh()
                return
            ax = plot.get_axes()
            y_pos = np.arange(len(param_names))
            ax.barh(
                y_pos, sig_vals, xerr=se_norm,
                color="steelblue", edgecolor="navy",
                capsize=4, height=0.6,
            )
            ax.axvline(0.05, color="orange", linestyle="--", alpha=0.7)
            ax.axvline(0.95, color="orange", linestyle="--", alpha=0.7)
            ax.fill_betweenx(
                [-0.5, len(param_names) - 0.5], 0.05, 0.95,
                alpha=0.05, color="green",
            )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(param_names)
            ax.set_xlabel("Normalized position (sigmoid)")
            ax.set_title("Parameter Position ± 2·SE")
            ax.set_xlim(-0.1, 1.1)
            ax.grid(True, alpha=0.3, axis="x")
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot parameter uncertainty: %s", e)

    def _resolve_uncertainty(self):
        """Return the active run's ``UncertaintyResult`` dict or ``None``.

        Single-run pipelines populate ``state.uncertainty`` directly.
        Ensemble pipelines leave it unset and stash per-seed
        uncertainty on the median seed's
        :class:`TrainingResult` — mirrors the median-seed fallback
        used by :meth:`_resolve_active_run` so every snapshot tab
        agrees on which run it is rendering.  Returns ``None`` when
        no uncertainty dict is reachable.
        """
        unc = self.state.uncertainty
        if unc is not None:
            return unc
        result = self.state.training_result
        if result is None:
            return None
        if hasattr(result, "median_seed_index") and hasattr(result, "seed_results"):
            try:
                sr = result.seed_results[result.median_seed_index]
            except (IndexError, AttributeError):
                return None
            tr = getattr(sr, "training_result", None)
            if tr is None:
                # Some pipelines stash uncertainty on the seed-result
                # wrapper itself rather than its nested training_result.
                return getattr(sr, "uncertainty", None)
            return getattr(tr, "uncertainty", None) or getattr(sr, "uncertainty", None)
        return None

    def _plot_parameter_correlation(self) -> None:
        """5×5 JC parameter correlation heatmap (A, B, n, C, m).

        Renders the Hessian-derived parameter correlation matrix as
        an ``imshow`` heatmap on the divergent ``RdBu_r`` colormap
        centred at zero — strong red marks ρ → +1, strong blue marks
        ρ → −1, near-white cells are uncorrelated.  Each cell is
        annotated with the numeric correlation (white text on dark
        cells, black on light) for at-a-glance readability of
        off-diagonal coupling that the Parameter Uncertainty bars
        cannot show.  Read by the user to spot identifiability
        trouble — twin parameters with |ρ| close to 1 mean the fit
        traded one for the other and the sigmoid corridor is degenerate
        along that axis.  Gracefully no-ops when the uncertainty dict
        is absent (training without Hessian), all-NaN
        (``failed: True``), or the plot backend isn't matplotlib.
        """
        plot = self._plots.get("param_correlation")
        if plot is None:
            return
        plot.clear()

        # Drop any stale colorbar before redrawing — colorbar axes
        # are not tracked by the plot widget's clear(), so each
        # invocation would otherwise stack a fresh colorbar (see
        # commit 0fb43e5 — OOD Surfaces page same fix).
        if self._param_correlation_cbar is not None:
            try:
                self._param_correlation_cbar.remove()
            except Exception:
                pass
            self._param_correlation_cbar = None

        unc = self._resolve_uncertainty()
        if not unc:
            plot.refresh()
            return

        R = unc.get("correlation_matrix")
        if R is None:
            plot.refresh()
            return

        try:
            import numpy as np
        except ImportError:
            plot.refresh()
            return

        try:
            R = np.asarray(R, dtype=float)
            if R.shape != (5, 5) or not np.isfinite(R).any():
                plot.refresh()
                return

            if not hasattr(plot, "get_axes"):
                logger.info(
                    "Parameter Correlation needs matplotlib backend; skipping.",
                )
                plot.refresh()
                return
            ax = plot.get_axes()
            param_names = ["A", "B", "n", "C", "m"]
            im = ax.imshow(R, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
            self._param_correlation_cbar = ax.figure.colorbar(im, ax=ax)
            self._param_correlation_cbar.set_label("Correlation")

            for i in range(5):
                for j in range(5):
                    val = R[i, j]
                    if not np.isfinite(val):
                        continue
                    ax.text(
                        j, i, f"{val:+.2f}",
                        ha="center", va="center",
                        color="black" if abs(val) < 0.5 else "white",
                        fontsize=9,
                    )

            ax.set_xticks(np.arange(5))
            ax.set_xticklabels(param_names)
            ax.set_yticks(np.arange(5))
            ax.set_yticklabels(param_names)
            ax.set_title("Parameter Correlation Matrix")
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot parameter correlation: %s", e)

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset all displays.

        Per-test table reset no longer happens here — it lives on
        :class:`ModelAssessorPage`.  Param card, summary labels,
        identifiability marker, and the four diagnostic plots all
        clear in lockstep so a stale view doesn't linger when the
        page reopens after a new training run.
        """
        if self._param_table:
            for row in range(5):
                for col in range(1, self._param_table.columnCount()):
                    self._param_table.setItem(row, col, QTableWidgetItem("—"))
        if self._ident_label:
            self._ident_label.setText("")
        for label in self._summary_labels.values():
            label.setText("—")
        for plot in self._plots.values():
            if plot:
                plot.clear()
