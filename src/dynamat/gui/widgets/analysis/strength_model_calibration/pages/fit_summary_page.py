"""JC Fit Summary Page — fitted parameters, convergence, identifiability.

Role
----
First evaluation page for the **SimplifiedFit** (``models.calibration.fit``)
calibration method — the scipy nonlinear-least-squares sibling of the
PINN.  Where the PINN evaluation pages (4 / 6 / 7 / 9 / 10) surface
loss curves, NN-vs-JC surfaces, checkpoints, and the forward solver —
none of which exist for a closed-form scipy fit — this page surfaces
what a least-squares fit *does* produce:

- the five fitted Johnson-Cook parameters with their Jacobian-based
  standard errors,
- the aggregate stress-strain response — the observed cohort median
  ±1σ band overlaid with the fitted JC surface, the headline "does the
  single JC vector track the whole dataset?" view,
- where each fitted value sits inside its loader-resolved bounds
  corridor (bound-pinning is the recurring JC failure mode the
  cross-check exists to catch),
- the scipy optimiser convergence diagnostics, and
- the parameter correlation matrix + ``m`` identifiability flag.

It is shown only on the SimplifiedFit branch of the wizard; the
:class:`TrainingConfigPage` routes here instead of the PINN
:class:`EvaluationPage` when ``state.method_uri`` is the SimplifiedFit
method (see ``calibration_wizard._create_pages`` navigation).

Ontology Terms
--------------
None directly read or written.  Pure surfacing of the
:class:`dynamat.models.calibration.fit.core.fit.FitResult` (``state.training_result``)
and the Fit-shaped ``state.uncertainty`` dict produced by
:class:`TrainingWorker._run_simplified_fit`.

Related Modules
---------------
- :mod:`.fit_assessment_page` — the second SimplifiedFit page
  (per-test fit quality + observed/JC residual overlay).
- :mod:`.evaluation_page` — the PINN counterpart (Page 4); this page
  is the SimplifiedFit-shaped analogue of its parameter card +
  correlation tab.
- :mod:`dynamat.models.calibration.fit.core.fit` — :class:`FitResult` source.
- :mod:`dynamat.models.calibration.fit.assessment.uncertainty` —
  :class:`UncertaintyResult` (dict-ified onto ``state.uncertainty``).

Public API
----------
- :class:`FitSummaryPage`
"""

from __future__ import annotations

import logging
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from dynamat.gui.widgets.visualization.aggregate_dialog import (
    AggregateConfig, AggregateSettingsDialog,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec
from ._aggregate_overlay import (
    AggregateSeries, decade_series, render_aggregate, seed_config,
)

logger = logging.getLogger(__name__)

# Parameter ordering + display units come from the active model
# (``state.param_names()`` / ``state.param_units()``), so JC's five and ZA's
# six/seven render through the same table + plot code.

# A fitted value within this fraction of either corridor wall is
# flagged — bound-pinning means the data wanted to pull the parameter
# past its physical limit, so the fit is corridor-limited, not
# data-determined.  Same 10 % band the sigmoid-corridor soft wall uses
# on the PINN side.
_BOUND_WALL_FRAC = 0.10


class FitSummaryPage(BaseWizardPage):
    """Fitted JC parameters + convergence + identifiability for a scipy fit.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.training_result``
        (:class:`FitResult`), ``state.uncertainty`` (Fit dict), and
        ``state.dataset.jc_bounds`` on entry.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Simplified Fit — Summary")
        self.setSubTitle(
            "Fitted model parameters, optimiser convergence, and "
            "parameter identifiability for the scipy least-squares fit."
        )

        self._param_table: QTableWidget | None = None
        self._conv_labels: dict[str, QLabel] = {}
        self._viz_tabs: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        self._agg_settings_btn: QPushButton | None = None
        self._agg_group_combo: QComboBox | None = None
        # Aggregate reducer settings — seeded from the data on first
        # render, then edited via the shared AggregateSettingsDialog (the
        # same dialog the Visualize tab uses).  None until first render.
        self._agg_config: AggregateConfig | None = None
        # matplotlib colorbar handle for the correlation heatmap — kept
        # so it can be removed before re-rendering (colorbars stack
        # otherwise; same leak the OOD pages guard against).
        self._corr_cbar = None

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Left: parameter card + convergence panel.  Right: 2 plot tabs."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: parameter card + convergence ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        param_group = self._create_group_box("Parameters")
        pg = QVBoxLayout(param_group)
        self._build_param_table(pg)
        lp.addWidget(param_group)

        conv_group = self._create_group_box("Optimiser Convergence")
        cg = QGridLayout(conv_group)
        self._build_convergence_panel(cg)
        lp.addWidget(conv_group)
        lp.addStretch()

        splitter.addWidget(left_pane)

        # ── Right pane: bound-position + correlation ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        self._viz_tabs = QTabWidget()

        # Aggregate tab is a composite — a settings button row above the
        # plot — so the Aggregate… dialog lives with the view it controls
        # (the other tabs are bare plots).
        agg_tab = QWidget()
        agg_layout = QVBoxLayout(agg_tab)
        agg_layout.setContentsMargins(0, 0, 0, 0)
        agg_btn_row = QHBoxLayout()
        self._agg_settings_btn = QPushButton("Aggregate…")
        self._agg_settings_btn.setToolTip(
            "Control how the aggregate σ-ε band is reduced — statistic, "
            "trim, smoothing, coverage gating, grid, and display toggles."
        )
        self._agg_settings_btn.clicked.connect(self._on_aggregate_settings)
        agg_btn_row.addWidget(self._agg_settings_btn)
        agg_btn_row.addWidget(QLabel("Grouping:"))
        self._agg_group_combo = QComboBox()
        self._agg_group_combo.addItem("All tests", False)
        self._agg_group_combo.addItem("By strain-rate decade", True)
        self._agg_group_combo.setToolTip(
            "All tests: one observed band + model median over the whole cohort.\n"
            "By strain-rate decade: a separate observed band (solid) + model "
            "median (dashed) per 10ⁿ–10ⁿ⁺¹ /s decade, coloured by rate."
        )
        self._agg_group_combo.currentIndexChanged.connect(self._on_grouping_changed)
        agg_btn_row.addWidget(self._agg_group_combo)
        agg_btn_row.addStretch()
        agg_layout.addLayout(agg_btn_row)
        self._plots["aggregate_ss"] = self._create_plot(layout=agg_layout)
        self._viz_tabs.addTab(agg_tab, "Aggregate σ-ε")

        self._plots["bound_position"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Bound Position",
        )
        self._plots["correlation"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Parameter Correlation",
        )
        rp.addWidget(self._viz_tabs, stretch=1)

        splitter.addWidget(right_pane)

        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([400, 600])

        self._add_status_area()

    def _build_param_table(self, layout: QVBoxLayout) -> None:
        """Parameter card: value, ± SE, and corridor position (p rows)."""
        cols = ["Parameter", "Value", "± SE", "Bound position"]
        names = self.state.param_names()
        units = self.state.param_units()
        self._param_table = QTableWidget(len(names), len(cols))
        self._param_table.setHorizontalHeaderLabels(cols)
        self._param_table.horizontalHeader().setStretchLastSection(True)
        self._param_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._param_table.setMaximumHeight(200)
        for row, (name, unit) in enumerate(zip(names, units)):
            label = f"{name} ({unit})" if unit != "—" else name
            self._param_table.setItem(row, 0, QTableWidgetItem(label))
            for col in (1, 2, 3):
                self._param_table.setItem(row, col, QTableWidgetItem("—"))
        layout.addWidget(self._param_table)

    def _build_convergence_panel(self, layout: QGridLayout) -> None:
        """scipy ``least_squares`` termination diagnostics as labelled values."""
        fields = [
            ("status", "Status"),
            ("cost", "Final cost"),
            ("optimality", "Optimality"),
            ("residual_variance", "Residual variance"),
            ("nfev", "Function evals"),
            ("njev", "Jacobian evals"),
            ("n_tests", "Tests"),
            ("n_points", "Points"),
            ("identifiability_m", "Identifiability (m)"),
        ]
        for i, (key, label) in enumerate(fields):
            r, c = divmod(i, 2)
            layout.addWidget(QLabel(f"{label}:"), r, c * 2)
            value = QLabel("—")
            value.setStyleSheet("font-weight: bold;")
            self._conv_labels[key] = value
            layout.addWidget(value, r, c * 2 + 1)
        # The scipy termination message gets its own full-width wrapped row.
        msg_row = (len(fields) + 1) // 2
        layout.addWidget(QLabel("Message:"), msg_row, 0)
        msg = QLabel("—")
        msg.setWordWrap(True)
        self._conv_labels["message"] = msg
        layout.addWidget(msg, msg_row, 1, 1, 3)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Populate the card, convergence panel, and both plots on entry."""
        fit = self._fit_result()
        if fit is None:
            return
        self._populate_param_table(fit)
        self._populate_convergence(fit)
        self._plot_aggregate_stress_strain(fit)
        self._plot_bound_position(fit)
        self._plot_correlation()

    def _fit_result(self):
        """Return the FitResult when a SimplifiedFit run is in state, else None.

        Guarded by attribute shape rather than method_uri so the page
        degrades gracefully if reached with a non-fit result (it never
        is on the SimplifiedFit branch, but the guard keeps a stale
        PINN result from raising).
        """
        tr = self.state.training_result
        if tr is None or not hasattr(tr, "params"):
            return None
        # PINN single-seed TrainingResult also has .params; distinguish
        # by the scipy-only diagnostic attributes.
        if not hasattr(tr, "success") or not hasattr(tr, "params_array"):
            return None
        return tr

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _populate_param_table(self, fit) -> None:
        """Fill value / SE / corridor-position for each model parameter."""
        params = fit.params or {}
        se = self.state.get_standard_errors() or {}
        bounds = getattr(self.state.dataset, "jc_bounds", None)
        names = self.state.param_names()
        units = self.state.param_units()
        self._param_table.setRowCount(len(names))
        for row, (name, unit) in enumerate(zip(names, units)):
            label = f"{name} ({unit})" if unit != "—" else name
            self._param_table.setItem(row, 0, QTableWidgetItem(label))
            val = params.get(name)
            self._param_table.setItem(
                row, 1, QTableWidgetItem(f"{val:.4g}" if val is not None else "—"),
            )
            se_val = se.get(name)
            self._param_table.setItem(
                row, 2,
                QTableWidgetItem(f"± {se_val:.3g}" if se_val is not None else "—"),
            )
            self._param_table.setItem(row, 3, self._bound_cell(name, val, bounds))

    def _bound_cell(self, name: str, val: float | None, bounds) -> QTableWidgetItem:
        """A '<pct>% [lo, hi]' cell, tinted when pinned to a corridor wall."""
        corridor = self._param_corridor(name, bounds)
        if val is None or corridor is None:
            return QTableWidgetItem("—")
        lo, hi = corridor
        if hi <= lo:
            return QTableWidgetItem("—")
        frac = (val - lo) / (hi - lo)
        item = QTableWidgetItem(f"{frac * 100:.0f}%  [{lo:.3g}, {hi:.3g}]")
        if frac <= _BOUND_WALL_FRAC or frac >= 1.0 - _BOUND_WALL_FRAC:
            # Pinned — the corridor, not the data, set this value.
            item.setForeground(Qt.GlobalColor.red)
            item.setToolTip(
                "Fitted value is pinned to a bounds wall — the data "
                "pulled the parameter past its corridor, so this value "
                "is bound-limited rather than data-determined."
            )
        return item

    @staticmethod
    def _param_corridor(name: str, bounds) -> tuple[float, float] | None:
        """Read ``(lo, hi)`` for a parameter off the bounds object (JC or ZA).

        Item access on the dict-backed :class:`ParameterBounds`; works for any
        model's parameter names.
        """
        if bounds is None:
            return None
        try:
            lo, hi = bounds[name]
            return float(lo), float(hi)
        except (KeyError, TypeError, ValueError):
            return None

    def _populate_convergence(self, fit) -> None:
        """Fill the scipy termination diagnostics."""
        unc = self.state.uncertainty or {}
        success = getattr(fit, "success", None)
        self._conv_labels["status"].setText(
            "converged" if success else ("FAILED" if success is not None else "—")
        )
        self._conv_labels["cost"].setText(self._fmt(getattr(fit, "cost", None), "{:.4g}"))
        self._conv_labels["optimality"].setText(
            self._fmt(getattr(fit, "optimality", None), "{:.3g}")
        )
        self._conv_labels["residual_variance"].setText(
            self._fmt(unc.get("residual_variance"), "{:.4g}")
        )
        self._conv_labels["nfev"].setText(self._fmt(getattr(fit, "nfev", None), "{:d}"))
        self._conv_labels["njev"].setText(self._fmt(getattr(fit, "njev", None), "{:d}"))
        self._conv_labels["n_tests"].setText(self._fmt(getattr(fit, "n_tests", None), "{:d}"))
        self._conv_labels["n_points"].setText(self._fmt(getattr(fit, "n_points", None), "{:d}"))
        # Per-parameter identifiability summary (falls back to the legacy
        # m-only flag when the per-param dict is absent).
        flags = unc.get("identifiability_flags") or {}
        if flags:
            flagged = [
                f"{n} ({flags[n]})" for n in flags if flags[n] != "identified"
            ]
            ident_text = ", ".join(flagged) if flagged else "all identified"
        else:
            ident_text = str(unc.get("identifiability_flag_m") or "—")
        self._conv_labels["identifiability_m"].setText(ident_text)
        self._conv_labels["message"].setText(str(getattr(fit, "message", "") or "—"))

    @staticmethod
    def _fmt(value, fmt: str) -> str:
        """Format a scalar, tolerating None / non-numeric as an em dash."""
        if value is None:
            return "—"
        try:
            return fmt.format(value)
        except (TypeError, ValueError):
            return str(value)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def _build_aggregate_series(self, fit):
        """Build the observed + JC-fit run lists for the aggregate overlay.

        One windowed ``(strain, stress)`` frame per test for the observed
        data and for the model prediction (the fitted parameter surface via
        ``model.stress_np``, capped at the elastic line before
        yield — matching the PINN aggregate).  Tests with fewer than 10
        windowed points are skipped.  Pure NumPy, so it works on a loaded
        run as well as a fresh fit.  Returns ``(obs_runs, jc_runs, rates)``
        where ``rates`` is each test's windowed mean ``|ε̇|`` (parallel to
        the run lists, used for rate-decade grouping).
        """
        import numpy as np
        import pandas as pd

        params = getattr(fit, "params", None)
        dataset = self.state.dataset
        if not params or dataset is None or not getattr(dataset, "tests", None):
            return [], [], []

        # Model-agnostic analytic surface: theta keyed by the resolved model's
        # param_names, evaluated through its numpy backend (JC or ZA).
        model = self.state.model
        ctx = self.state.model_context()
        theta = {p: params[p] for p in model.param_names if p in params}
        E_mpa = getattr(dataset, "elastic_modulus", None)

        obs_runs: list[pd.DataFrame] = []
        jc_runs: list[pd.DataFrame] = []
        rates: list[float] = []
        for test in dataset.tests:
            mask = np.asarray(test.w_point) > 0
            if mask.sum() < 10:
                continue
            eps = np.asarray(test.strain)[mask]
            edot = np.asarray(test.strain_rate)[mask]
            s_jc = model.stress_np(
                theta, eps, edot, np.asarray(test.T_star)[mask], ctx,
            )
            if E_mpa is not None:
                s_jc = np.minimum(E_mpa * np.maximum(eps, 0.0), s_jc)
            obs_runs.append(pd.DataFrame({"strain": eps, "stress": np.asarray(test.stress)[mask]}))
            jc_runs.append(pd.DataFrame({"strain": eps, "stress": s_jc}))
            rates.append(float(np.mean(np.abs(edot))))
        return obs_runs, jc_runs, rates

    def _is_grouped(self) -> bool:
        """True when the grouping combo selects the by-decade view."""
        combo = self._agg_group_combo
        return bool(combo is not None and combo.currentData())

    def _plot_aggregate_stress_strain(self, fit) -> None:
        """Aggregate σ(ε): observed median ±1σ band vs the JC-fit median.

        Two modes (the Grouping combo):

        - **All tests**: one observed band (black) + one JC median (red)
          over the whole cohort.
        - **By strain-rate decade**: a separate observed band (solid) + JC
          median (dashed) per 10ⁿ–10ⁿ⁺¹ /s decade, coloured by rate, so the
          rate dependence (and whether the fit tracks it) is visible.

        Both reduce through the shared :func:`render_aggregate` helper under
        the page's :attr:`_agg_config` (Aggregate… dialog).
        """
        plot = self._plots.get("aggregate_ss")
        if plot is None:
            return
        obs_runs, jc_runs, rates = self._build_aggregate_series(fit)
        if not obs_runs:
            plot.clear()
            plot.refresh()
            return
        if self._agg_config is None:
            self._agg_config = seed_config(obs_runs)
        n = len(obs_runs)
        fit_label = self.state.model.display_name
        if self._is_grouped():
            series = decade_series(obs_runs, [(f"{fit_label} fit", jc_runs, "--")], rates)
            title = f"Aggregate by strain-rate decade — solid = data, dashed = {fit_label} fit"
        else:
            series = [
                AggregateSeries(f"Data (median, n={n})", "black", obs_runs, show_band=True),
                AggregateSeries(f"{fit_label} fit (median)", "red", jc_runs, show_band=False),
            ]
            title = f"Aggregate Stress-Strain ({n} tests, median ±1σ)"
        render_aggregate(plot, series, self._agg_config, title=title)

    def _on_grouping_changed(self, _index: int) -> None:
        """Re-render the aggregate when the grouping mode changes."""
        fit = self._fit_result()
        if fit is not None:
            self._plot_aggregate_stress_strain(fit)

    def _on_aggregate_settings(self) -> None:
        """Open the shared aggregate settings dialog and re-render on accept."""
        fit = self._fit_result()
        if fit is None:
            return
        obs_runs, _jc, _rates = self._build_aggregate_series(fit)
        if not obs_runs:
            self.set_status("No data to aggregate.")
            return
        seed = self._agg_config or seed_config(obs_runs)
        dialog = AggregateSettingsDialog(seed, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._agg_config = dialog.config()
        self._plot_aggregate_stress_strain(fit)
        if self._viz_tabs is not None:
            self._viz_tabs.setCurrentIndex(0)

    def _plot_bound_position(self, fit) -> None:
        """Horizontal bars showing each fitted value's position in its corridor.

        Each parameter's corridor is normalised to [0, 1]; the bar
        length is the fitted fraction.  Bars within the wall band are
        drawn red so a pinned parameter is obvious at a glance.
        """
        plot = self._plots.get("bound_position")
        if plot is None:
            return
        plot.clear()
        params = fit.params or {}
        bounds = getattr(self.state.dataset, "jc_bounds", None)

        import numpy as np

        names: list[str] = []
        fracs: list[float] = []
        colors: list[str] = []
        for name in self.state.param_names():
            corridor = self._param_corridor(name, bounds)
            val = params.get(name)
            if corridor is None or val is None:
                continue
            lo, hi = corridor
            if hi <= lo:
                continue
            frac = float(np.clip((val - lo) / (hi - lo), 0.0, 1.0))
            names.append(name)
            fracs.append(frac)
            pinned = frac <= _BOUND_WALL_FRAC or frac >= 1.0 - _BOUND_WALL_FRAC
            colors.append("#d62728" if pinned else "#4682b4")

        if not names:
            return

        if hasattr(plot, "get_axes"):
            ax = plot.get_axes()
            y = np.arange(len(names))
            ax.barh(y, fracs, color=colors, edgecolor="#1f4e79", alpha=0.85)
            ax.set_yticks(y)
            ax.set_yticklabels(names)
            ax.set_xlim(0.0, 1.0)
            ax.set_xlabel("Position within bounds corridor (0 = lower, 1 = upper)")
            ax.axvline(_BOUND_WALL_FRAC, color="grey", linestyle=":", alpha=0.6)
            ax.axvline(1.0 - _BOUND_WALL_FRAC, color="grey", linestyle=":", alpha=0.6)
            ax.invert_yaxis()  # A at top
            ax.grid(True, axis="x", alpha=0.3)
        plot.refresh()

    def _plot_correlation(self) -> None:
        """p×p parameter correlation heatmap from the uncertainty dict.

        Mirrors the PINN evaluation page's Parameter Correlation tab —
        RdBu_r divergent map centred at zero, per-cell numeric
        annotation, model-parameter tick labels (JC A/B/n/C/m; ZA
        C1…).  The colorbar handle is cached + removed before re-adding
        so repeated entries don't stack colorbars.
        """
        plot = self._plots.get("correlation")
        if plot is None or not hasattr(plot, "get_axes"):
            return
        unc = self.state.uncertainty or {}
        R = unc.get("correlation_matrix")
        if R is None:
            return

        import numpy as np

        R = np.asarray(R, dtype=float)
        names = list(self.state.param_names())
        p = len(names)
        if R.shape != (p, p) or not np.isfinite(R).any():
            return

        plot.clear()
        if self._corr_cbar is not None:
            try:
                self._corr_cbar.remove()
            except Exception:
                logger.debug(
                    "Stale correlation colorbar already gone", exc_info=True,
                )
            self._corr_cbar = None

        ax = plot.get_axes()
        im = ax.imshow(R, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
        self._corr_cbar = ax.figure.colorbar(im, ax=ax)
        self._corr_cbar.set_label("Correlation")
        for i in range(p):
            for j in range(p):
                val = R[i, j]
                if not np.isfinite(val):
                    continue
                ax.text(
                    j, i, f"{val:+.2f}", ha="center", va="center",
                    color="black" if abs(val) < 0.5 else "white", fontsize=9,
                )
        ax.set_xticks(np.arange(p))
        ax.set_xticklabels(names)
        ax.set_yticks(np.arange(p))
        ax.set_yticklabels(names)
        ax.set_title("Parameter Correlation Matrix")
        plot.refresh()

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def nextId(self) -> int:
        """Advance to the per-test assessment page."""
        from ..constants import PAGE_FIT_ASSESSMENT
        return PAGE_FIT_ASSESSMENT

    def validatePage(self) -> bool:
        """Informational page — never blocks navigation."""
        return True

    def _clear_display(self) -> None:
        """Reset every widget so a stale view doesn't linger after restart."""
        if self._param_table is not None:
            for row in range(self._param_table.rowCount()):
                for col in (1, 2, 3):
                    self._param_table.setItem(row, col, QTableWidgetItem("—"))
        for label in self._conv_labels.values():
            label.setText("—")
        for plot in self._plots.values():
            if plot:
                plot.clear()
