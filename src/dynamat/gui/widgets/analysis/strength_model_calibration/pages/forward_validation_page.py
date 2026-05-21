"""Forward Validation Page — per-test forward-solver predictions.

Role
----
Page 11 of the JC-PINN Calibration Wizard.  Mirrors notebook cell
``31`` (Section 8.1, *Forward Validation Against Test Trajectories*):
runs :func:`constitutive_predict` for the selected dataset test using
its actual strain-rate profile (interpolated from the test's time
series), then renders two side-by-side plots — observed vs forward
σ-ε on one tab, observed vs forward T* on the other.

Reuses the table-plot pattern Page 8 (Surfaces) established with a
two-tab right pane.  The per-test forward solve takes a few seconds
on CPU (one ODE integration per test) so it is **button-gated** —
row clicks only highlight + reveal cached results, the actual
``constitutive_predict`` call fires on an explicit Compute click.
Same idiom as Pages 7 (Model Browser) and 10 (Forward Predictions);
earlier auto-on-row-click broke wizard momentum because every test
switch blocked the GUI for a few seconds.

Ontology Terms
--------------
None directly read or written.  Inputs come from
:class:`CalibrationDataset.tests` + the trained network on
``state.training_result``; ensemble runs fall back to the median
seed's network, same heuristic as Pages 5 / 6 / 7 / 8 / 9 / 10.

Related Modules
---------------
- :mod:`.forward_predictions_page` — Page 10; the synthetic-rate
  counterpart that runs the same solver at fixed rates rather than
  along measured trajectories.
- :mod:`dynamat.models.JC_PINN.forward.solver` —
  :func:`constitutive_predict` is the ODE backend.
- :mod:`dynamat.models.JC_PINN.forward.checkpoint` —
  :func:`material_from_dataset` adapts the dataset into
  :class:`MaterialProperties`.

Public API
----------
- :class:`ForwardValidationPage`
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QFormLayout, QHBoxLayout, QLabel, QPushButton,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec
from ..constants import DYN_NS

logger = logging.getLogger(__name__)


class ForwardValidationPage(BaseWizardPage):
    """Per-test forward-solver predictions linked to a test-metrics table.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.assessment`` for the
        per-test table (ensemble median-seed fallback), ``state.dataset``
        for the test arrays + material properties, and
        ``state.training_result`` for the network.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _table : QTableWidget
        Per-test metrics table — single-row selection enables the
        Compute button and previews any cached result.
    _selection_label : QLabel
        Info strip below the table.
    _compute_btn : QPushButton
        Explicit gate for the ODE solver.  Disabled until a row is
        selected; re-enabled after every Compute.
    _tab_widget : QTabWidget
        Two tabs — σ vs ε and T* vs ε.
    _sigma_plot, _tstar_plot : BasePlotWidget
        Plot widgets for the two tabs.
    _per_test_cache : list[dict]
        Parallel to table rows so the row handler doesn't need to
        re-parse cell text.
    _prediction_cache : dict[str, Any]
        Test-id-keyed cache of the ``constitutive_predict`` result.
        First click on a test runs the ODE solver (a few seconds);
        subsequent clicks on the same test reuse the cached
        prediction so re-visiting is instant.  Reset on
        :meth:`_clear_display` so a re-trained network never serves
        stale predictions.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Forward Validation")
        self.setSubTitle(
            "Per-test forward-solver predictions along each test's "
            "measured strain-rate profile — select a row, then click "
            "Compute to run the solver."
        )

        self._table: QTableWidget | None = None
        self._selection_label: QLabel | None = None
        self._compute_btn = None
        self._n_eval_input: QSpinBox | None = None
        self._tab_widget: QTabWidget | None = None
        self._sigma_plot = None
        self._tstar_plot = None
        self._per_test_cache: list[dict] = []
        # test_id → ConstitutivePredictionResult.  Filled by explicit
        # Compute clicks; persists for the page's lifetime.  See
        # class docstring for the invalidation rule.
        self._prediction_cache: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left per-test-table pane + right two-tab (σ-ε | T*-ε) plot pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: per-test table + selection strip ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        table_group = self._create_group_box("Per-Test Metrics")
        tg = QVBoxLayout(table_group)
        self._build_table(tg)
        lp.addWidget(table_group, stretch=1)

        self._selection_label = QLabel(
            "Select a test row, then click Compute to run the forward "
            "solver and render predictions."
        )
        self._selection_label.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        self._selection_label.setWordWrap(True)
        lp.addWidget(self._selection_label)

        # Forward-solver knobs.  ``n_eval`` is the canonical source of
        # truth for the dense-output grid size across BOTH forward
        # workflows — the per-test solve here AND the synthetic-rate
        # solve on Page 10.  Page 10 reads the value back out of
        # ``state.calibration_config_form_data`` at Compute time (the
        # form-data dict is the wizard-wide bus for ontology-backed
        # config knobs).  Pinned via ``dyn:hasForwardEvalPoints`` in
        # the activity TTL so re-export reproduces the same dense-
        # output grid.
        param_group = self._create_group_box("Forward Solver Parameters")
        pg = QFormLayout(param_group)
        self._n_eval_input = QSpinBox()
        self._n_eval_input.setRange(50, 10000)
        self._n_eval_input.setSingleStep(100)
        self._n_eval_input.setValue(1000)
        self._n_eval_input.setToolTip(
            "Dense-output evaluation points per forward-solver run.  "
            "Used by this page's per-test solve AND by Page 10's "
            "synthetic-rate sweep.  Total MAT_224 rows in "
            "mat224_table1.csv = N_rates × this value.  Pinned in "
            "the calibration activity TTL via "
            "dyn:hasForwardEvalPoints so re-export reproduces the "
            "same card."
        )
        self._n_eval_input.valueChanged.connect(self._on_n_eval_changed)
        pg.addRow("Evaluation points (n_eval):", self._n_eval_input)
        lp.addWidget(param_group)

        # Compute button — explicit gesture for the ODE solve.  Same
        # pattern as Pages 7 (Model Browser) and 10 (Forward
        # Predictions): heavy operations are user-triggered, never
        # auto-fire on row click.  Disabled until a row is picked
        # and re-enabled after each Compute so the user always knows
        # whether the action is available.
        btn_row = QHBoxLayout()
        self._compute_btn = QPushButton("Compute")
        self._compute_btn.setToolTip(
            "Run constitutive_predict for the selected test along its "
            "measured strain-rate profile.  Result is cached for the "
            "wizard's lifetime, so re-clicking the same test is "
            "instant."
        )
        self._compute_btn.setEnabled(False)
        self._compute_btn.clicked.connect(self._on_compute_clicked)
        btn_row.addWidget(self._compute_btn)
        btn_row.addStretch()
        lp.addLayout(btn_row)

        splitter.addWidget(left_pane)

        # ── Right pane: two tabs — σ vs ε, T* vs ε ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        self._tab_widget = QTabWidget()
        self._sigma_plot = self._create_plot(
            tab_widget=self._tab_widget, tab_name="σ vs ε",
        )
        self._tstar_plot = self._create_plot(
            tab_widget=self._tab_widget, tab_name="T* vs ε",
        )
        rp.addWidget(self._tab_widget, stretch=1)

        splitter.addWidget(right_pane)

        # 40 / 60 split — same allocation as Page 8.
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([440, 660])

        self._add_status_area()

    def _build_table(self, layout: QVBoxLayout) -> None:
        """Per-test metrics table — single-row selection enables Compute.

        Same 7-column schema as Pages 5 / 6 / 8 for visual continuity.
        Row click no longer drives the solver — see
        :meth:`_on_row_changed` (cheap selection / cache preview) and
        :meth:`_on_compute_clicked` (heavy ODE integration).
        Sorting toggled off during the insert loop to dodge Qt's
        only-1-row-survives bug.
        """
        cols = ["Test ID", "RMSE", "NRMSE", "CCC", "Mean Bias", "rho_e", "Adequacy"]
        self._table = QTableWidget(0, len(cols))
        self._table.setHorizontalHeaderLabels(cols)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setSortingEnabled(False)
        # currentCellChanged fires for row *and* column moves; filter
        # to row changes in the handler.
        self._table.currentCellChanged.connect(self._on_row_changed)
        layout.addWidget(self._table)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Populate the table from state and auto-select row 0.

        Auto-selecting row 0 only highlights the row — it does NOT
        trigger a solve.  The user clicks Compute when they're
        ready to wait on the ODE integration.
        """
        # Restore n_eval from state if a prior visit (or Page 10's
        # legacy path) already pinned a value — keeps the widget
        # consistent with what the activity TTL will emit.
        self._restore_n_eval_from_state()
        if not self.state.has_training_result():
            return
        assessment = self._resolve_assessment()
        if not assessment:
            return
        per_test = assessment.get("per_test", [])
        self._populate_table(per_test)
        if per_test:
            self._table.setCurrentCell(0, 0)

    def _restore_n_eval_from_state(self) -> None:
        """Sync the QSpinBox with any value already on state.

        ``state.calibration_config_form_data[…#hasForwardEvalPoints]``
        is the wizard-wide source of truth for the dense-output
        grid size.  When a prior page (or a re-entered Export flow)
        already wrote a value there, mirror it into the widget so
        the user doesn't see the default ``1000`` after revisiting
        with a different value pinned.
        """
        if self._n_eval_input is None:
            return
        cfg = self.state.calibration_config_form_data
        if not cfg:
            return
        key = f"{DYN_NS}hasForwardEvalPoints"
        value = cfg.get(key)
        if value is None:
            return
        try:
            ival = int(value)
        except (TypeError, ValueError):
            return
        # ``setValue`` clamps silently to ``setRange`` — defensive
        # against out-of-range values from corrupt state.
        self._n_eval_input.setValue(ival)

    def _on_n_eval_changed(self, value: int) -> None:
        """Mirror the QSpinBox value into ``state.calibration_config_form_data``.

        Keeps the form-data dict in lock-step with the widget so
        Page 10's Compute button (and the activity TTL writer's
        ``dyn:hasForwardEvalPoints`` emission) always sees the
        latest value, no matter which page the user is on.  Eager
        dict init handles the case where the form was never filled.
        """
        if self.state.calibration_config_form_data is None:
            self.state.calibration_config_form_data = {}
        self.state.calibration_config_form_data[
            f"{DYN_NS}hasForwardEvalPoints"
        ] = int(value)

    def _resolve_assessment(self) -> dict | None:
        """Single-seed → ensemble median-seed fallback, same as Pages 5 / 6 / 8."""
        if self.state.assessment:
            return self.state.assessment
        result = self.state.training_result
        if not (
            hasattr(result, "median_seed_index")
            and hasattr(result, "seed_results")
        ):
            return None
        try:
            return result.seed_results[result.median_seed_index].assessment
        except (IndexError, AttributeError):
            return None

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
    # Population
    # ------------------------------------------------------------------

    def _populate_table(self, per_test: list[dict]) -> None:
        """Fill the table from a per-test metric list.

        Caches the list on ``self._per_test_cache`` parallel to the
        rows so the selection handler can look up the active test's
        dict by row index — same idiom as Pages 6 and 8.
        """
        self._per_test_cache = list(per_test)
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        for test_metrics in per_test:
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(
                row, 0, QTableWidgetItem(test_metrics.get("test_id", ""))
            )
            self._table.setItem(
                row, 1, QTableWidgetItem(f"{test_metrics.get('RMSE', 0):.2f}")
            )
            self._table.setItem(
                row, 2, QTableWidgetItem(f"{test_metrics.get('NRMSE', 0):.4f}")
            )
            self._table.setItem(
                row, 3, QTableWidgetItem(f"{test_metrics.get('CCC', 0):.4f}")
            )
            self._table.setItem(
                row, 4, QTableWidgetItem(f"{test_metrics.get('mean_bias', 0):.2f}")
            )
            self._table.setItem(
                row, 5, QTableWidgetItem(f"{test_metrics.get('rho_e', 0):.3f}")
            )
            self._table.setItem(
                row, 6,
                QTableWidgetItem(f"{test_metrics.get('adequacy_ratio', 0):.3f}"),
            )
        self._table.resizeColumnsToContents()
        self._table.setSortingEnabled(True)

    # ------------------------------------------------------------------
    # Selection → solve + render
    # ------------------------------------------------------------------

    def _on_row_changed(
        self,
        current_row: int,
        current_col: int,
        previous_row: int,
        previous_col: int,
    ) -> None:
        """Highlight the selected test; render from cache if hit, else clear plots.

        Row selection no longer triggers the forward solver — that
        was the source of mid-wizard hangs on first-click tests
        (~seconds of ODE work per row).  The pattern now mirrors
        Page 7 (Model Browser) and Page 10 (Forward Predictions):
        cheap selection feedback on row click, heavy work behind an
        explicit Compute button.

        - Cached test → render immediately from cache + label as
          "(cached)".
        - Uncached test → clear plots, prompt to click Compute.
        """
        if current_row == previous_row:
            return
        if current_row < 0:
            if self._compute_btn is not None:
                self._compute_btn.setEnabled(False)
            return
        try:
            metrics = self._per_test_cache[current_row]
        except IndexError:
            if self._compute_btn is not None:
                self._compute_btn.setEnabled(False)
            return

        if self._compute_btn is not None:
            self._compute_btn.setEnabled(True)

        test_id = metrics.get("test_id", "")
        cached = self._prediction_cache.get(test_id)
        if cached is not None:
            test = self._find_test(test_id)
            if test is None:
                self._update_selection_label(
                    metrics, suffix=" — test not in dataset",
                )
                return
            mask = test.w_point > 0
            self._update_selection_label(metrics, suffix=" (cached)")
            self._render_sigma(test, cached, mask)
            self._render_tstar(test, cached, mask)
            return

        # Uncached — clear plots and prompt for Compute.
        self._update_selection_label(
            metrics, suffix=" — click Compute to run the solver",
        )
        for plot in (self._sigma_plot, self._tstar_plot):
            if plot:
                plot.clear()
                plot.refresh()

    def _on_compute_clicked(self) -> None:
        """Run the forward solver for the currently selected test.

        Reads the selected row at click time so the Compute button
        always acts on what the user is looking at.  Solver call is
        synchronous; the GUI blocks for ~a few seconds per test on
        CPU, which matches the user's expectation when they
        explicitly asked for the work.
        """
        if self._table is None:
            return
        row = self._table.currentRow()
        if row < 0 or row >= len(self._per_test_cache):
            return
        metrics = self._per_test_cache[row]
        self._solve_and_render(metrics)

    def _solve_and_render(self, metrics: dict) -> None:
        """Locate the matching :class:`TestData`, run-or-reuse, refresh tabs.

        First selection of a test runs ``constitutive_predict``
        (~seconds); subsequent selections of the same test reuse the
        cached prediction so switching back and forth is instant.
        Cache is keyed by ``test_id`` and survives until
        :meth:`_clear_display` runs (typically wizard restart).
        """
        test_id = metrics.get("test_id", "")
        test = self._find_test(test_id)
        if test is None:
            self._update_selection_label(metrics, suffix=" — test not in dataset")
            for plot in (self._sigma_plot, self._tstar_plot):
                if plot:
                    plot.clear()
                    plot.refresh()
            return

        mask = test.w_point > 0
        if not mask.any():
            self._update_selection_label(metrics, suffix=" — no loading window")
            return

        cached = self._prediction_cache.get(test_id)
        if cached is not None:
            pred = cached
            self._update_selection_label(metrics, suffix=" (cached)")
            self._render_sigma(test, pred, mask)
            self._render_tstar(test, pred, mask)
            self.set_status(
                f"{test_id}: reused cached prediction "
                f"(max_strain={pred.strain[-1]:.4f}, "
                f"T*={pred.T_star[-1]:.4f})"
            )
            return

        try:
            import torch
            from scipy.interpolate import interp1d
            from dynamat.models.JC_PINN.forward.solver import constitutive_predict
            from dynamat.models.JC_PINN.forward.checkpoint import material_from_dataset
        except ImportError as e:
            self._update_selection_label(metrics, suffix=f" — import error: {e}")
            return

        network = self._resolve_network()
        if network is None:
            self._update_selection_label(metrics, suffix=" — no network in state")
            return

        try:
            try:
                device_t = next(network.parameters()).device
            except StopIteration:
                device_t = torch.device("cpu")
            device_str = str(device_t)

            t_start = float(test.time[mask][0])
            t_end = float(test.time[mask][-1])

            edot_fn = interp1d(
                test.time, test.strain_rate,
                kind="linear", fill_value=0.0, bounds_error=False,
            )
            material = material_from_dataset(self.state.dataset)
            network.eval()

            self.set_status(f"{test_id}: solving forward ODE …")
            n_eval = int(self._n_eval_input.value()) if self._n_eval_input else 1000
            pred = constitutive_predict(
                network=network,
                strain_rate_profile=edot_fn,
                material=material,
                t_span=(t_start, t_end),
                T0=float(material.T_room),
                n_eval=n_eval,
                device=device_str,
            )
        except Exception as e:
            logger.warning("Forward solve failed for %s: %s", test_id, e)
            self._update_selection_label(metrics, suffix=f" — solve error: {e}")
            for plot in (self._sigma_plot, self._tstar_plot):
                if plot:
                    plot.clear()
                    plot.refresh()
            return

        self._prediction_cache[test_id] = pred
        self._update_selection_label(metrics)
        self._render_sigma(test, pred, mask)
        self._render_tstar(test, pred, mask)
        self.set_status(
            f"{test_id}: forward solve status={pred.solve_status}, "
            f"max_strain={pred.strain[-1]:.4f}, "
            f"T*={pred.T_star[-1]:.4f}"
        )

    def _find_test(self, test_id: str):
        """Locate a test in ``state.dataset.tests`` by id, ``None`` on miss."""
        if not self.state.dataset:
            return None
        for test in self.state.dataset.tests:
            if test.test_id == test_id:
                return test
        return None

    def _update_selection_label(self, metrics: dict, *, suffix: str = "") -> None:
        """White-text info strip with headline metrics + optional suffix."""
        test_id = metrics.get("test_id", "?")
        ccc = metrics.get("CCC")
        rmse = metrics.get("RMSE")
        bits = [f"Selected: {test_id}"]
        if ccc is not None:
            bits.append(f"CCC={ccc:.3f}")
        if rmse is not None:
            bits.append(f"RMSE={rmse:.2f} MPa")
        text = "  ·  ".join(bits) + suffix
        self._selection_label.setText(text)
        self._selection_label.setStyleSheet("color: white; padding: 4px;")

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_sigma(self, test, pred, mask: np.ndarray) -> None:
        """σ vs ε — observed line (faint grey) behind the forward NN line."""
        plot = self._sigma_plot
        if plot is None:
            return
        plot.clear()
        try:
            specs = [
                TraceSpec(
                    x=test.strain[mask], y=test.stress[mask],
                    label="Observed",
                    style={
                        "color": "#888888", "linestyle": "-",
                        "linewidth": 1.0, "alpha": 0.7,
                    },
                ),
                TraceSpec(
                    x=pred.strain, y=pred.stress,
                    label="Forward (NN)",
                    style={"color": "#1f77b4", "linestyle": "-", "linewidth": 1.5},
                ),
            ]
            plot.plot_traces(specs)
            plot.set_title(f"Forward Validation — {test.test_id}")
            plot.set_xlabel("Strain")
            plot.set_ylabel("Stress (MPa)")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to render σ panel: %s", e)

    def _render_tstar(self, test, pred, mask: np.ndarray) -> None:
        """T* vs ε — test-data T* underlay + forward T* overlay."""
        plot = self._tstar_plot
        if plot is None:
            return
        plot.clear()
        try:
            specs = [
                TraceSpec(
                    x=test.strain[mask], y=test.T_star[mask],
                    label="Test data T*",
                    style={
                        "color": "#000000", "linestyle": "-",
                        "linewidth": 1.0, "alpha": 0.5,
                    },
                ),
                TraceSpec(
                    x=pred.strain, y=pred.T_star,
                    label="Forward T*",
                    style={"color": "#d62728", "linestyle": "-", "linewidth": 1.5},
                ),
            ]
            plot.plot_traces(specs)
            plot.set_title(f"T* — {test.test_id}")
            plot.set_xlabel("Strain")
            plot.set_ylabel("T*")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to render T* panel: %s", e)

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Informational page — always allow advancing.

        Per-test prediction cache is **kept** across navigation so
        re-visiting tests stays instant and no pre-save work is
        lost — earlier versions evicted the cache here, but for
        ensembles that meant the user re-solved every test every
        time they navigated back and forth.  Memory pressure for
        large ensembles is the right concern but will be addressed
        by lazy seed loading from disk, not by mid-wizard eviction
        of already-computed user-visible work.  Cache is released
        on :meth:`_clear_display` (wizard restart) only.
        """
        return True

    def _clear_display(self) -> None:
        """Reset table, label, button, plots, and caches after a restart."""
        if self._table:
            self._table.setRowCount(0)
        if self._selection_label:
            self._selection_label.setText(
                "Select a test row, then click Compute to run the "
                "forward solver and render predictions."
            )
            self._selection_label.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )
        if self._compute_btn is not None:
            self._compute_btn.setEnabled(False)
        for plot in (self._sigma_plot, self._tstar_plot):
            if plot:
                plot.clear()
        self._per_test_cache = []
        self._prediction_cache = {}
