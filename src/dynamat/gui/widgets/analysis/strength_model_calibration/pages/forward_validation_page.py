"""Forward Validation Page — per-test forward-solver predictions.

Role
----
Page 11 of the Strength-Model Calibration Wizard.  Mirrors notebook cell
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
:class:`CalibrationDataset.tests` + the trained network(s) on
``state.training_result``.  On an ensemble's Ensemble row the solve
runs **once per aggregated member** and the rendered trace is the
pointwise median across the member predictions (with a p25–p75 band)
— the strain trajectory is prescribed by the test's measured rate
profile, so it is identical across members and the per-point
statistics are well defined (same construction as
:class:`EnsemblePredictor` Mode 2).  Per-seed rows solve that seed's
network alone.

Related Modules
---------------
- :mod:`.forward_predictions_page` — Page 10; the synthetic-rate
  counterpart that runs the same solver at fixed rates rather than
  along measured trajectories.
- :mod:`dynamat.models.calibration.pinn.forward.solver` —
  :func:`constitutive_predict` is the ODE backend.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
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
    QAbstractItemView, QHBoxLayout, QLabel, QPushButton, QSplitter,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import TraceSpec
from ..widgets.model_browser_widget import ModelBrowserWidget
from ._metric_table import (
    TABLE_METRICS, metric_cell_item, metrics_at, tag_row_index,
)

# Per-test forward-solver dense-output grid size.  Hardcoded
# constant — the per-test forward solve is a plot-only consumer
# (no on-disk artefacts to reproduce), so it doesn't need an
# ontology-pinned QSpinBox like Page 10's synthetic-rate sweep
# does.  500 is the historical value tuned to render smooth σ-ε
# / T* curves without dragging the per-row Compute click out
# beyond a couple of seconds on CPU.
_PER_TEST_N_EVAL: int = 500

logger = logging.getLogger(__name__)


class _EnsembleForwardPrediction:
    """Pointwise aggregate of N member forward predictions.

    Duck-types the fields the render + status paths read off a single
    ``constitutive_predict`` result (``strain`` / ``stress`` /
    ``T_star`` / ``solve_status``), plus the p25/p75 envelopes the
    ensemble render draws as a band.  The strain grid is taken from
    the first member: the trajectory is prescribed by the test's
    measured rate profile, so every member integrates the same
    strain(t) and the per-point statistics are well defined — the
    same construction :class:`EnsemblePredictor` Mode 2 relies on.
    """

    def __init__(self, preds: list) -> None:
        stress = np.stack([np.asarray(p.stress, dtype=float) for p in preds])
        tstar = np.stack([np.asarray(p.T_star, dtype=float) for p in preds])
        self.strain = np.asarray(preds[0].strain, dtype=float)
        self.stress = np.median(stress, axis=0)
        self.stress_p25 = np.percentile(stress, 25, axis=0)
        self.stress_p75 = np.percentile(stress, 75, axis=0)
        self.T_star = np.median(tstar, axis=0)
        self.T_star_p25 = np.percentile(tstar, 25, axis=0)
        self.T_star_p75 = np.percentile(tstar, 75, axis=0)
        self.n_members = len(preds)
        statuses = {str(getattr(p, "solve_status", "?")) for p in preds}
        self.solve_status = (
            f"median of {self.n_members} members "
            f"({', '.join(sorted(statuses))})"
        )


def _aggregate_predictions(preds: list) -> _EnsembleForwardPrediction:
    """Median + IQR envelope across member forward predictions."""
    return _EnsembleForwardPrediction(preds)


class ForwardValidationPage(BaseWizardPage):
    """Per-test forward-solver predictions linked to a test-metrics table.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.assessment`` for the
        per-test table (cross-seed EnsembleAssessor medians on the
        Ensemble row), ``state.dataset`` for the test arrays +
        material properties, and ``state.training_result`` for the
        network(s).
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
        self._tab_widget: QTabWidget | None = None
        self._sigma_plot = None
        self._tstar_plot = None
        self._per_test_cache: list[dict] = []
        # test_id → ConstitutivePredictionResult.  Filled by explicit
        # Compute clicks; persists for the page's lifetime.  See
        # class docstring for the invalidation rule.
        self._prediction_cache: dict[str, Any] = {}
        # Shared model browser — hidden on single-seed runs.  Picking
        # a different model wipes the prediction cache so the per-test
        # ODE solve runs against the active model.
        self._browser: ModelBrowserWidget | None = None
        self._browser_group: Any = None

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Hide the Compute button when browsing a past run.

        Per-test forward solves are cached on the loaded artefacts;
        recomputing along measured rate profiles would overwrite that
        cache.
        """
        return [self._compute_btn] if self._compute_btn is not None else []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left per-test-table pane + right two-tab (σ-ε | T*-ε) plot pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: model browser + per-test table + selection strip ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        # Model browser — first on the left for ensemble runs.
        # Picking a different model wipes the prediction cache so
        # the next Compute runs against the freshly-selected network.
        self._browser_group = self._create_group_box("Available Models")
        bg = QVBoxLayout(self._browser_group)
        self._browser = ModelBrowserWidget(self.state)
        self._browser.model_selected.connect(self._on_model_selected)
        bg.addWidget(self._browser)
        lp.addWidget(self._browser_group)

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
        """Toggle browser visibility + populate the table.

        Auto-selecting row 0 only highlights the row — it does NOT
        trigger a solve.  The user clicks Compute when they're
        ready to wait on the ODE integration.
        """
        if not self.state.has_training_result():
            return
        if self._browser_group is not None:
            self._browser_group.setVisible(self.state.is_ensemble())
        if self.state.is_ensemble() and self._browser is not None:
            self._browser.populate()
        assessment = self._resolve_assessment()
        if not assessment:
            return
        per_test = assessment.get("per_test", [])
        self._populate_table(per_test)
        if per_test:
            self._table.setCurrentCell(0, 0)

    def _on_model_selected(self, model_id) -> None:
        """Wipe per-test prediction cache + plots on model change.

        ODE solves are too heavy to fire on row click — clearing the
        cache forces the next Compute to re-run against the
        freshly-selected network instead of serving stale results
        from a different seed.
        """
        del model_id  # state.selected_model_id is the read source
        self._prediction_cache = {}
        for plot in (self._sigma_plot, self._tstar_plot):
            if plot:
                plot.clear()
                plot.refresh()

    def _resolve_assessment(self) -> dict | None:
        """Selection-aware: ensemble row → EnsembleAssessor; per-seed → seed.

        - Single-seed: ``state.assessment``.
        - Ensemble + per-seed row: that seed's assessment.
        - Ensemble + Ensemble (median) row: cross-seed median + IQR
          from :class:`EnsembleAssessor`.

        The ensemble-row test goes through
        :meth:`CalibrationState.is_ensemble_row_selected` rather than
        comparing the sentinel here, so the rule lives in one place.
        """
        if not self.state.is_ensemble():
            return self.state.assessment
        if self.state.is_ensemble_row_selected():
            return self.state.get_ensemble_assessment()
        sel = self.state.selected_model_id
        if isinstance(sel, int):
            try:
                return self.state.training_result.seed_results[sel].assessment
            except (IndexError, AttributeError):
                return None
        return self.state.get_ensemble_assessment()

    def _resolve_network(self):
        """Selection-aware network resolver for the per-test ODE solve.

        - Single-seed: lone ``TrainingResult.network``.
        - Ensemble + per-seed row: that seed's network.
        - Ensemble + Ensemble row: the *median* seed's network — but
          the solve path never asks for it there:
          :meth:`_solve_and_render` routes the Ensemble row through
          :meth:`_resolve_member_networks` and aggregates.  The
          median-seed answer survives only as a defensive fallback.

        Active-seed resolution delegates to
        :meth:`CalibrationState.active_seed_index`.
        """
        result = self.state.training_result
        if result is None:
            return None
        if not self.state.is_ensemble():
            return getattr(result, "network", None)
        seed_idx = self.state.active_seed_index()
        if seed_idx is None:
            return None
        try:
            sr = result.seed_results[seed_idx]
        except (IndexError, AttributeError):
            return None
        tr = getattr(sr, "training_result", None)
        return getattr(tr, "network", None) if tr else None

    def _resolve_member_networks(self) -> list:
        """Every aggregated member's network, for the Ensemble-row solve.

        The stage-matched subset (``aggregated_seed_indices``) — the
        same members the card's consensus describes — falling back to
        every member for results predating the stage bookkeeping.
        Members without a loaded network are skipped with a warning
        rather than failing the whole solve.
        """
        result = self.state.training_result
        seed_results = getattr(result, "seed_results", None) or []
        idx = (
            getattr(result, "aggregated_seed_indices", None)
            or list(range(len(seed_results)))
        )
        networks = []
        for i in idx:
            try:
                sr = seed_results[i]
            except (IndexError, TypeError):
                continue
            network = getattr(
                getattr(sr, "training_result", None), "network", None,
            )
            if network is None:
                logger.warning(
                    "Ensemble member %d has no loaded network; skipped in "
                    "the forward solve.", i,
                )
                continue
            networks.append(network)
        return networks

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _populate_table(self, per_test: list[dict]) -> None:
        """Fill the table — cells switch shape based on assessment source.

        Caches the per-test list in populate order and stamps each
        row's cache index onto its Test ID cell via
        :func:`tag_row_index` — the table sorts, so row number is
        not a usable cache key.  Ensemble + Ensemble-row selection
        formats each cell as ``"<median> ± <iqr>"``; single-seed /
        per-seed rows use bare values.  Cell schema + format
        dispatch live in :mod:`._metric_table` (shared with Pages
        5 / 6), which also attaches the numeric sort key so header
        sorts compare floats and not the formatted strings.
        """
        self._per_test_cache = list(per_test)
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        ensemble_mode = self.state.is_ensemble_row_selected()
        for idx, test_metrics in enumerate(per_test):
            row = self._table.rowCount()
            self._table.insertRow(row)
            self._table.setItem(
                row, 0, tag_row_index(
                    QTableWidgetItem(test_metrics.get("test_id", "")), idx,
                ),
            )
            for col_offset, (field, fmt) in enumerate(TABLE_METRICS):
                self._table.setItem(
                    row, col_offset + 1,
                    metric_cell_item(test_metrics, field, fmt, ensemble_mode),
                )
        self._table.resizeColumnsToContents()
        self._table.setSortingEnabled(True)
        # Explicit, so the landing order is a stated choice (and
        # matches Pages 5 / 6) rather than Qt's implicit sort by the
        # indicator column when sorting flips on.
        self._table.sortItems(0, Qt.SortOrder.AscendingOrder)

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

        The metrics row comes from :func:`metrics_at`, not from
        ``current_row`` — the table sorts, so the row number is not
        the cache position.
        """
        if current_row == previous_row:
            return
        metrics = metrics_at(self._table, current_row, self._per_test_cache)
        if metrics is None:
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
        metrics = metrics_at(
            self._table, self._table.currentRow(), self._per_test_cache,
        )
        if metrics is None:
            return
        self._solve_and_render(metrics)

    def _solve_and_render(self, metrics: dict) -> None:
        """Locate the matching :class:`TestData`, run-or-reuse, refresh tabs.

        First selection of a test runs ``constitutive_predict``
        (~seconds); subsequent selections of the same test reuse the
        cached prediction so switching back and forth is instant.
        On the Ensemble row the solve runs once per aggregated member
        (N × ~seconds, behind the explicit Compute click with a
        per-member status line) and caches the pointwise aggregate;
        ``_on_model_selected`` wipes the cache on any row change, so
        an aggregate is never served to a per-seed view or vice versa.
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
            from dynamat.models.calibration.pinn.forward.solver import constitutive_predict
            from dynamat.models.calibration.pinn.forward.checkpoint import material_from_dataset
        except ImportError as e:
            self._update_selection_label(metrics, suffix=f" — import error: {e}")
            return

        ensemble_row = (
            self.state.is_ensemble() and self.state.is_ensemble_row_selected()
        )
        if ensemble_row:
            networks = self._resolve_member_networks()
            if not networks:
                self._update_selection_label(
                    metrics, suffix=" — no member networks in state",
                )
                return
        else:
            network = self._resolve_network()
            if network is None:
                self._update_selection_label(
                    metrics, suffix=" — no network in state",
                )
                return
            networks = [network]

        try:
            t_start = float(test.time[mask][0])
            t_end = float(test.time[mask][-1])

            edot_fn = interp1d(
                test.time, test.strain_rate,
                kind="linear", fill_value=0.0, bounds_error=False,
            )
            material = material_from_dataset(self.state.dataset)

            preds = []
            for k, net in enumerate(networks):
                try:
                    device_t = next(net.parameters()).device
                except StopIteration:
                    device_t = torch.device("cpu")
                net.eval()
                self.set_status(
                    f"{test_id}: solving forward ODE "
                    + (f"(member {k + 1}/{len(networks)}) …"
                       if len(networks) > 1 else "…")
                )
                preds.append(constitutive_predict(
                    network=net,
                    strain_rate_profile=edot_fn,
                    material=material,
                    t_span=(t_start, t_end),
                    T0=float(material.T_room),
                    n_eval=_PER_TEST_N_EVAL,
                    device=str(device_t),
                ))
            pred = preds[0] if len(preds) == 1 else _aggregate_predictions(preds)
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
        """σ vs ε — observed line (faint grey) behind the forward NN line.

        An ensemble aggregate (``pred.n_members`` present) draws the
        pointwise median with its p25–p75 envelope as two thin dashed
        lines — line traces rather than a fill so the render stays
        portable across the matplotlib / plotly backends.
        """
        plot = self._sigma_plot
        if plot is None:
            return
        plot.clear()
        try:
            n_members = getattr(pred, "n_members", None)
            forward_label = (
                f"Forward (ensemble median NN, N={n_members})"
                if n_members else "Forward (NN)"
            )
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
                    label=forward_label,
                    style={"color": "#1f77b4", "linestyle": "-", "linewidth": 1.5},
                ),
            ]
            if n_members:
                band = {
                    "color": "#1f77b4", "linestyle": "--",
                    "linewidth": 0.8, "alpha": 0.6,
                }
                specs.append(TraceSpec(
                    x=pred.strain, y=pred.stress_p25,
                    label="p25–p75 band", style=band,
                ))
                specs.append(TraceSpec(
                    x=pred.strain, y=pred.stress_p75,
                    label="_p75", style=band,
                ))
            plot.plot_traces(specs)
            plot.set_title(f"Forward Validation — {test.test_id}")
            plot.set_xlabel("Strain")
            plot.set_ylabel("Stress (MPa)")
            plot.enable_grid()
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to render σ panel: %s", e)

    def _render_tstar(self, test, pred, mask: np.ndarray) -> None:
        """T* vs ε — test-data T* underlay + forward T* overlay.

        Same ensemble treatment as :meth:`_render_sigma`: median line
        plus a p25–p75 dashed envelope when the prediction is an
        aggregate.  The band is genuinely informative here — T* is
        driven by each member's own σ through the adiabatic term, so
        member spread in stress becomes member spread in temperature.
        """
        plot = self._tstar_plot
        if plot is None:
            return
        plot.clear()
        try:
            n_members = getattr(pred, "n_members", None)
            forward_label = (
                f"Forward T* (ensemble median, N={n_members})"
                if n_members else "Forward T*"
            )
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
                    label=forward_label,
                    style={"color": "#d62728", "linestyle": "-", "linewidth": 1.5},
                ),
            ]
            if n_members:
                band = {
                    "color": "#d62728", "linestyle": "--",
                    "linewidth": 0.8, "alpha": 0.6,
                }
                specs.append(TraceSpec(
                    x=pred.strain, y=pred.T_star_p25,
                    label="p25–p75 band", style=band,
                ))
                specs.append(TraceSpec(
                    x=pred.strain, y=pred.T_star_p75,
                    label="_p75", style=band,
                ))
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
        if self._browser is not None:
            self._browser.clear()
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
