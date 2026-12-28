"""Forward Predictions Page — synthetic-rate trajectories.

Role
----
Page 10 of the Strength-Model Calibration Wizard.  Mirrors the trajectory
half of notebook cells ``28`` / ``29`` (Section 8 first half): runs
the constitutive ODE solver at a fixed set of synthetic strain rates
spanning the dataset's rate envelope and plots the three resulting
trajectory views (stress-strain, stress vs time, adiabatic heating).

Heavy compared to the residual / surface pages — one ODE integration
per rate, ~7 rates typical — so the work is button-gated rather than
auto-triggered on page entry.  The user clicks **Compute
Predictions** once and the three plots populate.

The cached predictions are written through to
:attr:`CalibrationState.forward_predictions`; the Export page (Page
12) reads them at write time to emit the MAT_224 tabulation CSVs.
This page no longer writes artefacts itself — every export goes
through the single write-time gate on the Export page.

Rate range is auto-detected from the dataset's per-test mean rates,
rounded to a configurable ``RATE_STEP`` (default 500/s).  The user
can override the step and the target plastic strain via the form
fields up top before clicking Compute.

**Diagnostics** run on the same cached predictions and fill the block
directly under the Compute button, in the left pane: a per-strain-band
rate-monotonicity table (with the max inversion depth in MPa, because
counts alone conflate a 100 MPa defect with a rounding-level one), the
rate spread at ε ≈ 0.15, and — only when something inverted — a
counterfactual verdict naming the component carrying it.  A MAT_224
table that inverts in rate is physically nonsensical for LS-DYNA to
read, and the σ-ε plot hides it: runs 008-013 inverted at 3-7 of 6-7
strain levels with nothing visible on the plots
(``docs/SS316_PINN_CAMPAIGN.md`` §3).  They were a fourth tab beside
those plots, which framed them as one more view to go and look at;
under the button that produces them they are the button's result, and
stay readable while a plot is on screen.

**Cache lifetime.**  A solve survives leaving the page.  The cache is
invalidated by the things that actually make it wrong — a different
checkpoint (:meth:`ForwardPredictionsPage._on_checkpoint_changed`), a
different ensemble member
(:meth:`ForwardPredictionsPage._on_model_selected`), a re-train
(:meth:`CalibrationState.reset_from_training`), or a wizard restart,
which swaps the state object outright — and by nothing else.  Page
entry used to clear it too, via ``_clear_display``, so navigating
Back past this page and forward again threw away a solve nothing had
invalidated while leaving ``dyn:hasForwardCheckpoint`` pinned; the
run then reached the Export page's "Forward Predictions Not
Computed" confirm and shipped a card naming a checkpoint with no
``mat224/`` beside it.  ``_clear_display`` is now display-only and
:meth:`ForwardPredictionsPage._restore_cached_sweep` repaints from
whatever survived.

Ontology Terms
--------------
- ``dyn:hasForwardCheckpoint`` — short stage tag (``"best_data"``,
  ``"final"``, …) of the checkpoint the sweep evaluated.  Pinned onto
  ``state.calibration_config_form_data`` at Compute time; the Export
  page compares it against ``dyn:hasExportSnapshot`` to keep the
  tabulated surrogate and the parameter card on one network.
- ``dyn:hasExportSnapshot`` — read only, as the fallback seed for the
  checkpoint selector on a run that has not swept yet
  (:meth:`ForwardPredictionsPage._sync_checkpoint_combo`).  Written by
  the Export page's snapshot rebuild, never here.
- ``dyn:hasForwardEvalPoints`` — dense-output grid size per rate
  curve, pinned at Compute time alongside the checkpoint tag.

The values reach the graph through the Export page's writer; this
page only stamps them onto the form-data dict.  Everything else the
page consumes is in-memory state
(:class:`TrainingResult.network`, :class:`CalibrationDataset`), and
the cached predictions are picked up by the Export page for the
MAT_224 write.

Related Modules
---------------
- :mod:`.forward_validation_page` — Page 11; the per-test
  counterpart to this page's synthetic-rate view.
- :mod:`.export_page` — Page 12; consumes the cached
  ``state.forward_predictions`` to write the MAT_224 CSVs.
- :mod:`dynamat.models.calibration.pinn.forward.solver` —
  :func:`constitutive_predict` is the ODE backend.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`material_from_dataset` adapts the dataset into
  :class:`MaterialProperties`.
- :mod:`dynamat.gui.widgets.plotting.colormap_legend` —
  :class:`ColormapLegend` strip drives the rate encoding under each
  tab.
- :mod:`dynamat.models.calibration.pinn.assessment.run_battery` —
  :func:`band_monotonicity` / :func:`rate_spread` /
  :func:`counterfactual_attribution` compute every number in the
  Diagnostics block.

Public API
----------
- :class:`ForwardPredictionsPage`
"""

from __future__ import annotations

import copy
import logging
import math
from typing import Any

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFormLayout,
    QLabel, QProgressDialog, QPushButton, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage, guarded_slot
from ....plotting import ColormapLegend, TraceSpec
from ..constants import DYN_NS
from ..widgets.model_browser_widget import ModelBrowserWidget

logger = logging.getLogger(__name__)

#: (display label, checkpoint filename) choices for the forward sweep.
#: First entry is the default and preserves the page's historical
#: behaviour (best_data preferred).  Run 014 showed why the choice must
#: be user-visible: its best_data latched mid-Phase-2 in a degenerate
#: state (dead ε-branch, non-monotone rate dip) while its final
#: checkpoint was the campaign's first fully rate-monotone surface —
#: comparing runs requires sweeping a *chosen* checkpoint, not a
#: hardcoded one.
_CHECKPOINT_CHOICES: tuple[tuple[str, str], ...] = (
    ("Best data",                     "checkpoint_best_data.pt"),
    ("Final (LR annealed)",           "checkpoint_final.pt"),
    ("Best physics",                  "checkpoint_best_phys.pt"),
    ("Best clean (phase-3 monotone)", "checkpoint_best_clean.pt"),
    ("Phase 1 end (data only)",       "checkpoint_phase1_end.pt"),
    ("Phase 2 mid (ramp 50%)",        "checkpoint_phase2_mid.pt"),
    ("Phase 3 start (full weight)",   "checkpoint_phase3_start.pt"),
)

#: Short stage tag → ``_CHECKPOINT_CHOICES`` row index.  The tag is what
#: ``dyn:hasForwardCheckpoint`` / ``dyn:hasExportSnapshot`` carry; the
#: combo's item data is the filename, so the two need a translation to
#: sync the widget from wizard state.
_STAGE_TO_INDEX: dict[str, int] = {
    fname.removeprefix("checkpoint_").removesuffix(".pt"): idx
    for idx, (_label, fname) in enumerate(_CHECKPOINT_CHOICES)
}

#: Column headers of the per-band monotonicity table on the
#: Diagnostics block.  Depth in MPa is not optional: counts alone
#: conflate a 100 MPa defect with a rounding-level one, which is how
#: run 013's inversions were first under-read
#: (``docs/SS316_PINN_CAMPAIGN.md`` §3).
_BAND_HEADERS: tuple[str, ...] = (
    "Strain band", "Inverted / levels", "Max depth (MPa)", "at ε",
)

#: Strain at which the rate-spread line is read.  Mid-range, past the
#: equilibrium-gated data hole, and inside every rate curve the sweep
#: produces at the default target strain.
_SPREAD_STRAIN = 0.15

_DIAG_OK_STYLE = "color: #cccccc; padding: 4px;"
_DIAG_WARN_STYLE = "color: #ffb300; font-weight: bold; padding: 4px;"


class ForwardPredictionsPage(BaseWizardPage):
    """Synthetic-rate forward prediction preview.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.training_result`` for the
        trained network and ``state.dataset`` for the rate envelope +
        material properties.  Ensembles use the median seed's network,
        same fallback as Pages 5 / 6 / 7 / 8 / 9.  Writes cached
        predictions to ``state.forward_predictions`` for the Export
        page to pick up.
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
    _n_eval_input : QSpinBox
        Dense-output grid size handed to ``constitutive_predict`` as
        ``n_eval``.  Drives MAT_224 row count downstream
        (``mat224_table1.csv`` = N_rates × n_eval).  Default 1000;
        range 50-10000 mirrors the ``dyn:hasForwardEvalPoints``
        SHACL shape on :class:`dyn:CalibrationConfig`.  At Compute
        time the value is pinned to
        ``state.calibration_config_form_data`` so the TTL writer
        emits it on the activity for future regeneration.  This is
        the RDF-linked control; Page 11 (Forward Validation) uses
        a separate **hardcoded** ``n_eval`` for the per-test ODE
        solver since it's plot-only and not pinned in the ontology.
    _checkpoint_combo : QComboBox
        Which training snapshot the sweep evaluates
        (:data:`_CHECKPOINT_CHOICES`).  Pinned to
        ``state.calibration_config_form_data`` as
        ``dyn:hasForwardCheckpoint`` at Compute time, so the activity
        TTL records which checkpoint produced the MAT_224 export.
        Changing the selection clears the cached predictions — the
        sweep must be recomputed explicitly.  On page entry
        :meth:`_sync_checkpoint_combo` points it at the stage the run
        already names (that pin, else ``dyn:hasExportSnapshot``) rather
        than the historical hardcoded ``best_data``, so the surrogate
        and the parameter card default to one network.
    _rate_range_label : QLabel
        Read-only echo of the detected rates list after Compute, and of
        where the sweep's end rates or T0 leave the card's ranges
        (:meth:`_grid_range_notes`; it warns, the sweep still runs).
    _compute_btn : QPushButton
        Compute predictions (synchronous; ~seconds for ~7 rates).
        Spans the left pane — the page's one action.
    _plots : dict[str, BasePlotWidget]
        Three plot tabs keyed by plot id.  The diagnostics are tables
        and labels, not plots, and live in the left pane on
        :attr:`_band_table` / :attr:`_spread_label` /
        :attr:`_attribution_label`.
    _legends : dict[str, ColormapLegend]
        Plasma-colormap rate legend under each plot tab.
    _band_table : QTableWidget
        Per-strain-band rate-monotonicity verdict on the computed
        curves, with max inversion depth in MPa.
    _spread_label : QLabel
        One-line rate-ordering summary at ε ≈ 0.15.
    _attribution_label : QLabel
        Counterfactual verdict naming the component carrying each
        band's inversions; populated only when something inverted.
    _forward_network : SeparableNetwork or None
        Network the last sweep ran against, kept so the diagnostics
        pass describes the curves on screen without re-loading the
        checkpoint.
    _predictions : dict[int, Any]
        Local cache, kept in sync with
        ``state.forward_predictions``.  Populated by Compute; the
        Export page reads the state copy at write time.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Forward Predictions")
        self.setSubTitle(
            "Synthetic-rate forward trajectories.  Set the target "
            "strain and rate step, click Compute to populate the "
            "plots; the Export page writes the MAT_224 CSVs."
        )

        self._target_strain_input: QDoubleSpinBox | None = None
        self._rate_step_input: QSpinBox | None = None
        self._T0_input: QDoubleSpinBox | None = None
        self._n_eval_input: QSpinBox | None = None
        # Declared here as well as built in ``_setup_ui`` so
        # ``_selected_checkpoint_name`` has something to read on a page
        # whose UI has not been built yet.  QWizard builds page UIs
        # lazily, so ``_resolve_network`` could be reached first.
        self._checkpoint_combo: QComboBox | None = None
        self._rate_range_label: QLabel | None = None
        self._compute_btn: QPushButton | None = None
        self._plots: dict[str, Any] = {}
        self._legends: dict[str, ColormapLegend] = {}
        self._predictions: dict[int, Any] = {}
        # Shared model browser — hidden on single-seed runs.  Drives
        # ``_resolve_network`` and the status breadcrumb above the
        # plots; clicking Compute re-runs the solver against the
        # currently-selected model.
        self._browser: ModelBrowserWidget | None = None
        self._browser_group: Any = None
        # Worker slots — set by :meth:`_on_compute_predictions` for the
        # duration of a sweep, cleared in
        # :meth:`_on_forward_finished` / :meth:`_on_forward_error`.
        self._forward_worker: Any = None
        self._forward_progress_dialog: QProgressDialog | None = None
        self._forward_per_test_rates: Any = None
        self._forward_rates: list[int] = []
        self._forward_target_strain: float = 0.0
        self._forward_range_notes: list[str] = []
        # Diagnostics widgets + the network the last sweep ran
        # against (kept so the post-sweep monotonicity / attribution
        # pass doesn't re-load the checkpoint from disk).
        self._band_table: QTableWidget | None = None
        self._spread_label: QLabel | None = None
        self._attribution_label: QLabel | None = None
        self._forward_network: Any = None

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Hide Compute Predictions when browsing a past run.

        Forward predictions are loaded from the past run's artefacts;
        re-solving the ODE would overwrite the cached predictions.
        """
        return [self._compute_btn] if self._compute_btn is not None else []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left parameter / button pane + right three-tab rate-coded plot pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: model browser + parameters + buttons + rate echo ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        # Model browser — first on the left for ensemble runs.
        # Clicking a row updates ``state.selected_model_id`` which the
        # Compute handler reads via ``_resolve_network``.
        self._browser_group = self._create_group_box("Available Models")
        bg = QVBoxLayout(self._browser_group)
        self._browser = ModelBrowserWidget(self.state)
        self._browser.model_selected.connect(self._on_model_selected)
        bg.addWidget(self._browser)
        lp.addWidget(self._browser_group)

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

        # dyn:hasForwardEvalPoints — dense-output grid handed to
        # constitutive_predict.  Driver of the MAT_224 row count
        # (mat224_table1.csv = N_rates × n_eval).  Range mirrors the
        # SHACL shape on dyn:CalibrationConfig (50-10000); default
        # 1000 matches the pre-widget hardcoded value so existing
        # runs reproduce.  This is the RDF-linked control — Page 11
        # uses its own hardcoded value for the per-test forward
        # solver because that workflow is plot-only and not pinned
        # in the ontology.
        self._n_eval_input = QSpinBox()
        self._n_eval_input.setRange(50, 10000)
        self._n_eval_input.setSingleStep(100)
        self._n_eval_input.setValue(1000)
        self._n_eval_input.setToolTip(
            "Dense-output evaluation points per rate curve.  Total "
            "MAT_224 rows = N_rates × this value.  Pinned in the "
            "calibration activity TTL (dyn:hasForwardEvalPoints) so "
            "re-export reproduces the same card."
        )
        pg.addRow("Evaluation points (n_eval):", self._n_eval_input)

        # dyn:hasForwardCheckpoint — which training snapshot the sweep
        # (and therefore the MAT_224 export) evaluates.  Pinned on the
        # activity TTL at Compute time, same round-trip as n_eval.
        self._checkpoint_combo = QComboBox()
        for label, fname in _CHECKPOINT_CHOICES:
            self._checkpoint_combo.addItem(label, fname)
        self._checkpoint_combo.setToolTip(
            "Training snapshot to evaluate.  Opens on the stage this "
            "run already names — its pinned forward checkpoint, else "
            "the Export page's snapshot — so the tabulated curves and "
            "the parameter card describe one network by default.  "
            "'Best data' can latch mid-curriculum before the physics "
            "losses are ramped (see run 014); 'Final' is the fully "
            "annealed state.  A missing checkpoint file falls back to "
            "the in-memory (final-epoch) network with a status "
            "warning.  Pinned in the calibration activity TTL "
            "(dyn:hasForwardCheckpoint) at Compute time."
        )
        self._checkpoint_combo.currentIndexChanged.connect(
            self._on_checkpoint_changed
        )
        pg.addRow("Checkpoint:", self._checkpoint_combo)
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

        # Full pane width: it is the only action on the page, and the
        # diagnostics it fills sit directly underneath, so a
        # half-width button with dead space beside it read as one
        # control among several rather than the page's single verb.
        self._compute_btn = QPushButton("Compute Predictions")
        self._compute_btn.setToolTip(
            "Detect the dataset rate range, snap to the configured "
            "step, run constitutive_predict at each rate, then "
            "populate the three plots.  Cached on the wizard state "
            "for the Export page's MAT_224 write."
        )
        self._compute_btn.clicked.connect(self._on_compute_predictions)
        lp.addWidget(self._compute_btn)

        # ── Rate-monotonicity diagnostics, under the button ──
        # The MAT_224 tabulation this sweep feeds is read by LS-DYNA as
        # a material table; a rate inversion in it is a physical
        # nonsense the σ-ε plot hides (the curves overlap at the scale
        # the eye reads).  Runs 008-013 inverted at 3-7 of 6-7 strain
        # levels, always at low strain, and none of it was visible on
        # the plots.  It sat in a fourth tab beside them and read as a
        # peer view of the same sweep; on the left it reads as what it
        # is — the result of the button above it, in view while the
        # plots are.
        diag_group = self._create_group_box("Diagnostics")
        dl = QVBoxLayout(diag_group)
        self._band_table = QTableWidget(0, len(_BAND_HEADERS))
        self._band_table.setHorizontalHeaderLabels(list(_BAND_HEADERS))
        self._band_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )
        self._band_table.horizontalHeader().setStretchLastSection(True)
        self._band_table.setToolTip(
            "Per-strain-band rate monotonicity of the computed curves. "
            "A level is inverted when stress fails to rise with rate; "
            "depth is the largest drop below the running maximum."
        )
        dl.addWidget(self._band_table, stretch=1)
        self._spread_label = QLabel("Compute predictions to populate.")
        self._spread_label.setWordWrap(True)
        self._spread_label.setStyleSheet(_DIAG_OK_STYLE)
        dl.addWidget(self._spread_label)
        self._attribution_label = QLabel("")
        self._attribution_label.setWordWrap(True)
        self._attribution_label.setStyleSheet(_DIAG_OK_STYLE)
        dl.addWidget(self._attribution_label)
        lp.addWidget(diag_group, stretch=1)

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

        # 40 / 60 split — the left pane now carries the four-column
        # band table under the controls, where 35% clipped it; the
        # three rate-coded plots still get the wider canvas.
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([440, 660])

        self._add_status_area()

    # ------------------------------------------------------------------
    # Compute
    # ------------------------------------------------------------------

    @guarded_slot("Forward Sweep Failed", cleanup="_reset_forward_ui")
    def _on_compute_predictions(self) -> None:
        """Detect rate range, dispatch a parallel solver worker, drive UI.

        Form fields read once at click time so the user can adjust
        target strain / rate step / T₀ between clicks without the
        cached predictions interfering.  Predictions cache on
        ``self._predictions`` for the Export button.

        Replaces the earlier sequential-with-``processEvents`` loop
        (which froze the GUI thread between scipy solves) with a
        :class:`ForwardPredictionsWorker`, which integrates every rate
        as one fused ODE system and reports progress via Qt signals.
        The GUI thread is free for the duration of the sweep.

        Guarded: an exception escaping a Qt slot is fatal to the
        process, and this one is reachable with a completed training
        run sitting unexported in wizard state.  A stale-name bug here
        once took the whole wizard down on every click; a dialog the
        user can dismiss keeps the run recoverable.
        """
        if not self.state.has_training_result():
            self.show_warning("No Results", "No training results in state yet.")
            return
        if not self.state.dataset or not self.state.dataset.tests:
            self.show_warning("No Dataset", "Dataset not loaded.")
            return

        try:
            import torch
            from dynamat.models.calibration.pinn.forward.checkpoint import material_from_dataset
        except ImportError as e:
            self.show_warning(
                "Dependencies Missing",
                f"Could not import PyTorch / PINN modules: {e}",
            )
            return

        networks, representative = self._resolve_sweep_networks()
        if not networks:
            self.show_warning(
                "No Network",
                "Could not resolve a trained network from state.",
            )
            return

        # ── Snap dataset rate range to the step grid ──
        rate_step = int(self._rate_step_input.value())
        target_strain = float(self._target_strain_input.value())
        T0 = float(self._T0_input.value())
        n_eval = int(self._n_eval_input.value())

        # Pin the ontology-backed n_eval on the form-data dict so the
        # TTL writer emits ``dyn:hasForwardEvalPoints`` on the
        # CalibrationConfig BNode at Export time.  Keyed by full URI
        # to match the form-data convention every other config
        # property uses.  Eager dict init handles the case where the
        # config form was never filled (calibration_config_form_data
        # may be None on a fresh wizard until Page 2 runs).
        if self.state.calibration_config_form_data is None:
            self.state.calibration_config_form_data = {}
        self.state.calibration_config_form_data[
            f"{DYN_NS}hasForwardEvalPoints"
        ] = n_eval
        # Pin the checkpoint choice alongside n_eval — stored as the
        # short tag ("best_data", "final", ...) rather than the
        # filename, so the TTL stays readable and the tag survives a
        # filename-prefix change on the run folder.
        self.state.calibration_config_form_data[
            f"{DYN_NS}hasForwardCheckpoint"
        ] = self._selected_checkpoint_name().removeprefix(
            "checkpoint_").removesuffix(".pt")

        # Deliberately the fitting window, not ``assessment_mask``.
        # These rates only set the MAT_224 sweep bounds (rate_lo /
        # rate_hi below), so the question is "what rates is the
        # calibration meant to cover", not "what rate characterises
        # this test".  The assessment window trims the ramp tails and
        # so raises every per-test mean, which would shift the table
        # upward and drop coverage at the low-rate end -- the opposite
        # of what a material table wants.  Reporting sites (cards,
        # manifest, per-test metrics) all use ``assessment_mask``.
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

        # Shared with the OOD σ-vs-ε tab, which bins its rate slices
        # the same way so the surface plot and this deliverable name
        # the same rates.  Two copies of the floor/ceil rule is exactly
        # how they would drift.  Rates stay int-keyed — the export
        # filenames (load_curve_<RATE>s.csv) and the prediction dict
        # are both keyed on them.
        from dynamat.models.calibration.pinn.assessment import binned_rates

        rates = [
            int(r) for r in binned_rates(
                float(per_test_rates.min()), float(per_test_rates.max()),
                float(rate_step),
            )
        ]

        # Run the sweep on CPU regardless of where the networks trained.
        # The ODE right-hand side is a *single-point* query per step, and
        # at this network size the per-call CUDA launch overhead swamps
        # the arithmetic — measured 71 us/query on CPU against 217 us on
        # CUDA, and 4.0x on the full 8-rate sweep.  Training leaves the
        # network on CUDA, so this moves copies rather than the shared
        # modules: other pages (the aggregate σ-ε plot on Page 4) still
        # expect the originals where they are.  Each network is a few
        # tens of KB, so the copies are free even for an ensemble sweep.
        # ``representative`` is re-pointed at its own copy by position,
        # so the diagnostics interrogate the network the sweep actually
        # ran rather than the still-on-CUDA original.
        rep_index = next(
            (i for i, net in enumerate(networks) if net is representative),
            0,
        )
        networks = [copy.deepcopy(net).to("cpu").eval() for net in networks]
        representative = networks[rep_index]
        device_str = "cpu"

        material = material_from_dataset(self.state.dataset)
        range_notes = self._grid_range_notes(rates, T0)

        # Modal progress dialog driven by the worker's ``progress``
        # signal — no ``processEvents`` pump because the worker runs
        # off-GUI.  Cancel button on the dialog calls
        # ``worker.cancel()`` which short-circuits the pool's
        # ``as_completed`` loop; in-flight scipy solves complete
        # naturally (we can't preempt mid-step).
        from ..workers.forward_predictions_worker import (
            ForwardPredictionsWorker,
        )

        progress = QProgressDialog(
            "Running forward solver …", "Cancel", 0, len(rates), self,
        )
        progress.setWindowTitle("Forward Predictions")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)

        worker = ForwardPredictionsWorker(
            network=networks,
            material=material,
            rates=rates,
            target_strain=target_strain,
            T0=T0,
            n_eval=n_eval,
            device=device_str,
            parent=self,
        )

        # Pack the per-click context the completion handler needs so
        # it can close the dialog + render plots without recomputing.
        self._forward_worker = worker
        self._forward_progress_dialog = progress
        self._forward_per_test_rates = per_test_rates
        self._forward_rates = rates
        self._forward_target_strain = target_strain
        self._forward_network = representative
        self._forward_range_notes = range_notes

        progress.canceled.connect(worker.cancel)
        worker.progress.connect(self._on_forward_progress)
        worker.finished_ok.connect(self._on_forward_finished)
        worker.finished_error.connect(self._on_forward_error)

        self._compute_btn.setEnabled(False)
        self.set_status("Running forward solver …")
        worker.start()

    def _on_forward_progress(self, completed: int, total: int) -> None:
        """Mirror the worker's integration progress into the dialog.

        ``completed`` is the fused solve's integration fraction scaled
        to the rate count, not a count of finished rates — the rates
        are one ODE system and all finish together — so the label reads
        as a percentage.
        """
        dlg = getattr(self, "_forward_progress_dialog", None)
        if dlg is None:
            return
        # The worker's total is rates × networks (an ensemble sweep
        # repeats the fused solve per seed); the dialog was constructed
        # with the rate count before the network fan-out was known, so
        # adopt the worker's total on first tick.
        if dlg.maximum() != total:
            dlg.setMaximum(total)
        pct = int(100 * completed / total) if total else 0
        dlg.setLabelText(f"Running forward solver … {pct}%")
        dlg.setValue(completed)

    def _reset_forward_ui(self) -> None:
        """Drop the in-flight sweep's handles and re-arm the button.

        Shared by the worker's error path and by the ``guarded_slot``
        cleanup hooks: a slot that dies mid-launch can leave a modal
        progress dialog with nothing driving it and a disabled Compute
        button, which locks the page for good.  Defensive against
        widgets that were never built (a failure before ``_setup_ui``).
        """
        self._forward_worker = None
        dlg = getattr(self, "_forward_progress_dialog", None)
        if dlg is not None:
            dlg.close()
        self._forward_progress_dialog = None
        if self._compute_btn is not None:
            self._compute_btn.setEnabled(True)

    def _on_forward_error(self, traceback_str: str) -> None:
        """Surface an unhandled worker exception, restore UI state."""
        self._reset_forward_ui()
        self.show_error(
            "Forward Solver Crashed",
            traceback_str[:2000],
        )

    @guarded_slot("Forward Results Failed", cleanup="_reset_forward_ui")
    def _on_forward_finished(self, predictions: dict) -> None:
        """Handle the worker's results — render plots + cache on state.

        Guarded for the same reason as the launch slot, and with more
        at stake: the sweep has already been paid for by the time this
        runs, so a plotting or diagnostics bug here would discard a
        completed solve along with the process.
        """
        dlg = getattr(self, "_forward_progress_dialog", None)
        cancelled = bool(dlg is not None and dlg.wasCanceled())
        if dlg is not None:
            dlg.close()
        self._forward_progress_dialog = None
        self._forward_worker = None
        self._compute_btn.setEnabled(True)

        self._predictions = dict(predictions)
        per_test_rates = self._forward_per_test_rates
        rates = self._forward_rates
        target_strain = self._forward_target_strain

        if cancelled and not self._predictions:
            self._rate_range_label.setText("Cancelled before any rate completed.")
            self.state.forward_predictions = None
            self._clear_diagnostics("No predictions to diagnose.")
            self.set_status("Forward predictions cancelled.")
            return
        if not self._predictions:
            self._rate_range_label.setText("No rates solved successfully.")
            self.state.forward_predictions = None
            self._clear_diagnostics("No predictions to diagnose.")
            return

        # Mirror the cache onto the wizard state so the Export page
        # can pick it up at write time without re-running the ODE.
        self.state.forward_predictions = dict(self._predictions)

        notes = self._forward_range_notes
        self._rate_range_label.setText(
            f"Dataset rates: {per_test_rates.min():.0f} – "
            f"{per_test_rates.max():.0f} /s\n"
            f"Prediction rates: {sorted(self._predictions.keys())} /s"
            + "".join(f"\nOutside the card's ranges: {note}" for note in notes)
        )
        self._render_plots()
        self._render_diagnostics()
        self.set_status(
            f"Solved {len(self._predictions)} / {len(rates)} rates "
            f"to ε={target_strain:.3f}"
            + (" (outside the card's ranges: see above)" if notes else "")
        )

    def _grid_range_notes(self, rates: list[int], T0: float) -> list[str]:
        """Where the sweep's end rates or its start temperature leave the card's ranges.

        The ranges are the dataset's (``strain_range``, ``strain_rate_range``,
        ``T_star_range``): what the card is written with, and the box the
        network was trained in.  The rule is every card consumer's
        (:func:`~dynamat.models.calibration.io.applicability.check_value`).
        T0 is read as T* with the calibration loader's room temperature.
        The target strain is not checked: the MAT_224 tables are meant to
        reach past the tests' strain.

        Parameters
        ----------
        rates : list of int
            The sweep's rates, 1/s.
        T0 : float
            Its start temperature, K.

        Returns
        -------
        list of str
            One sentence per end rate or T0 out of range.
        """
        from dynamat.models.calibration.io.applicability import (
            ApplicabilityRanges,
            check_value,
        )
        from dynamat.ontology.query.calibration_experiment_loader import (
            CalibrationExperimentLoader as Loader,
        )

        dataset = self.state.dataset
        ranges = ApplicabilityRanges(
            strain=dataset.strain_range, strain_rate=dataset.strain_rate_range,
            tstar=dataset.T_star_range)
        notes = [str(warning) for rate in dict.fromkeys((min(rates), max(rates)))
                 if (warning := check_value(ranges, "strain_rate", float(rate)))]
        T_room = Loader.DEFAULT_T_ROOM
        tstar = (T0 - T_room) / (dataset.melting_point - T_room)
        if warning := check_value(ranges, "tstar", tstar):
            notes.append(f"{warning} (T0 = {T0:g} K)")
        return notes

    def _resolve_sweep_networks(self):
        """Networks the sweep runs over + the diagnostics representative.

        Returns
        -------
        tuple[list, Any]
            ``(networks, representative)``.  Single-seed and per-seed
            selections give a one-element list (the historical
            single-network sweep).  The Ensemble row gives every
            **aggregated** seed's network — each loaded through the
            combo-selected checkpoint from its own run folder — so the
            worker's pointwise-median aggregation produces the true
            ensemble Mode 2 table (never-latched fallback seeds are
            excluded, matching the consensus statistics).
            ``representative`` is the median seed's network when it is
            part of the sweep (else the first) — the post-sweep
            monotonicity / counterfactual diagnostics need one network
            to interrogate, and the canonical representative is the
            honest choice.  ``([], None)`` when nothing resolves.
        """
        result = self.state.training_result
        is_ensemble_row = (
            self.state.is_ensemble()
            and not isinstance(self.state.selected_model_id, int)
        )
        if not is_ensemble_row:
            network = self._resolve_network()
            return ([network] if network is not None else []), network

        seed_results = getattr(result, "seed_results", None) or []
        agg_idx = list(
            getattr(result, "aggregated_seed_indices", None)
            or range(len(seed_results))
        )
        median_idx = getattr(result, "median_seed_index", None)
        networks: list = []
        representative = None
        for i in agg_idx:
            try:
                sr = seed_results[i]
            except IndexError:
                continue
            tr = getattr(sr, "training_result", None)
            net = getattr(tr, "network", None) if tr else None
            run_dir = getattr(tr, "output_dir", None) if tr else None
            net = self._load_selected_checkpoint(net, run_dir)
            if net is None:
                continue
            networks.append(net)
            if i == median_idx:
                representative = net
        if representative is None and networks:
            representative = networks[0]
        return networks, representative

    def _resolve_network(self):
        """Selection-aware network resolver (single network).

        - Single-seed: lone ``TrainingResult.network``.
        - Ensemble + per-seed row: that seed's network.
        - Ensemble + Ensemble row: median seed's network — reached
          only by callers that need one representative;
          :meth:`_resolve_sweep_networks` is what the Compute sweep
          uses and it fans out over every aggregated seed.

        Whatever the selection resolves to, the checkpoint chosen in
        ``_checkpoint_combo`` is loaded from the run folder when it
        exists on disk (default ``checkpoint_best_data.pt``, the
        page's historical behaviour).  This page's sweep feeds the
        tabulated (MAT_224 / surrogate) deliverable, so the choice is
        user-visible and pinned on the activity TTL: run 014's
        best_data latched mid-Phase-2 in a degenerate state while its
        final checkpoint carried the monotone surface — which snapshot
        to export is a per-run judgment, not a constant.  A missing
        file falls back to the resolved (in-memory, final-epoch)
        network with a status warning.
        """
        result = self.state.training_result
        if result is None:
            return None
        if not self.state.is_ensemble():
            network = getattr(result, "network", None)
            run_dir = getattr(result, "output_dir", None)
        else:
            seed_idx = self.state.active_seed_index()
            if seed_idx is None:
                return None
            try:
                sr = result.seed_results[seed_idx]
            except (IndexError, AttributeError):
                return None
            tr = getattr(sr, "training_result", None)
            network = getattr(tr, "network", None) if tr else None
            run_dir = getattr(tr, "output_dir", None) if tr else None
        return self._load_selected_checkpoint(network, run_dir)

    def _selected_checkpoint_name(self) -> str:
        """Filename of the checkpoint chosen in the combo.

        Falls back to the first :data:`_CHECKPOINT_CHOICES` entry
        (``best_data``) when the combo has not been built — QWizard
        constructs page UIs lazily, so a resolver call can land before
        ``_setup_ui`` has run.  Once built, the selection is seeded from
        the run's own pin by :meth:`_sync_checkpoint_combo`.
        """
        if self._checkpoint_combo is None:
            return _CHECKPOINT_CHOICES[0][1]
        return str(self._checkpoint_combo.currentData())

    def _load_selected_checkpoint(self, network, run_dir):
        """Load the combo-selected checkpoint's network from the run folder.

        Falls back to ``network`` (the in-memory final-epoch state) when
        the run folder is unknown, the chosen checkpoint is absent, or
        the rebuild fails.  Because the checkpoint is now an explicit
        user choice, the absent / failed cases surface in the status
        area rather than only in the log — a silent substitution would
        defeat the point of the selector.
        """
        ckpt_name = self._selected_checkpoint_name()
        if run_dir is None:
            return network

        from pathlib import Path

        from ..state._run_folder_loader import resolve_run_artefact

        ckpt = resolve_run_artefact(Path(run_dir), ckpt_name)
        if ckpt is None:
            self.set_status(
                f"{ckpt_name} not found in the run folder — using the "
                "in-memory (final-epoch) network instead."
            )
            return network
        try:
            from dynamat.models.calibration.pinn.forward.checkpoint import (
                load_constitutive_model,
            )
            net, _ = load_constitutive_model(
                ckpt, device="cpu",
                model=self.state.model, ctx=self.state.model_context(),
            )
        except Exception as e:
            logger.warning(
                "Checkpoint %s failed to load (%s); "
                "using the final-epoch network instead.", ckpt, e,
            )
            self.set_status(
                f"{ckpt_name} failed to load — using the in-memory "
                "(final-epoch) network instead."
            )
            return network
        logger.info("Forward sweep uses checkpoint: %s", ckpt)
        return net

    def _on_checkpoint_changed(self, index: int) -> None:
        """Invalidate cached predictions when the checkpoint choice changes.

        Same contract as :meth:`_on_model_selected` — the ODE sweep is
        too heavy to auto-recompute, so clear the cache and plots and
        ask for an explicit Compute click.
        """
        del index  # the combo itself is the read source
        self._predictions = {}
        self._forward_network = None
        self.state.forward_predictions = None
        for plot in self._plots.values():
            if plot:
                plot.clear()
                plot.refresh()
        self._clear_diagnostics("Compute predictions to populate.")
        self._rate_range_label.setText(
            f"Checkpoint '{self._checkpoint_combo.currentText()}' "
            "selected — click Compute Predictions to re-run the "
            "forward solver."
        )

    def _on_model_selected(self, model_id) -> None:
        """Reset the cached predictions when the user picks a different model.

        We don't auto-recompute — the ODE solve is too heavy to fire
        on every row click.  Instead we clear the plots + a status
        breadcrumb tells the user to click Compute Predictions again.
        """
        del model_id  # state.selected_model_id is the read source
        self._predictions = {}
        self._forward_network = None
        self.state.forward_predictions = None
        for plot in self._plots.values():
            if plot:
                plot.clear()
                plot.refresh()
        self._clear_diagnostics("Compute predictions to populate.")
        sel = self.state.selected_model_id
        if isinstance(sel, int):
            self._rate_range_label.setText(
                f"Seed {sel + 1:02d} selected — click Compute "
                "Predictions to re-run the forward solver."
            )
        else:
            # Sentinel (``"ensemble"``) or None default → ensemble row.
            self._rate_range_label.setText(
                "Ensemble selected — click Compute Predictions to run "
                "the aggregated sweep (pointwise median across seeds)."
            )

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
            # Faint per-test grey line underlay — was a scatter of
            # every windowed point concatenated, which scaled poorly
            # when re-plotted (Compute or rate-step change).  One thin
            # line per test renders an order of magnitude faster and
            # reads the same on screen.  Only the first segment carries
            # the "Training data" label so the legend stays one entry.
            if self.state.dataset and self.state.dataset.tests:
                labelled = False
                for t in self.state.dataset.tests:
                    mask = t.w_point > 0
                    if not mask.any():
                        continue
                    specs.append(TraceSpec(
                        x=t.strain[mask], y=t.stress[mask],
                        label="Training data" if not labelled else None,
                        style={
                            "color": "#aaaaaa", "linestyle": "-",
                            "linewidth": 0.8, "alpha": 0.35,
                        },
                    ))
                    labelled = True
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
    # Diagnostics
    # ------------------------------------------------------------------

    @staticmethod
    def _band_text(band: tuple[float, float]) -> str:
        """Render a half-open strain band; the open top reads "max"."""
        lo, hi = band
        hi_text = "max" if not math.isfinite(hi) else f"{hi:g}"
        return f"[{lo:g}, {hi_text})"

    def _clear_diagnostics(self, message: str = "") -> None:
        """Empty the Diagnostics block back to its pre-Compute state."""
        if self._band_table is not None:
            self._band_table.setRowCount(0)
        if self._spread_label is not None:
            self._spread_label.setText(message)
            self._spread_label.setStyleSheet(_DIAG_OK_STYLE)
        if self._attribution_label is not None:
            self._attribution_label.setText("")
            self._attribution_label.setStyleSheet(_DIAG_OK_STYLE)

    def _render_diagnostics(self) -> None:
        """Per-band monotonicity, rate spread, and inversion attribution.

        Runs on the cached predictions — no re-solve — and on the
        network the sweep actually used, so the verdict describes the
        curves on screen rather than a re-resolved checkpoint.  The
        counterfactual pass only fires when something inverted;
        attributing a clean sweep would be three evaluations for a
        guaranteed "nothing to explain".
        """
        if self._band_table is None:
            return
        if not self._predictions or self._forward_network is None:
            self._clear_diagnostics("No predictions to diagnose.")
            return

        try:
            from dynamat.models.calibration.pinn.assessment.run_battery import (
                band_monotonicity, counterfactual_attribution, rate_spread,
            )
        except ImportError as e:
            self._clear_diagnostics(f"Assessment battery unavailable: {e}")
            return

        stress_curves = {
            float(rate): (pred.strain, pred.stress)
            for rate, pred in self._predictions.items()
        }
        try:
            bands = band_monotonicity(stress_curves)
        except (ValueError, KeyError) as e:
            logger.warning("Band monotonicity failed: %s", e)
            self._clear_diagnostics(f"Could not diagnose the sweep: {e}")
            return

        self._band_table.setRowCount(len(bands))
        total_inverted = 0
        for row, band in enumerate(bands):
            depth_strain = band["max_depth_strain"]
            total_inverted += band["inverted"]
            for col, text in enumerate((
                self._band_text(band["band"]),
                f"{band['inverted']} / {band['levels']}",
                f"{band['max_depth_mpa']:.1f}",
                "—" if depth_strain is None else f"{depth_strain:.4g}",
            )):
                self._band_table.setItem(row, col, QTableWidgetItem(text))
        self._band_table.resizeColumnsToContents()

        self._render_rate_spread(stress_curves, rate_spread)

        if total_inverted == 0:
            self._attribution_label.setText(
                "No inverted levels — no component to attribute."
            )
            self._attribution_label.setStyleSheet(_DIAG_OK_STYLE)
            return

        tstar_curves = {
            float(rate): (pred.strain, pred.T_star)
            for rate, pred in self._predictions.items()
        }
        try:
            attribution = counterfactual_attribution(
                self._forward_network, tstar_curves,
            )
        except Exception as e:
            logger.warning("Counterfactual attribution failed: %s", e)
            self._attribution_label.setText(
                f"Inversions present; attribution unavailable ({e})."
            )
            self._attribution_label.setStyleSheet(_DIAG_WARN_STYLE)
            return

        carriers = [
            f"{self._band_text(entry['band'])} → {entry['carrier']}"
            for entry in attribution
            if entry["carrier"] is not None
        ]
        self._attribution_label.setText(
            "Inversion carrier by band: " + "; ".join(carriers)
            + ".  Freezing that component at the reference rate "
            "restores monotonicity."
        )
        self._attribution_label.setStyleSheet(_DIAG_WARN_STYLE)

    def _render_rate_spread(self, stress_curves, rate_spread_fn) -> None:
        """Fill the one-line rate-ordering summary at :data:`_SPREAD_STRAIN`."""
        if self._spread_label is None:
            return
        max_strain = min(
            float(np.max(pred.strain)) for pred in self._predictions.values()
        )
        strain = min(_SPREAD_STRAIN, 0.9 * max_strain)
        try:
            spread = rate_spread_fn(stress_curves, strain)
        except (ValueError, KeyError) as e:
            logger.warning("Rate spread failed: %s", e)
            self._spread_label.setText(f"Rate spread unavailable ({e}).")
            self._spread_label.setStyleSheet(_DIAG_OK_STYLE)
            return

        if spread["ordered"]:
            self._spread_label.setText(
                f"ε≈{strain:.3g}: ordered {spread['pct_change']:+.1f}% over "
                f"{spread['rate_lo']:.0f} → {spread['rate_hi']:.0f} /s "
                f"({spread['sigma_lo']:.1f} → {spread['sigma_hi']:.1f} MPa)."
            )
            self._spread_label.setStyleSheet(_DIAG_OK_STYLE)
        else:
            self._spread_label.setText(
                f"ε≈{strain:.3g}: INVERTED at "
                f"{spread['first_inversion_rate']:.0f} /s — stress falls "
                f"with rate ({spread['sigma_lo']:.1f} → "
                f"{spread['sigma_hi']:.1f} MPa over "
                f"{spread['rate_lo']:.0f} → {spread['rate_hi']:.0f} /s)."
            )
            self._spread_label.setStyleSheet(_DIAG_WARN_STYLE)

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Toggle browser visibility + populate; Compute stays user-gated.

        The forward solve is heavy (one ODE integration per rate);
        we don't auto-run it on page entry.  The browser populates
        so the user sees the model picker on ensemble runs; clicking
        Compute fires the solve against whatever model is selected.
        """
        self._sync_checkpoint_combo()
        self._restore_cached_sweep()
        if self._browser_group is not None:
            self._browser_group.setVisible(self.state.is_ensemble())
        if self.state.is_ensemble() and self._browser is not None:
            self._browser.populate()

    def _restore_cached_sweep(self) -> None:
        """Repaint the plots from a sweep that survived the page exit.

        Runs straight after :meth:`_clear_display` blanked the widgets,
        so a cached solve comes back on screen instead of the user
        being asked to re-run a ~7-rate ODE sweep for having pressed
        Back.  ``self._predictions`` is kept a mirror of
        ``state.forward_predictions``: an absent cache resets the
        page-local copy rather than leaving a stale one behind.

        The diagnostics block needs the network the sweep ran on, and
        that lives only on this page instance
        (``_forward_network``) — a page rebuilt by
        ``_restart_for_new_calibration`` has no way to recover it, so
        the block says what is missing rather than rendering a verdict
        against a different network.
        """
        predictions = self.state.forward_predictions
        if not predictions:
            self._predictions = {}
            self._forward_network = None
            return

        self._predictions = dict(predictions)
        if self._rate_range_label is not None:
            self._rate_range_label.setText(
                f"Prediction rates: {sorted(self._predictions)} /s\n"
                "Cached from the last Compute — recompute to pick up "
                "changed parameters."
            )
        self._render_plots()
        if self._forward_network is not None:
            self._render_diagnostics()
        else:
            self._clear_diagnostics(
                "Cached curves restored; the monotonicity diagnostics "
                "need the sweep network — click Compute Predictions to "
                "regenerate them."
            )

    def _sync_checkpoint_combo(self) -> None:
        """Point the checkpoint combo at the stage the run already names.

        The combo used to open on ``best_data`` unconditionally while
        the Export page derives its cards from ``dyn:hasExportSnapshot``
        (default ``final``).  The two defaults disagreed, so *every* run
        that computed a sweep without touching the combo tripped the
        Export page's "Snapshot / Surrogate Split" confirm — and because
        the combo also never restored a loaded run's pinned tag, a
        recompute meant to align the two silently re-pinned
        ``best_data`` and the split came back.

        Resolution order, most specific first:

        1. ``dyn:hasForwardCheckpoint`` — this run already pinned a
           stage (an earlier Compute this session, or a loaded run whose
           activity carried one).  Restoring it is what makes a
           recompute reproduce the pin instead of overwriting it.
        2. ``dyn:hasExportSnapshot`` — no sweep yet, so follow the
           network the cards describe.  That pin is the wizard's single
           record of "which network is this run", so the surrogate
           follows it rather than the reverse: moving the card without
           re-running the assessors is the 058/059 defect.
        3. Leave the combo alone (first entry) when neither is set and
           the tag is unknown.

        Signals are blocked around the move: ``_on_checkpoint_changed``
        clears the cached sweep, and restoring the pin a Compute just
        wrote must not throw that sweep away.
        """
        if self._checkpoint_combo is None:
            return
        form_data = self.state.calibration_config_form_data or {}
        stage = (
            form_data.get(f"{DYN_NS}hasForwardCheckpoint")
            or form_data.get(f"{DYN_NS}hasExportSnapshot")
        )
        index = _STAGE_TO_INDEX.get(str(stage)) if stage else None
        if index is None:
            if stage:
                logger.debug(
                    "Pinned checkpoint stage %r is not a combo choice; "
                    "leaving the selector on %s.",
                    stage, self._checkpoint_combo.currentText(),
                )
            return
        if index == self._checkpoint_combo.currentIndex():
            return
        self._checkpoint_combo.blockSignals(True)
        self._checkpoint_combo.setCurrentIndex(index)
        self._checkpoint_combo.blockSignals(False)

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Blank the plots, legends, rate echo and diagnostics.

        Display only — the sweep itself is *data*, not display state,
        and this hook no longer discards it.  ``initializePage`` calls
        ``_clear_display`` on every forward entry to the page, so
        dropping ``state.forward_predictions`` here meant any
        navigation that left the page and came back at it (Back past
        Page 10, then Next) silently threw away a solve that nothing
        had invalidated.  The pinned ``dyn:hasForwardCheckpoint``
        survived that, so the run then walked into the Export page's
        "Forward Predictions Not Computed" confirm and shipped a card
        naming a checkpoint with no ``mat224/`` beside it.

        The cache has real owners and they all still clear it: the two
        explicit invalidators here (:meth:`_on_checkpoint_changed`,
        :meth:`_on_model_selected`),
        :meth:`CalibrationState.reset_from_training` for a re-train,
        the launcher when it swaps in a new state, and
        ``_restart_for_new_calibration``, which replaces the state
        object and rebuilds every page.  Blanking on entry duplicated
        none of those — it only destroyed valid work.

        :meth:`_restore_cached_sweep` repaints from whatever survived,
        in the same ``initializePage`` pass, so a genuine restart still
        shows the empty state (its fresh state carries no cache).
        """
        if self._browser is not None:
            self._browser.clear()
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
        self._clear_diagnostics("Compute predictions to populate.")
