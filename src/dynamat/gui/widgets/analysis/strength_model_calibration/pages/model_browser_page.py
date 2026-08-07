"""Model Evolution Page — checkpoint progression for a selected model.

Role
----
Page 7 of the Strength-Model Calibration Wizard.  Originally a per-model
browsing table; now the dedicated **checkpoint-progression** view for
a single picked model.  The model-picking responsibility moved out
into the shared :class:`ModelBrowserWidget` (now embedded on the left
panel for ensemble runs; omitted on single-seed runs since there's
only one model to look at).  The right pane keeps its unique
contribution: six side-by-side σ_obs / σ_NN / σ_JC overlays — four
curriculum checkpoints (Phase 1 end → Phase 2 mid → Phase 3 start →
Final) plus the two selection snapshots (``best_data``,
``best_phys``) — letting the user see how the model converged across
the PINN curriculum *and* which network each "best" tag actually
captured.

Each tab title carries the checkpoint's stored epoch, so a
``best_data`` that latched mid-curriculum ("Best data (ep 7092)"
beside "Final (ep 19999)") is visible without opening the training
logs.  That latch is a live defect, not a hypothetical — see
``docs/SS316_PINN_CAMPAIGN.md`` §4.6.

All six overlays are drawn over the **loading window only**
(``w_point > 0``), matching every other prediction page.  That is not
cosmetic: the network's input box is scaled over in-window points,
and since 2026-08-06 its rate axis starts at the campaign's
sustained-rate envelope instead of the old 1 /s clamp.  The unloading
tail ramps the strain rate one to three decades below that floor, so
the raw trace evaluated the ``f_rate`` branch several axis-widths
outside ``[0, 1]`` — unsupervised extrapolation that folded
non-monotonically and dominated the tail of the plot.  See
:meth:`ModelBrowserPage._on_compute_predictions`.

Layout — two halves of the same idiom that's used across pages 4-11:

- **Left**: model-browser widget (ensemble only) + test selector +
  Compute button + JC-params-by-checkpoint strip.
- **Right**: six-tab checkpoint overlay pane.

Model selection semantics:

- **Single-seed run**: no model-browser widget; checkpoints come from
  ``state.output_dir`` directly.
- **Ensemble + seed row selected**: checkpoints from the seed's
  per-seed ``output_dir``.
- **Ensemble + Ensemble (median) row selected**: checkpoints from
  the median seed's ``output_dir`` (since the "ensemble" doesn't
  have a single checkpoint trajectory — the median seed is the
  canonical representative per :func:`aggregate_params`'s
  median-seed selection rule).

Ontology Terms
--------------
None directly read or written.  Inputs come from in-memory
dataclasses (:class:`TrainingResult` / :class:`EnsembleResult`) plus
the four ``.pt`` checkpoint files alongside each run's metric CSVs.

Related Modules
---------------
- :mod:`..widgets.model_browser_widget` — shared per-model table the
  left pane embeds for ensemble runs.  Emits ``model_selected``;
  this page connects it to :meth:`_on_model_selected` so a row click
  resets the right pane back to a "needs Compute" state.
- :mod:`.model_assessor_page` — Page 5; cohort-wide / per-seed fit-
  quality view.  Uses the same shared model browser.
- :mod:`.residual_overlay_page` — Page 6; per-test view (no model
  browser).
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`load_constitutive_model` reconstructs each checkpoint's
  :class:`SeparableNetwork` + :class:`ParameterLayer`.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` —
  :class:`EnsembleResult.seed_results` carries the per-seed
  ``output_dir`` fields the active-seed resolver indexes into.
- :mod:`dynamat.gui.widgets.plotting.residual_overlay` — shared
  rendering primitive for the four checkpoint overlays.

Public API
----------
- :class:`ModelBrowserPage` — class name kept for wizard-registration
  + import stability; the user-facing title is "Model Evolution".
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSplitter,
    QTabWidget, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
# NOTE: ``plot_residual_overlay_arrays`` is imported at its call site in
# :meth:`_on_compute_predictions`.  This module is reached from the startup
# path via ``widgets/__init__`` -> ``analysis`` -> ``strength_model_calibration``
# -> ``pages/__init__``, and a module-level import forces the plotting
# facade to resolve immediately.  See the lazy-import contract in
# ``dynamat/gui/widgets/plotting/__init__.py``.
from ..state.calibration_state import SELECTED_MODEL_ENSEMBLE
from ..widgets.model_browser_widget import ModelBrowserWidget

logger = logging.getLogger(__name__)


#: (display label, checkpoint filename) for the six progression
#: panels.  Order matters — left-to-right tab order reflects training
#: progression, with the two *selection* snapshots last: they are not
#: points on the curriculum but the epochs at which the trainer
#: happened to see its best raw data / physics loss.  ``best_data``
#: routinely latches mid-Phase-2, before the physics weights are
#: ramped (campaign §4.6 — 014 at epoch 7092 of 20k, 015 at 9999,
#: 016 at 9499), which can make it a qualitatively different network
#: from ``final``.  That is exactly why they belong on this page: the
#: overlay plus the epoch in each tab title makes the divergence
#: visible at a glance.
CHECKPOINT_STAGES: tuple[tuple[str, str], ...] = (
    ("Phase 1 End (data only)",       "checkpoint_phase1_end.pt"),
    ("Phase 2 Mid (ramp 50%)",        "checkpoint_phase2_mid.pt"),
    ("Phase 3 Start (full weight)",   "checkpoint_phase3_start.pt"),
    ("Final (LR annealed)",           "checkpoint_final.pt"),
    ("Best data",                     "checkpoint_best_data.pt"),
    ("Best physics",                  "checkpoint_best_phys.pt"),
    ("Best clean (phase-3 monotone)", "checkpoint_best_clean.pt"),
)


class ModelBrowserPage(BaseWizardPage):
    """Checkpoint-progression view scoped to a selected model.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.training_result`` to
        resolve the active seed, ``state.selected_model_id`` to
        respect the model browser's selection, ``state.dataset.tests``
        for the test combobox, and
        ``state.dataset.elastic_modulus`` for the σ = min(E·ε,
        σ_model) elastic cap applied to predictions.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _browser : ModelBrowserWidget or None
        Shared model selector — instantiated only when the state is
        an ensemble run.  ``None`` on single-seed.
    _browser_group : QGroupBox or None
        Wrapper around the browser widget (provides the "Available
        Models" header).  Hidden in single-seed mode.
    _test_combo : QComboBox
        Test selector — populated from ``state.dataset.tests``.
    _compute_btn : QPushButton
        Explicit trigger for the load + predict + render cascade.
        Required because loading six ``.pt`` checkpoints isn't
        instant and the cost shouldn't be eaten silently on every
        row click.
    _tab_widget : QTabWidget
        Six tabs — one per :data:`CHECKPOINT_STAGES` entry.
    _plots : dict[str, BasePlotWidget]
        Keyed by checkpoint filename so the render handler can look
        up the right plot per stage.
    _tab_indices : dict[str, int]
        Checkpoint filename -> tab position, so the render handler
        can append each snapshot's stored epoch to its tab title.
    _param_labels : dict[str, QLabel]
        Per-stage label showing ``A / B / n / C / m`` for that
        checkpoint — populated alongside the plots.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Model Evolution")
        self.setSubTitle(
            "Per-model checkpoint progression — pick a model "
            "(ensemble runs only), then a test, then Compute "
            "Predictions to render the six training-stage overlays "
            "(four curriculum stages + best data / best physics)."
        )

        self._browser: ModelBrowserWidget | None = None
        self._browser_group: Any = None
        self._test_combo: QComboBox | None = None
        self._compute_btn: QPushButton | None = None
        self._tab_widget: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        self._tab_indices: dict[str, int] = {}
        self._param_labels: dict[str, QLabel] = {}

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Hide Compute Predictions when browsing a past run.

        In view mode the four-checkpoint overlay is rendered from the
        loaded artefacts directly; running fresh predictions would
        load a different model's checkpoints.
        """
        return [self._compute_btn] if self._compute_btn is not None else []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left model-browser + test pane + right four-checkpoint tab pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: model browser (ensemble only) + test selection + compute + JC strip ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        # Model browser widget — instantiated unconditionally so it's
        # available when the user navigates back with a fresh
        # ensemble training result.  Its containing group box is
        # hidden in single-seed mode (toggled in _on_page_ready).
        self._browser_group = self._create_group_box("Available Models")
        bg = QVBoxLayout(self._browser_group)
        self._browser = ModelBrowserWidget(self.state)
        self._browser.model_selected.connect(self._on_model_selected)
        bg.addWidget(self._browser)
        lp.addWidget(self._browser_group, stretch=1)

        selector_group = self._create_group_box("Test Selection")
        sg = QFormLayout(selector_group)
        self._test_combo = QComboBox()
        self._test_combo.setToolTip(
            "Pick which dataset test to visualise across all four "
            "training checkpoints.  Re-click Compute Predictions "
            "after switching tests to re-load and re-render."
        )
        sg.addRow("Test:", self._test_combo)
        lp.addWidget(selector_group)

        btn_layout = QHBoxLayout()
        self._compute_btn = QPushButton("Compute Predictions")
        self._compute_btn.setToolTip(
            "Load the six training checkpoints for the selected "
            "model, run the network + constitutive layer on the selected test, "
            "and render each progression panel.  Each tab title gains "
            "the checkpoint's stored epoch.  Ensemble (median) "
            "row uses the median seed's checkpoints as the canonical "
            "ensemble representative."
        )
        self._compute_btn.clicked.connect(self._on_compute_predictions)
        btn_layout.addWidget(self._compute_btn)
        btn_layout.addStretch()
        lp.addLayout(btn_layout)

        param_group = self._create_group_box("Parameters by Checkpoint")
        pg = QFormLayout(param_group)
        for label, filename in CHECKPOINT_STAGES:
            value_label = QLabel("—")
            value_label.setStyleSheet("font-family: monospace;")
            self._param_labels[filename] = value_label
            pg.addRow(f"{label}:", value_label)
        lp.addWidget(param_group)

        splitter.addWidget(left_pane)

        # ── Right pane: just the four checkpoint overlay tabs ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        self._tab_widget = QTabWidget()
        for label, filename in CHECKPOINT_STAGES:
            self._plots[filename] = self._create_plot(
                tab_widget=self._tab_widget, tab_name=label,
            )
            self._tab_indices[filename] = self._tab_widget.count() - 1
        rp.addWidget(self._tab_widget, stretch=1)

        splitter.addWidget(right_pane)

        # 40 / 60 split — the left pane carries the browser + test
        # selection + compute + JC-params strip, so it needs more
        # breathing room than the table-only version did.
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([460, 640])

        self._add_status_area()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Populate browser + test combobox + auto-select on every entry.

        The user may navigate back to earlier pages and return with a
        fresh dataset / training run, so the browser is repopulated
        unconditionally.  Single-seed runs hide the browser group
        (one model — nothing to pick).  Ensemble runs land on the
        Ensemble (median) row by default (the browser's auto-select
        rule); the right pane stays empty until the user clicks
        Compute Predictions.
        """
        if not self.state.has_training_result():
            return
        # Hide the browser entirely in single-seed mode — there's only
        # one model to look at and the table would just be noise.
        if self._browser_group is not None:
            self._browser_group.setVisible(self.state.is_ensemble())
        if self.state.is_ensemble() and self._browser is not None:
            self._browser.populate()
        self._populate_test_combo()

    def _populate_test_combo(self) -> None:
        """Refresh the test combobox while preserving the previous selection."""
        if not self.state.dataset or self._test_combo is None:
            return
        prev = self._test_combo.currentText()
        self._test_combo.blockSignals(True)
        self._test_combo.clear()
        for test in self.state.dataset.tests:
            self._test_combo.addItem(test.test_id)
        idx = self._test_combo.findText(prev)
        if idx >= 0:
            self._test_combo.setCurrentIndex(idx)
        self._test_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Active-seed resolver — single point that maps state.selected_model_id
    # to the concrete (seed_index, output_dir, jc_params, label) bundle the
    # rest of the page indexes against.
    # ------------------------------------------------------------------

    def _resolve_active_seed(self) -> dict | None:
        """Translate the wizard's model selection to a concrete seed record.

        Returns
        -------
        dict or None
            ``{"label", "jc_params", "output_dir", "seed_index"}``
            for the seed the right pane should render.  ``None`` when
            no training result is available.  Ensemble + Ensemble
            (median) selection → median seed (canonical
            representative); per-seed selection → that seed.  Single-
            seed runs collapse to the lone TrainingResult.
        """
        result = self.state.training_result
        if result is None:
            return None

        if self.state.is_ensemble():
            seed_results = getattr(result, "seed_results", []) or []
            if not seed_results:
                return None
            sel = self.state.selected_model_id
            if self.state.is_ensemble_row_selected():
                # Ensemble row → median seed.  This is the
                # IQR-weighted-L1-nearest seed to the per-param median,
                # already computed by EnsembleRunner._aggregate.
                seed_idx = getattr(result, "median_seed_index", 0)
            elif isinstance(sel, int) and 0 <= sel < len(seed_results):
                seed_idx = sel
            else:
                seed_idx = getattr(result, "median_seed_index", 0)
            sr = seed_results[seed_idx]
            tr = getattr(sr, "training_result", None)
            return {
                "label": getattr(sr, "label", f"seed_{seed_idx + 1:02d}"),
                "jc_params": getattr(tr, "jc_params", {}) or {},
                "output_dir": Path(sr.output_dir) if getattr(sr, "output_dir", None) else None,
                "seed_index": seed_idx,
            }

        # Single-seed run.
        return {
            "label": "single_run",
            "jc_params": getattr(result, "jc_params", {}) or {},
            "output_dir": Path(self.state.output_dir) if self.state.output_dir else None,
            "seed_index": 0,
        }

    # ------------------------------------------------------------------
    # Model selection handler — wipe plots back to "needs compute"
    # ------------------------------------------------------------------

    def _on_model_selected(self, model_id) -> None:
        """Reset the right pane when the user picks a different model.

        ``model_id`` is the widget's emission — either an int seed
        index or the SELECTED_MODEL_ENSEMBLE string.  Wiping (rather
        than auto-running ``_on_compute_predictions``) keeps the
        heavy checkpoint-load step behind an explicit click.
        """
        for plot in self._plots.values():
            if plot:
                plot.clear()
                plot.refresh()
        for label in self._param_labels.values():
            label.setText("—")
        self._reset_tab_titles()
        active = self._resolve_active_seed()
        active_label = active.get("label", "?") if active else "?"
        if model_id == SELECTED_MODEL_ENSEMBLE:
            self.set_status(
                f"Selected Ensemble (median) — uses {active_label} as "
                "the canonical representative.  Click Compute "
                "Predictions to render."
            )
        else:
            self.set_status(
                f"Selected {active_label} — click Compute Predictions "
                "to render."
            )

    # ------------------------------------------------------------------
    # Compute / render
    # ------------------------------------------------------------------

    def _on_compute_predictions(self) -> None:
        """Load checkpoints + predict + render — one call per checkpoint.

        Walks :data:`CHECKPOINT_STAGES` in order, loading each
        checkpoint from the active seed's ``output_dir``, stamping its
        stored epoch onto the tab title, and rendering the resulting
        σ_obs / σ_NN / σ_JC overlay into the matching tab.  Missing
        checkpoint files surface as a "not found" title on the
        corresponding tab (with the epoch suffix dropped); load /
        predict errors log a warning and leave the cleared canvas.

        Every checkpoint is evaluated on the selected test's loading
        window only (:meth:`_window_arrays`) — see the module header
        for why the unloading tail cannot be fed to the network.
        """
        # Deferred — see the module-header note on the plotting import.
        from ....plotting import plot_residual_overlay_arrays

        if not self.state.has_training_result():
            self.show_warning("No Results", "No training results in state yet.")
            return
        if not self.state.dataset:
            self.show_warning("No Dataset", "Dataset not loaded.")
            return

        active = self._resolve_active_seed()
        if active is None:
            self.show_warning("No Model", "Could not resolve a model to render.")
            return
        artefact_dir = active.get("output_dir")
        if artefact_dir is None or not Path(artefact_dir).exists():
            self.show_warning(
                "No Artefacts",
                f"Could not locate the artefact directory for "
                f"{active.get('label', '?')}.",
            )
            return

        test_id = self._test_combo.currentText() if self._test_combo else ""
        test = self._find_test(test_id)
        if test is None:
            self.show_warning("Test Missing", f"Test {test_id} not found in dataset.")
            return

        # Import torch lazily — the page module itself should import
        # cheaply (the wizard constructs all pages on init).  Same
        # rationale as the training_worker's lazy torch import.
        try:
            import torch
            from dynamat.models.calibration.pinn.forward.checkpoint import load_constitutive_model
            from dynamat.models.calibration.pinn._elastic import elastic_cap_array
        except ImportError as e:
            self.show_warning(
                "PyTorch Missing",
                f"Could not import PyTorch / PINN modules: {e}",
            )
            return

        device = "cpu"
        device_t = torch.device(device)

        # Loading window only — the same w_point mask every other
        # prediction page applies.  The network's input box is scaled
        # over in-window points (PINNTrainer._set_normalization), and
        # since 2026-08-06 its rate axis starts at the campaign's
        # sustained-rate envelope rather than the 1 /s clamp.  The
        # unloading tail ramps the rate down through that floor by one
        # to three decades, so feeding the raw trace evaluates the
        # f_rate branch far outside [0, 1] where nothing trained it:
        # on the SS316 campaign (box [964.7, 4743.5] /s) the tail
        # reaches x = -4.3 and the branch folds non-monotonically,
        # putting σ_NN 3x above σ_JC at ε = 0.2.  _normalize_inputs
        # takes |edot| too, so the negative rates fold back over the
        # same region and the tail traverses it twice.
        eps_arr, edot_arr, Ts_arr, obs_arr = self._window_arrays(test)
        if eps_arr.size == 0:
            self.show_warning(
                "Empty Window",
                f"Test {test.test_id} has no loading-window points "
                "(w_point > 0) — nothing to predict on.",
            )
            return

        eps_t = torch.tensor(eps_arr,  dtype=torch.float32, device=device_t)
        edot_t = torch.tensor(edot_arr, dtype=torch.float32, device=device_t)
        Ts_t = torch.tensor(Ts_arr,     dtype=torch.float32, device=device_t)
        E_mpa = getattr(self.state.dataset, "elastic_modulus", None)

        rendered = 0
        from ..state._run_folder_loader import resolve_run_artefact
        for label, filename in CHECKPOINT_STAGES:
            plot = self._plots.get(filename)
            if plot is None:
                continue
            ckpt_path = resolve_run_artefact(Path(artefact_dir), filename)
            if ckpt_path is None:
                plot.clear()
                plot.set_title(f"{label} — not found")
                plot.refresh()
                self._param_labels[filename].setText("(not found)")
                self._set_tab_title(filename, label, None)
                continue

            try:
                # Reconstruct the layer with the active model so a ZA
                # checkpoint (6/7 params) loads cleanly and its analytic
                # surface uses the right context (T_melt etc.).
                net, jc = load_constitutive_model(
                    ckpt_path, device=device,
                    model=self.state.model, ctx=self.state.model_context(),
                )
                with torch.no_grad():
                    sigma_nn = net(eps_t, edot_t, Ts_t).cpu().numpy()
                    sigma_model = jc(eps_t, edot_t, Ts_t).cpu().numpy()
                sigma_nn = elastic_cap_array(sigma_nn, eps_arr, E_mpa)
                sigma_model = elastic_cap_array(sigma_model, eps_arr, E_mpa)

                ckpt = torch.load(
                    ckpt_path, map_location=device, weights_only=False,
                )
                jc_p = ckpt.get("jc_params", {}) or {}
                self._param_labels[filename].setText(self._format_model_params(jc_p))

                # Stamp the snapshot's stored epoch onto the tab title.
                # A run is many networks: ``best_data`` can latch
                # mid-curriculum, and "Best data (ep 7092)" beside
                # "Final (ep 19999)" says so without opening the logs.
                epoch = ckpt.get("epoch")
                self._set_tab_title(
                    filename, label,
                    int(epoch) if epoch is not None else None,
                )

                # Strip the parenthesized suffix ("(data only)",
                # "(LR annealed)", …) from the stage label when used
                # in-plot — the tab title already carries the full
                # form, and the suffix duplicates that context inside
                # the plot area where horizontal real estate is
                # scarce.  The clean prefix ("Phase 1 End", "Final",
                # …) is what the user actually needs to identify
                # which checkpoint the canvas is showing.
                short_label = label.split("(", 1)[0].strip()
                if epoch is not None:
                    short_label = f"{short_label} (ep {int(epoch)})"
                plot_residual_overlay_arrays(
                    plot,
                    strain=eps_arr,
                    sigma_obs=obs_arr,
                    sigma_nn=sigma_nn,
                    sigma_model=sigma_model,
                    # No window brackets — the trace *is* the window
                    # now, so they would sit on the axis limits.
                    in_window=None,
                    title=f"{short_label} — {test.test_id}",
                    analytic_label=self.state.model.display_name,
                )
                rendered += 1
            except Exception as e:
                logger.warning(
                    "Failed to render checkpoint %s for %s on %s: %s",
                    filename, active.get("label", "?"), test.test_id, e,
                )
                plot.clear()
                plot.set_title(f"{label} — error: {e}")
                plot.refresh()
                self._param_labels[filename].setText("(error)")
                self._set_tab_title(filename, label, None)

        self.set_status(
            f"{active.get('label', '?')} · {test.test_id}: "
            f"rendered {rendered} / {len(CHECKPOINT_STAGES)} checkpoints"
        )

    def _set_tab_title(
        self, filename: str, label: str, epoch: int | None,
    ) -> None:
        """Re-title one checkpoint tab, appending its stored epoch.

        Parameters
        ----------
        filename : str
            Checkpoint basename — the key into :attr:`_tab_indices`.
        label : str
            Base stage label from :data:`CHECKPOINT_STAGES`.
        epoch : int or None
            Epoch recorded in the checkpoint, or ``None`` to restore
            the bare label (file absent, or failed to load).
        """
        if self._tab_widget is None:
            return
        index = self._tab_indices.get(filename)
        if index is None:
            return
        text = label if epoch is None else f"{label} (ep {epoch})"
        self._tab_widget.setTabText(index, text)

    def _reset_tab_titles(self) -> None:
        """Drop every epoch suffix back to the bare stage labels."""
        for label, filename in CHECKPOINT_STAGES:
            self._set_tab_title(filename, label, None)

    def _format_model_params(self, params: dict) -> str:
        """One-line summary of the active model's parameters for the strip.

        Model-agnostic: iterates the resolved model's ``param_names``
        (Johnson-Cook ``A/B/n/C/m``, Zerilli-Armstrong ``C1..C5/m``, …)
        rather than hard-coding the JC five — a ZA run used to KeyError
        here and render "(unavailable)".  ``:.4g`` keeps the strip compact
        across the differing parameter magnitudes.
        """
        try:
            names = self.state.param_names()
            return "  ".join(f"{name}={params[name]:.4g}" for name in names)
        except (KeyError, TypeError):
            return "(unavailable)"

    def _find_test(self, test_id: str):
        """Locate a test in ``state.dataset.tests`` by id, ``None`` on miss."""
        if not self.state.dataset:
            return None
        for test in self.state.dataset.tests:
            if test.test_id == test_id:
                return test
        return None

    @staticmethod
    def _window_arrays(test) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    ]:
        """Return ``(strain, strain_rate, T*, stress)`` inside the loading window.

        Restricts every array to ``w_point > 0`` — the mask that
        defines the network's own input box, so the arrays returned
        here are guaranteed to sit inside the domain the branches were
        scaled over.  See the note in :meth:`_on_compute_predictions`
        for what evaluating outside it costs.

        Parameters
        ----------
        test : TestData
            Campaign test.  A missing or all-zero ``w_point`` falls
            back to the full trace, which is the pre-window-mask
            behaviour and the best available answer for a dataset that
            never carried the mask.

        Returns
        -------
        tuple of numpy.ndarray
            Four parallel 1-D arrays.
        """
        eps = np.asarray(test.strain)
        edot = np.asarray(test.strain_rate)
        tstar = np.asarray(test.T_star)
        obs = np.asarray(test.stress)

        w_point = getattr(test, "w_point", None)
        if w_point is not None:
            mask = np.asarray(w_point) > 0
            if mask.any():
                return eps[mask], edot[mask], tstar[mask], obs[mask]
        return eps, edot, tstar, obs

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset every widget so a stale view doesn't linger after restart."""
        if self._browser is not None:
            self._browser.clear()
        if self._test_combo:
            self._test_combo.clear()
        for plot in self._plots.values():
            if plot:
                plot.clear()
        for label in self._param_labels.values():
            label.setText("—")
        self._reset_tab_titles()
