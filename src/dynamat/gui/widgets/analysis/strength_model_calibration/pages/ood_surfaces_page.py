"""Out-of-Distribution Surfaces Page — model views beyond the training data.

Role
----
Page 9 of the Strength-Model Calibration Wizard.  Where Page 8 surfaces the
*in-distribution* trajectory predictions (one test at a time, against
the strains the network actually saw), this page shows the
*out-of-distribution* constitutive surfaces — model evaluations over
synthetic ``(ε, ε̇)`` grids the surface generator builds independent
of any particular test.  Four tabbed views mirror notebook cells
``20`` / ``22`` / ``24`` / ``26`` (Section 7.2-7.5):

1. **σ vs ε** at fixed median ``T*`` — multiple strain-rate curves
   coloured by a plasma colormap, NN solid + JC dashed for the same
   rate sharing a colour.
2. **σ vs ε̇** at fixed median ``T*`` — multiple strain levels
   coloured by a viridis colormap on a log-x rate axis.
3. **NN − JC residual heatmap** — ``pcolormesh`` of the model
   disagreement over the ``(ε, ε̇)`` grid; the diverging RdBu colormap
   makes positive / negative bands instantly readable.
4. **Strain hardening rate (dσ/dε)** — two-line plot of the NN and
   JC tangent moduli vs strain with a zero reference line;
   negative excursions flag thermal softening overtaking work
   hardening.

Inputs come from the four CSVs the surface generator writes:
``sigma_vs_eps.csv``, ``sigma_vs_edot.csv``, ``residual_surface.csv``,
``sensitivity.csv``.  Each plot reads its CSV lazily on render — the
file sizes are negligible (10² × 10² floats) and there's no
row-selection path that would benefit from caching.

Two context features keep the plots honest:

- **Snapshot selector + T*_ref control**: since 2026-08-07 the
  training worker generates the exported CSVs from the ``best_clean``
  checkpoint (falling back to ``final``) over the dataset envelope,
  so "Exported CSVs (as written)" now describes the network the run
  actually ships and the sidecar names the stage.  Before that they
  came from the last epoch with σ slices at the generator's
  dataset-blind T*_ref of 0.15, against an adiabatic T* topping out
  near 0.08 — which is what the combo exists to work around on older
  runs.  It regenerates the four CSVs from any stage checkpoint into
  a session-local temp cache, sliced at the user's T*_ref (default:
  data mid-envelope) over the data's own (ε, rate) ranges.  Cache is
  keyed per (model folder, stage, T*_ref); the model folder is in the
  key because on an ensemble the selector tracks the model browser's
  row, and two seeds are two different networks.  The offered stages
  are re-read on every browser selection: seeds need not share
  latches.  Both controls are exempt from view mode
  (``viewModeExempt``) so loaded runs can be browsed per-stage.
- **Ensemble semantics on the Ensemble row**: the NN curves are the
  pointwise median across the member networks and the analytic
  curves evaluate the card's consensus parameter vector — the same
  aggregation the ensemble card, ``surface_uncertainty.csv``, and the
  MAT_224 export use — via :class:`EnsembleSurfaceGenerator`.  The
  as-written CSVs come from the ensemble root's ``surfaces/``
  (written by the merge); the recompute path loads one checkpoint
  per member (stage combo offers the intersection of member
  latches).  Only an ensemble predating ensemble-level surfaces
  falls back to the median member, and the info strip says so.
- **Extrapolation marking**: the surface grids deliberately overshoot
  the campaign, which is the point of an out-of-distribution view but
  makes it easy to read an extrapolated shoulder as signal.  Every
  tab marks against the *supported* span — the network's input box
  intersected with the conditions the campaign sustained
  (:meth:`_supported_domain`).  Curve tabs dim and dot the slices
  whose rate (Tab 1) or strain (Tab 2) falls outside it and suffix
  their legend "(extrap)"; every axis shades both shoulders, the
  heatmap on both axes.  The low-rate shoulder is the load-bearing
  one: the ``f_rate`` branch is scaled over the sustained-rate
  envelope, so below that floor it runs off its ``[0, 1]`` axis and
  folds — +37.0 MPa against the analytic surface at 218 /s on SS316,
  against under 1 MPa in-support.

Ontology Terms
--------------
None directly read or written.  Inputs are pure surfacing of the
surface-generator CSVs (post-ontology).

Related Modules
---------------
- :mod:`.residual_overlay_page` — Page 6; the per-test
  in-distribution counterpart this page complements (after the
  former Page 8 / SurfacesPage was consolidated into Page 6).
- :mod:`dynamat.models.calibration.pinn.assessment.surfaces` — writes the
  three CSVs consumed here via
  :meth:`SurfaceGenerator.generate_sigma_vs_eps` /
  :meth:`SurfaceGenerator.generate_sigma_vs_edot` /
  :meth:`SurfaceGenerator.generate_residual_surface`.
- :mod:`dynamat.gui.widgets.plotting.colormap_legend` —
  :class:`ColormapLegend` strips drive the rate / strain encoding for
  the line-plot tabs.

Public API
----------
- :class:`OODSurfacesPage`
"""

from __future__ import annotations

import csv
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton,
    QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import ColormapLegend, TraceSpec
from ..constants import DYN_NS
from ..widgets.model_browser_widget import ModelBrowserWidget

logger = logging.getLogger(__name__)


class OODSurfacesPage(BaseWizardPage):
    """Three tabs of model-global constitutive surfaces.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.output_dir`` to locate
        the ``surfaces/`` directory (single-seed → root; Ensemble row
        → the ensemble root's own cross-member surfaces, falling back
        to the median member only for runs that predate them; per-seed
        rows → that seed's folder).
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _info_label : QLabel
        Header strip showing which artefact directory the page is
        reading from and the median-``T*`` reference used by the
        surface generator.
    _tab_widget : QTabWidget
        Four tabs — σ vs ε, σ vs ε̇, NN − JC residual, dσ/dε.
    _plots : dict[str, BasePlotWidget]
        Keyed by plot id for the per-tab render path.
    _legends : dict[str, ColormapLegend]
        Per-tab colormap strips for the two line plots.  The residual
        heatmap uses matplotlib's native colorbar instead.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Out-of-Distribution Surfaces")
        self.setSubTitle(
            "Model evaluation on synthetic (ε, ε̇) grids — useful for "
            "sanity-checking extrapolation behaviour beyond the "
            "training data envelope."
        )

        self._info_label: QLabel | None = None
        self._tab_widget: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        self._legends: dict[str, ColormapLegend] = {}
        # Tracked so the residual heatmap can drop the previous
        # colorbar before adding a new one — matplotlib's colorbar
        # axes lives outside the plot widget's tracked axes list, so
        # plot.clear() never touches it.  Re-renders without this
        # cleanup stacked colorbars and squeezed the main axes into
        # ever-thinner slivers (the "three heatmaps" artefact).
        self._residual_cbar = None
        # Shared model browser — hidden on single-seed runs.  Drives
        # each tab's source via the model_selected signal.
        self._browser: ModelBrowserWidget | None = None
        self._browser_group: Any = None
        # Checkpoint selector (single-seed only).  "Exported CSVs"
        # (data None) reads the as-written surfaces/ directory — which
        # the training worker generated from the FINAL epoch; stage
        # rows regenerate the four surface CSVs from that checkpoint
        # into a session-local temp cache, so the page can show the
        # surfaces of the network actually being exported (e.g.
        # best_clean) instead of only the final one.  Exempt from view
        # mode so loaded runs can be browsed per-stage too.
        self._snapshot_combo: QComboBox | None = None
        self._surface_cache_root: Path | None = None
        # Reference homologous temperature for the recomputed σ slices
        # (σ vs ε, σ vs ε̇, dσ/dε).  The generator's own default is the
        # dataset-blind 0.15 (midpoint of its (0, 0.3) fallback box) —
        # roughly 2x the adiabatic data's T* max, where both models
        # extrapolate and the tabs read as "no agreement".  The spin
        # defaults to the data mid-envelope on first populate; it only
        # drives the "Recompute from:" paths (the as-written CSVs have
        # their T*_ref baked in at write time).
        self._tstar_spin: QDoubleSpinBox | None = None
        self._tstar_user_set: bool = False
        # Compute gate for the regeneration path (wizard idiom: spin /
        # combo changes are cheap previews of intent, the button pays
        # the torch forward passes).  Cached (stage, T*_ref) pairs
        # still render instantly without pressing it.
        self._recompute_btn: QPushButton | None = None

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left model-browser pane + right four-tab surface pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: model browser (ensemble) + info strip ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        self._browser_group = self._create_group_box("Available Models")
        bg = QVBoxLayout(self._browser_group)
        self._browser = ModelBrowserWidget(self.state)
        self._browser.model_selected.connect(self._on_model_selected)
        bg.addWidget(self._browser)
        lp.addWidget(self._browser_group, stretch=1)

        # Checkpoint selector — see the __init__ comment.
        combo_row = QHBoxLayout()
        combo_row.addWidget(QLabel("Snapshot:"))
        self._snapshot_combo = QComboBox()
        self._snapshot_combo.setProperty("viewModeExempt", True)
        self._snapshot_combo.addItem("Exported CSVs (as written)", None)
        self._snapshot_combo.setToolTip(
            "Which network the four surface tabs evaluate.  'Exported "
            "CSVs' reads the surfaces the training run wrote — always "
            "the final epoch.  Selecting a stage regenerates the "
            "surfaces from that checkpoint (seconds; cached per stage "
            "for this session), so the tabs can show the snapshot the "
            "export actually ships (e.g. best_clean)."
        )
        self._snapshot_combo.currentIndexChanged.connect(
            self._on_snapshot_changed
        )
        combo_row.addWidget(self._snapshot_combo, stretch=1)
        lp.addLayout(combo_row)

        # T*_ref control — see the __init__ comment.
        tstar_row = QHBoxLayout()
        tstar_row.addWidget(QLabel("T*_ref:"))
        self._tstar_spin = QDoubleSpinBox()
        self._tstar_spin.setProperty("viewModeExempt", True)
        self._tstar_spin.setRange(0.0, 1.0)
        self._tstar_spin.setSingleStep(0.005)
        self._tstar_spin.setDecimals(3)
        self._tstar_spin.setToolTip(
            "Constant homologous temperature all four tabs are sliced "
            "at on Recompute (σ-vs-ε, σ-vs-ε̇, dσ/dε, and the residual "
            "heatmap).  Defaults to the training data's mid-envelope; the "
            "adiabatic data tops out near its max, so values beyond "
            "that compare pure extrapolations of both models.  Applies "
            "to the 'Recompute from:' snapshot rows — the exported "
            "CSVs were written with the generator default (0.15) and "
            "cannot be re-sliced without recomputation."
        )
        self._tstar_spin.valueChanged.connect(self._on_tstar_changed)
        tstar_row.addWidget(self._tstar_spin, stretch=1)
        lp.addLayout(tstar_row)

        self._recompute_btn = QPushButton("Recompute Surfaces")
        self._recompute_btn.setProperty("viewModeExempt", True)
        self._recompute_btn.setEnabled(False)
        self._recompute_btn.setToolTip(
            "Regenerate the four surface CSVs from the selected "
            "checkpoint at the chosen T*_ref, over the training data's "
            "(ε, rate) envelope (seconds; cached per stage + T*_ref "
            "for this session).  Pins dyn:hasSurfaceTstarRef on the "
            "run's calibration config so the Export page's snapshot "
            "rebuild writes the run's own surface CSVs at the same "
            "reference, and a reloaded run reopens with it."
        )
        self._recompute_btn.clicked.connect(self._on_recompute_clicked)
        lp.addWidget(self._recompute_btn)

        self._info_label = QLabel("Artefacts not located yet.")
        self._info_label.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        self._info_label.setWordWrap(True)
        lp.addWidget(self._info_label)

        splitter.addWidget(left_pane)

        # ── Right pane: four tabbed surface plots ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)
        self._tab_widget = QTabWidget()
        rp.addWidget(self._tab_widget, stretch=1)
        splitter.addWidget(right_pane)

        splitter.setStretchFactor(0, 30)
        splitter.setStretchFactor(1, 70)
        splitter.setSizes([340, 760])

        # ── Tab 1: σ vs ε (rate-coded, plasma) ──
        tab_eps = QWidget()
        t1 = QVBoxLayout(tab_eps)
        t1.setContentsMargins(2, 2, 2, 2)
        self._plots["sigma_vs_eps"] = self._create_plot(
            layout=t1, label="σ vs ε",
        )
        self._legends["sigma_vs_eps"] = ColormapLegend(
            cmap_name="plasma",
            quantity_label="Strain rate (/s)",
            value_format="{:.0f}",
            caption="NN solid · model dashed",
        )
        t1.addWidget(self._legends["sigma_vs_eps"])
        self._tab_widget.addTab(tab_eps, "σ vs ε")

        # ── Tab 2: σ vs ε̇ (strain-coded, viridis, log-x) ──
        tab_edot = QWidget()
        t2 = QVBoxLayout(tab_edot)
        t2.setContentsMargins(2, 2, 2, 2)
        self._plots["sigma_vs_edot"] = self._create_plot(
            layout=t2, label="σ vs ε̇",
        )
        self._legends["sigma_vs_edot"] = ColormapLegend(
            cmap_name="viridis",
            quantity_label="Strain",
            value_format="{:.2f}",
            caption="NN solid · model dashed",
        )
        t2.addWidget(self._legends["sigma_vs_edot"])
        self._tab_widget.addTab(tab_edot, "σ vs ε̇")

        # ── Tab 3: NN − JC residual heatmap ──
        tab_res = QWidget()
        t3 = QVBoxLayout(tab_res)
        t3.setContentsMargins(2, 2, 2, 2)
        self._plots["residual_heatmap"] = self._create_plot(
            layout=t3, label="NN − model residual",
        )
        self._tab_widget.addTab(tab_res, "NN − Model Residual")

        # ── Tab 4: Strain hardening rate (dσ/dε) ──
        tab_hard = QWidget()
        t4 = QVBoxLayout(tab_hard)
        t4.setContentsMargins(2, 2, 2, 2)
        self._plots["strain_hardening"] = self._create_plot(
            layout=t4, label="Strain hardening rate",
        )
        self._tab_widget.addTab(tab_hard, "Strain Hardening Rate")

        self._add_status_area()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Toggle browser visibility + populate; render flows through model_selected."""
        if not self.state.has_training_result():
            return
        if self._browser_group is not None:
            self._browser_group.setVisible(self.state.is_ensemble())
        self._populate_snapshot_combo()
        self._sync_tstar_default()
        if self._tstar_spin is not None:
            self._tstar_spin.setEnabled(self._selected_stage() is not None)
        if self.state.is_ensemble() and self._browser is not None:
            # populate() triggers the default Ensemble (median) row
            # selection, which fires model_selected → _refresh.
            self._browser.populate()
        else:
            self._refresh()

    def _on_model_selected(self, model_id) -> None:
        """Re-render every tab when the user picks a different model.

        The snapshot combo is repopulated first: seeds need not share
        the same latches (``best_clean`` exists only where the
        phase-3 probe fired), so the offered stages belong to the
        newly-selected seed, not to whichever one was showing before.
        """
        del model_id  # state.selected_model_id is the read source
        self._populate_snapshot_combo()
        self._refresh()

    # ------------------------------------------------------------------
    # Checkpoint snapshot selector
    # ------------------------------------------------------------------

    def _populate_snapshot_combo(self) -> None:
        """Offer the stage checkpoints of the currently-selected model.

        Per-seed rows offer that seed's own stages.  The Ensemble row
        offers the **intersection** of the members' stages — its
        recompute loads one checkpoint per member and aggregates, so a
        stage is only offerable when every aggregated member latched
        it.  The stage list is re-read on every selection change
        because seeds need not carry the same latches: ``best_clean``
        only exists where the phase-3 probe actually fired.
        """
        combo = self._snapshot_combo
        if combo is None:
            return
        model_dir = self._resolve_model_dir()
        if model_dir is None:
            combo.setVisible(False)
            return
        from dynamat.models.calibration.pinn.assessment.snapshot import (
            available_snapshot_stages,
        )
        if self.state.is_ensemble() and self.state.is_ensemble_row_selected():
            member_dirs = self._ensemble_member_dirs()
            per_member = [available_snapshot_stages(d) for d in member_dirs]
            common = (
                set.intersection(*(set(s) for s in per_member))
                if per_member else set()
            )
            # First member's listing preserves the canonical order.
            stages = [s for s in (per_member[0] if per_member else [])
                      if s in common]
        else:
            stages = available_snapshot_stages(model_dir)
        combo.setVisible(bool(stages))
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Exported CSVs (as written)", None)
        for stage in stages:
            combo.addItem(f"Recompute from: {stage}", stage)
        idx = combo.findData(current)
        combo.setCurrentIndex(max(idx, 0))
        combo.blockSignals(False)

    def _on_snapshot_changed(self, _index: int = 0) -> None:
        """Render the picked source; expensive regeneration is button-gated."""
        # T*_ref + Recompute only drive the recompute paths — the
        # as-written CSVs carry their reference baked in.
        recompute = self._selected_stage() is not None
        if self._tstar_spin is not None:
            self._tstar_spin.setEnabled(recompute)
        if self._recompute_btn is not None:
            self._recompute_btn.setEnabled(recompute)
        self._refresh()

    def _on_tstar_changed(self, _value: float = 0.0) -> None:
        """Re-render at the new reference; cached slices show instantly,
        anything else waits for Recompute (the spin fires per step —
        auto-generating here would pay a torch sweep per tick)."""
        self._tstar_user_set = True
        if self._selected_stage() is not None:
            self._refresh()

    def _on_recompute_clicked(self) -> None:
        """Pay the regeneration for the current (stage, T*_ref) + pin it."""
        if self._selected_stage() is None:
            return
        self._refresh(generate=True)
        # Pin the reference on the run's calibration config so the
        # Export page's rebuild slices the run's own surface CSVs at
        # the same value and dyn:hasSurfaceTstarRef round-trips.
        if self.state.calibration_config_form_data is None:
            self.state.calibration_config_form_data = {}
        self.state.calibration_config_form_data[
            f"{DYN_NS}hasSurfaceTstarRef"
        ] = self._tstar_ref()

    def _default_tstar_ref(self) -> float:
        """Data mid-envelope T*, or the generator's 0.15 without a dataset."""
        ranges = self._data_envelope()
        if ranges is None:
            return 0.15
        _eps, _rate, (_ts_lo, ts_hi) = ranges
        return round(ts_hi / 2.0, 3)

    def _sync_tstar_default(self) -> None:
        """Seed the T*_ref spin once, without clobbering a user choice.

        Priority: the run's pinned ``dyn:hasSurfaceTstarRef`` (present
        on reloaded runs whose surfaces were recomputed/rebuilt), then
        the dataset's mid-envelope, then the generator's 0.15.
        """
        if self._tstar_spin is None or self._tstar_user_set:
            return
        pinned = (self.state.calibration_config_form_data or {}).get(
            f"{DYN_NS}hasSurfaceTstarRef"
        )
        try:
            value = float(pinned) if pinned is not None else None
        except (TypeError, ValueError):
            value = None
        if value is None:
            value = self._default_tstar_ref()
        self._tstar_spin.blockSignals(True)
        self._tstar_spin.setValue(value)
        self._tstar_spin.blockSignals(False)
        self._tstar_user_set = False

    def _tstar_ref(self) -> float:
        """Reference T* for the recomputed slices."""
        if self._tstar_spin is None:
            return self._default_tstar_ref()
        return float(self._tstar_spin.value())

    def _selected_stage(self) -> str | None:
        """Stage tag behind the combo, or ``None`` for the exported CSVs.

        Checks ``isHidden()`` (the explicit-hide flag) rather than
        ``isVisible()`` — the latter is the composite "actually
        painted" state, False for any descendant of an unshown parent
        (page construction, tests), which would silently disable the
        recompute path.  Same distinction the view-mode snapshot in
        :class:`BaseWizardPage` relies on.
        """
        if self._snapshot_combo is None or self._snapshot_combo.isHidden():
            return None
        return self._snapshot_combo.currentData()

    def _stage_surface_dir(
        self, stage: str, generate: bool = False,
    ) -> Path | None:
        """Locate (or, with ``generate``, build) the cached surfaces dir.

        Surfaces land in a session-local temp tree (never inside the
        run folder — the export copies that tree wholesale, and a
        preview cache must not ship).  One subdir per (model,
        stage, T*_ref) — the model folder name is part of the key
        because an ensemble's seeds are different networks and a
        stage-only key would serve one seed's surfaces for another.
        Without ``generate`` a cache miss returns ``None`` so combo /
        spin changes stay cheap — the Recompute button pays the torch
        sweep.
        """
        model_dir = self._resolve_model_dir()
        if model_dir is None:
            return None
        if self._surface_cache_root is None:
            self._surface_cache_root = Path(
                tempfile.mkdtemp(prefix="dynamat_ood_surfaces_")
            )
        tstar_ref = self._tstar_ref()
        stage_root = (
            self._surface_cache_root
            / f"{model_dir.name}_{stage}_T{tstar_ref:.3f}"
        )
        surf_dir = stage_root / "surfaces"
        if surf_dir.is_dir() and any(surf_dir.glob("*.csv")):
            return surf_dir
        if not generate:
            return None
        try:
            if (
                self.state.is_ensemble()
                and self.state.is_ensemble_row_selected()
            ):
                generator = self._build_ensemble_generator(stage_root, stage)
            else:
                generator = self._build_seed_generator(
                    model_dir, stage_root, stage,
                )
            if generator is None:
                return None
            stage_root.mkdir(parents=True, exist_ok=True)
            # Slice at the user's T*_ref, over the data envelope when
            # one is loaded — the generator's own defaults (ε to 0.5,
            # rates 500-5000, T* box (0, 0.3) → ref 0.15) are
            # dataset-blind and put the σ tabs at a temperature ~2x
            # beyond the adiabatic data.
            ranges = self._data_envelope()
            if ranges is not None:
                (eps_lo, eps_hi), (rate_lo, rate_hi), (_ts_lo, ts_hi) = ranges
                generator.generate_all(
                    eps_range=(eps_lo, eps_hi),
                    edot_range=(rate_lo, rate_hi),
                    Tstar_range=(0.0, max(ts_hi, tstar_ref)),
                    Tstar_ref=tstar_ref,
                )
            else:
                generator.generate_all(Tstar_ref=tstar_ref)
        except Exception as e:
            logger.warning(
                "Surface regeneration from '%s' failed: %s", stage, e,
            )
            return None
        return surf_dir if surf_dir.is_dir() else None

    def _build_seed_generator(
        self, model_dir: Path, stage_root: Path, stage: str,
    ):
        """A :class:`SurfaceGenerator` over one loaded checkpoint."""
        from dynamat.models.calibration.pinn.assessment.run_battery import (
            resolve_run_file,
        )
        from dynamat.models.calibration.pinn.assessment.surfaces import (
            SurfaceGenerator,
        )
        from dynamat.models.calibration.pinn.forward.checkpoint import (
            load_constitutive_model,
        )
        # Same ctx derivation the run-folder loader uses — sibling
        # module of the wizard, deliberate private import.
        from ..state._run_folder_loader import _ctx_from_dataset

        checkpoint = resolve_run_file(model_dir, f"checkpoint_{stage}.pt")
        if checkpoint is None:
            return None
        dataset = self.state.dataset
        network, layer = load_constitutive_model(
            checkpoint,
            config=self.state.training_config,
            device="cpu",
            model=self.state.model,
            ctx=_ctx_from_dataset(dataset) if dataset is not None else None,
        )
        return SurfaceGenerator(
            network, layer, stage_root, "cpu",
            elastic_modulus=getattr(dataset, "elastic_modulus", None),
            support=(
                dataset.data_support()
                if dataset is not None and hasattr(dataset, "data_support")
                else None
            ),
            stage=stage,
        )

    def _build_ensemble_generator(self, stage_root: Path, stage: str):
        """An :class:`EnsembleSurfaceGenerator` over the member checkpoints.

        Loads ``checkpoint_<stage>.pt`` from **every aggregated
        member** and aggregates: NN columns become the pointwise
        median across the member networks, the analytic columns
        evaluate the ensemble's consensus parameter vector.  The stage
        combo only offers stages every member latched, so a missing
        member checkpoint here means the folder changed under the
        session — logged and skipped; ``None`` when no member loads.
        """
        from dynamat.models.calibration.pinn.assessment.run_battery import (
            resolve_run_file,
        )
        from dynamat.models.calibration.pinn.assessment.surfaces import (
            EnsembleSurfaceGenerator,
        )
        from dynamat.models.calibration.pinn.forward.checkpoint import (
            load_constitutive_model,
        )
        from dynamat.models.constitutive import JOHNSON_COOK

        from ..state._run_folder_loader import _ctx_from_dataset

        dataset = self.state.dataset
        ctx = _ctx_from_dataset(dataset) if dataset is not None else None
        member_dirs = self._ensemble_member_dirs()
        networks = []
        for member_dir in member_dirs:
            checkpoint = resolve_run_file(member_dir, f"checkpoint_{stage}.pt")
            if checkpoint is None:
                logger.warning(
                    "No '%s' checkpoint in member %s; skipping it in the "
                    "ensemble surface recompute.", stage, member_dir.name,
                )
                continue
            network, _layer = load_constitutive_model(
                checkpoint,
                config=self.state.training_config,
                device="cpu",
                model=self.state.model,
                ctx=ctx,
            )
            networks.append(network)
        if not networks:
            return None
        if len(networks) < len(member_dirs):
            logger.warning(
                "Ensemble surfaces recomputed over %d/%d members.",
                len(networks), len(member_dirs),
            )
        consensus = getattr(
            self.state.training_result, "consensus_params", None,
        ) or {}
        return EnsembleSurfaceGenerator(
            networks, consensus,
            self.state.model or JOHNSON_COOK,
            stage_root,
            ctx=ctx,
            device="cpu",
            elastic_modulus=getattr(dataset, "elastic_modulus", None),
            support=(
                dataset.data_support()
                if dataset is not None and hasattr(dataset, "data_support")
                else None
            ),
            stage=stage,
        )

    def _model_abbrev(self) -> str:
        """Active constitutive model's abbreviation (``JC`` / ``ZA``)."""
        return getattr(self.state.model, "abbrev", "") or "JC"

    def _apply_model_labels(self) -> None:
        """Key the build-time tab + legend captions to the active model.

        Set generically at construction (model not yet resolved); refreshed
        here so a ZA run reads "NN − ZA Residual" / "NN solid · ZA dashed".
        """
        if self._tab_widget is None:
            return  # UI not built yet (e.g. early _refresh in tests)
        abbrev = self._model_abbrev()
        # Residual heatmap is the 3rd tab (build order: σ vs ε, σ vs ε̇,
        # residual, strain-hardening).
        _RESIDUAL_TAB_INDEX = 2
        self._tab_widget.setTabText(_RESIDUAL_TAB_INDEX, f"NN − {abbrev} Residual")
        for key in ("sigma_vs_eps", "sigma_vs_edot"):
            legend = self._legends.get(key)
            if legend is not None:
                legend.set_caption(f"NN solid · {abbrev} dashed")

    def _refresh(self, generate: bool = False) -> None:
        """Locate the active surfaces dir (exported or stage cache) and render.

        ``generate`` is set only by the Recompute button — a cache
        miss on the plain path leaves the current plots standing and
        prompts for the button instead of silently paying the sweep.
        """
        self._apply_model_labels()
        artefact_dir = self._resolve_artefact_dir()
        if artefact_dir is None:
            self._info_label.setText(
                "No artefact directory in state — cannot locate surfaces/."
            )
            return
        stage = self._selected_stage()
        if stage is not None:
            surf_dir = self._stage_surface_dir(stage, generate=generate)
            if surf_dir is None:
                if not generate:
                    self._info_label.setText(
                        f"'{stage}' at T*_ref {self._tstar_ref():.3f} is "
                        "not cached yet — press Recompute Surfaces to "
                        "generate it." + self._envelope_text()
                    )
                    return
                self._info_label.setText(
                    f"Could not regenerate surfaces from '{stage}' — "
                    "see the log; falling back to the exported CSVs."
                )
                surf_dir = artefact_dir / "surfaces"
        else:
            surf_dir = artefact_dir / "surfaces"
        if not surf_dir.exists():
            self._info_label.setText(
                f"Surfaces directory missing at {surf_dir} — re-run "
                "training with surfaces enabled."
            )
            return
        self._info_label.setText(self._info_text(surf_dir, stage))

        self._plot_sigma_vs_eps(surf_dir)
        self._plot_sigma_vs_edot(surf_dir)
        self._plot_residual_heatmap(surf_dir)
        self._plot_strain_hardening(surf_dir)

    def _info_text(self, surf_dir: Path, stage: str | None = None) -> str:
        """Selection-aware breadcrumb for the info strip.

        Ensemble-row detection goes through
        :meth:`CalibrationState.is_ensemble_row_selected` so the
        sentinel rule stays in one place.  Appends the training-data
        envelope so the reader can tell extrapolation disagreement
        (grid regions no test reached — where NN and the analytic
        model legitimately diverge) from in-envelope misfit.
        """
        if stage is not None:
            source = (
                f"Recomputed from checkpoint '{stage}' at T*_ref "
                f"{self._tstar_ref():.3f} over the data envelope (session cache)"
            )
        else:
            # Name the stage the as-written CSVs describe.  Since
            # 2026-08-07 the training worker generates them from
            # best_clean (falling back to final) and records which in
            # the sidecar; folders written before that carry no sidecar
            # and are final-epoch by construction.
            payload = self._read_domain_sidecar(surf_dir) or {}
            written = payload.get("stage")
            epoch = payload.get("epoch")
            if written:
                which = f"from checkpoint '{written}'"
                if epoch is not None:
                    which += f" (ep {int(epoch)})"
            else:
                which = "from the final epoch (pre-sidecar run)"
            source = (
                f"Reading surfaces from: {surf_dir} (as written, {which})"
            )
        if self.state.is_ensemble():
            if self.state.is_ensemble_row_selected():
                n_members = (self._read_domain_sidecar(surf_dir) or {}).get(
                    "ensemble_size"
                )
                if n_members:
                    which = (
                        f"recomputed from checkpoint '{stage}'"
                        if stage is not None else "as written"
                    )
                    source = (
                        f"Ensemble — pointwise median across {n_members} "
                        f"member networks vs the consensus-parameter "
                        f"surface ({which}); reading {surf_dir}"
                    )
                else:
                    # Pre-ensemble-surfaces folder: the median member
                    # stands in.  Recompute produces the true aggregate.
                    source = (
                        f"Ensemble (median seed fallback) — this run has no "
                        f"ensemble-level surfaces; reading the median "
                        f"member's from {surf_dir}.  Recompute Surfaces "
                        f"builds the true cross-member aggregate."
                    )
            else:
                sel = self.state.selected_model_id
                source = (
                    f"Per-seed view (seed {sel + 1:02d}) — surfaces from {surf_dir}"
                )
        return source + self._envelope_text(surf_dir)

    def _envelope_text(self, surf_dir: Path | None = None) -> str:
        """Supported-span suffix for the info strip ('' if unknown).

        Reports the span a slice must lie in to be trusted, not the
        grid the surfaces were drawn over — the grid deliberately
        overshoots it.  See :meth:`_supported_domain` for why the rate
        ceiling here is the largest *sustained* rate rather than the
        pooled instantaneous maximum the old envelope text printed.
        """
        ranges = self._supported_domain(surf_dir)
        if ranges is None:
            return ""
        (eps_lo, eps_hi), (rate_lo, rate_hi), (ts_lo, ts_hi) = ranges
        del ts_lo
        return (
            f"\nSupported: ε {eps_lo:.3g}–{eps_hi:.3g}, rate {rate_lo:.0f}–"
            f"{rate_hi:.0f} /s, T* ≤ {ts_hi:.3g} — the network's input box "
            "intersected with the conditions the campaign sustained.  "
            "Shaded bands and dotted '(extrap)' curves fall outside it, "
            "where an NN-vs-model gap is extrapolation disagreement rather "
            "than misfit."
        )

    def _data_envelope(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
        """Dataset (ε, rate, T*) ranges, or ``None`` without a dataset."""
        dataset = self.state.dataset
        if dataset is None:
            return None
        try:
            eps = tuple(float(v) for v in dataset.strain_range)
            rate = tuple(abs(float(v)) for v in dataset.strain_rate_range)
            ts = tuple(float(v) for v in dataset.T_star_range)
        except (AttributeError, TypeError, ValueError):
            return None
        return (
            (min(eps), max(eps)),
            (min(rate), max(rate)),
            (min(ts), max(ts)),
        )

    def _read_domain_sidecar(self, surf_dir: Path) -> dict | None:
        """Parse ``surfaces/surface_domain.json``, ``None`` when absent.

        Written alongside the CSVs by
        :meth:`SurfaceGenerator.write_domain`.  Runs generated before
        2026-08-07 have no sidecar and fall back to the live dataset —
        see :meth:`_supported_domain`.
        """
        path = surf_dir / "surface_domain.json"
        if not path.exists():
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            return payload if isinstance(payload, dict) else None
        except (OSError, ValueError) as e:
            logger.debug("Unreadable surface domain sidecar %s: %s", path, e)
            return None

    def _supported_domain(
        self, surf_dir: Path | None = None,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None:
        """The (ε, rate, T*) spans a surface slice must lie in to be trusted.

        Resolution order:

        1. The ``supported`` block of the folder's sidecar — the
           intersection of the network's input box with the campaign's
           sustained-condition span, computed when the CSVs were
           written.  Correct even for a run reopened without a dataset.
        2. :meth:`CalibrationDataset.data_support` on the live dataset.
        3. :meth:`_data_envelope`, the pre-sidecar behaviour.

        Tiers 2 and 3 differ on the rate ceiling: the envelope's is the
        pooled instantaneous maximum (4743.5 /s on SS316), which some
        test's rate touched transiently, while the support ceiling is
        the largest *sustained* rate (3077.0 /s).  A 3500 /s load curve
        sits inside the former and outside the latter, and no specimen
        held 3500 /s — so tier 2 is the honest answer and tier 3 is
        only a fallback.

        Returns
        -------
        tuple or None
            ``((eps_lo, eps_hi), (rate_lo, rate_hi), (ts_lo, ts_hi))``,
            or ``None`` when no tier resolves.
        """
        if surf_dir is not None:
            payload = self._read_domain_sidecar(surf_dir)
            spans = (payload or {}).get("supported")
            if isinstance(spans, dict):
                try:
                    return (
                        (float(spans["eps"][0]), float(spans["eps"][1])),
                        (float(spans["rate"][0]), float(spans["rate"][1])),
                        (float(spans["tstar"][0]), float(spans["tstar"][1])),
                    )
                except (KeyError, IndexError, TypeError, ValueError) as e:
                    logger.debug("Malformed 'supported' block: %s", e)

        dataset = self.state.dataset
        if dataset is not None and hasattr(dataset, "data_support"):
            try:
                s = dataset.data_support()
                return (
                    (float(s["eps"][0]), float(s["eps"][1])),
                    (float(s["rate"][0]), float(s["rate"][1])),
                    (float(s["tstar"][0]), float(s["tstar"][1])),
                )
            except (KeyError, IndexError, TypeError, ValueError) as e:
                logger.debug("data_support() unusable: %s", e)
        return self._data_envelope()

    def _overlay_envelope(
        self, plot: Any, axis: str, surf_dir: Path | None = None,
    ) -> None:
        """Shade every unsupported part of a rendered plot's axes.

        Both sides of every axis, not just the upper one.  The low-rate
        shoulder is the load-bearing case: the network's ``f_rate``
        branch is scaled over the campaign's sustained-rate envelope,
        so below that floor it is evaluated off its ``[0, 1]`` axis and
        folds non-monotonically — measured on SS316 the NN reads
        +37.0 MPa against the analytic surface at 218 /s and +27.6 at
        318 /s, against under 1 MPa in-support.  The low-strain
        shoulder on the heatmap has the same standing and was never
        drawn before.

        Parameters
        ----------
        plot : BasePlotWidget
            The just-rendered plot.  Needs the matplotlib backend
            (``get_axes``); the plotly fallback silently skips the
            overlay — same degradation as the log-x switch.
        axis : {"strain", "rate", "heatmap"}
            Which axes carry which quantity: ``strain`` shades the ε
            x-axis, ``rate`` the ε̇ (log) x-axis, ``heatmap`` shades ε̇
            on x and ε on y.
        surf_dir : pathlib.Path, optional
            Folder whose sidecar defines the supported span; ``None``
            resolves from the live dataset only.
        """
        ranges = self._supported_domain(surf_dir)
        if ranges is None or not hasattr(plot, "get_axes"):
            return
        (eps_lo, eps_hi), (rate_lo, rate_hi), _ts = ranges
        try:
            ax = plot.get_axes()
            span_style = {"color": "gray", "alpha": 0.12, "zorder": 0}
            line_style = {
                "color": "gray", "linestyle": ":", "linewidth": 1.0,
                "alpha": 0.8,
            }

            def shade_x(lo: float, hi: float) -> None:
                x_lo, x_hi = ax.get_xlim()
                if x_lo < lo:
                    ax.axvspan(x_lo, lo, **span_style)
                    ax.axvline(lo, **line_style)
                if x_hi > hi:
                    ax.axvspan(hi, x_hi, **span_style)
                    ax.axvline(hi, **line_style)
                ax.set_xlim(x_lo, x_hi)

            def shade_y(lo: float, hi: float) -> None:
                y_lo, y_hi = ax.get_ylim()
                if y_lo < lo:
                    ax.axhspan(y_lo, lo, **span_style)
                    ax.axhline(lo, **line_style)
                if y_hi > hi:
                    ax.axhspan(hi, y_hi, **span_style)
                    ax.axhline(hi, **line_style)
                ax.set_ylim(y_lo, y_hi)

            if axis == "strain":
                shade_x(eps_lo, eps_hi)
            elif axis == "rate":
                shade_x(rate_lo, rate_hi)
            elif axis == "heatmap":
                shade_x(rate_lo, rate_hi)
                shade_y(eps_lo, eps_hi)
            plot.refresh()
        except Exception as e:
            logger.debug("Envelope overlay skipped: %s", e)

    @staticmethod
    def _extrapolated(value: float, span: tuple[float, float]) -> bool:
        """True when ``value`` falls outside the supported ``span``."""
        return not (span[0] <= value <= span[1])

    @staticmethod
    def _dim(color: str) -> str:
        """Desaturate a hex colour toward gray for an extrapolated trace.

        Keeps the trace visible and keeps its position in the colormap
        readable — a flat gray for every extrapolated slice would make
        the first and last curve indistinguishable from each other.
        """
        try:
            r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
        except (ValueError, IndexError):
            return "#999999"
        lum = int(0.299 * r + 0.587 * g + 0.114 * b)
        mix = lambda c: int(round(0.25 * c + 0.75 * lum))  # noqa: E731
        return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"

    def _resolve_model_dir(self) -> Path | None:
        """Run folder of the model the browser currently has selected.

        Selection-aware, and deliberately *not* conditioned on what
        the folder contains:

        - Single-seed: ``state.output_dir``.
        - Ensemble + per-seed row: that seed's ``output_dir``.
        - Ensemble + Ensemble row: the ensemble run folder itself
          (``state.output_dir``).  The Ensemble row means the
          cross-member aggregate — its surfaces live at the ensemble
          root (written by the merge) or come out of the multi-member
          recompute, never out of one member's folder.

        This is the "which model am I looking at?" question, which
        the checkpoint selector and the regeneration cache key both
        ask.  :meth:`_resolve_artefact_dir` layers the separate
        "…and does it hold as-written surface CSVs?" question on top;
        keeping them apart is what lets a run with checkpoints but no
        exported ``surfaces/`` still offer its stages.
        """
        if not self.state.is_ensemble() or self.state.is_ensemble_row_selected():
            return Path(self.state.output_dir) if self.state.output_dir else None
        result = self.state.training_result
        if result is None:
            return None
        seed_idx = self.state.active_seed_index()
        if seed_idx is None:
            return None
        try:
            seed_dir = result.seed_results[seed_idx].output_dir
            return Path(seed_dir) if seed_dir else None
        except (IndexError, AttributeError):
            return None

    def _median_seed_dir(self) -> Path | None:
        """The median member's run folder — the legacy representative.

        Only consulted as the as-written fallback for ensembles that
        predate ensemble-level surfaces (no ``surfaces/`` at the
        ensemble root and nothing recomputed yet); the info strip
        labels that state explicitly.
        """
        result = self.state.training_result
        if result is None:
            return None
        try:
            seed_dir = result.seed_results[
                getattr(result, "median_seed_index", 0)
            ].output_dir
            return Path(seed_dir) if seed_dir else None
        except (IndexError, AttributeError):
            return None

    def _ensemble_member_dirs(self) -> list[Path]:
        """Aggregated members' run folders, in member order.

        The stage-matched subset (``aggregated_seed_indices``) — the
        same members whose parameters the card's consensus describes —
        falling back to every member when the result predates the
        stage bookkeeping.  These folders hold the checkpoints the
        Ensemble-row recompute loads one network from each.
        """
        result = self.state.training_result
        seed_results = getattr(result, "seed_results", None) or []
        idx = (
            getattr(result, "aggregated_seed_indices", None)
            or list(range(len(seed_results)))
        )
        dirs: list[Path] = []
        for i in idx:
            try:
                d = seed_results[i].output_dir
            except (IndexError, AttributeError):
                continue
            if d:
                dirs.append(Path(d))
        return dirs

    def _resolve_artefact_dir(self) -> Path | None:
        """Read source for the "Exported CSVs (as written)" combo entry.

        The selected model's folder, with a ``surfaces/``-exists guard
        on the single-seed branch only.  The asymmetry is inherited,
        not intended: an ensemble seed folder is returned unchecked
        and the per-tab CSV reads report "not located" themselves.
        Left as-is deliberately — unifying it changes what the page
        displays for a seed with no exported surfaces, which is a
        separate call from the snapshot work.

        Ensemble row: the ensemble root when it carries ensemble-level
        ``surfaces/`` (every merged ensemble does), else the median
        member's folder — the legacy representative for ensembles that
        predate ensemble surfaces, labelled as such by the info strip.

        See Also
        --------
        _resolve_model_dir : the unconditional selection resolver the
            checkpoint selector and the regeneration cache use.
        """
        if not self.state.is_ensemble():
            root = self._resolve_model_dir()
            if root is None:
                return None
            return root if (root / "surfaces").exists() else None
        if self.state.is_ensemble_row_selected():
            root = self._resolve_model_dir()
            if root is not None and (root / "surfaces").is_dir():
                return root
            return self._median_seed_dir()
        return self._resolve_model_dir()

    # ------------------------------------------------------------------
    # σ vs ε (rate-coded)
    # ------------------------------------------------------------------

    def _plot_sigma_vs_eps(self, surf_dir: Path) -> None:
        """Render σ vs ε with one curve pair per strain rate.

        Mirrors notebook cell ``20``.  Reads ``sigma_vs_eps.csv``,
        finds the ``sigma_nn_<rate>`` / ``<model_column>_<rate>`` column
        pairs (analytic column keyed per model — ``sigma_jc`` / ``sigma_za``),
        and plots them in a single tab coloured by the plasma
        colormap.  NN solid + JC dashed share a colour per rate so
        the user can read agreement at a glance.
        """
        plot = self._plots.get("sigma_vs_eps")
        legend = self._legends.get("sigma_vs_eps")
        if plot is None:
            return
        plot.clear()

        csv_path = surf_dir / "sigma_vs_eps.csv"
        if not csv_path.exists():
            plot.set_title(f"σ vs ε — {csv_path.name} not found")
            plot.refresh()
            return

        try:
            from matplotlib import colormaps
        except ImportError:
            plot.refresh()
            return

        try:
            strain, nn_by_rate, jc_by_rate = self._read_rate_indexed_csv(
                csv_path, x_col="strain", prefix_nn="sigma_nn_",
                prefix_jc=f"{self.state.model.stress_column}_",
            )
            if not nn_by_rate:
                plot.set_title("σ vs ε — no NN columns in CSV")
                plot.refresh()
                return

            rates = sorted(nn_by_rate.keys())
            # Rate slices are the 500 /s MAT_224 lattice, whose
            # rounding puts the first and last outside the sustained
            # span by construction — those get dimmed and relabelled
            # rather than dropped, so the shoulder stays visible and
            # legible as extrapolation.
            ranges = self._supported_domain(surf_dir)
            rate_span = ranges[1] if ranges else None
            cmap = colormaps["plasma"]
            specs: list[TraceSpec] = []
            n_extrap = 0
            for i, rate in enumerate(rates):
                t = (i / max(len(rates) - 1, 1)) * 0.8 + 0.1
                r, g, b, _ = cmap(t)
                color = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
                out = rate_span is not None and self._extrapolated(rate, rate_span)
                n_extrap += out
                nn_style = {
                    "color": self._dim(color) if out else color,
                    "linestyle": ":" if out else "-",
                    "linewidth": 1.2 if out else 1.5,
                }
                specs.append(TraceSpec(
                    x=strain, y=nn_by_rate[rate],
                    label=f"NN {rate:.0f}/s" + (" (extrap)" if out else ""),
                    style=nn_style,
                ))
                jc = jc_by_rate.get(rate)
                if jc is not None:
                    specs.append(TraceSpec(
                        x=strain, y=jc,
                        label=None,  # legend is the colormap strip, not per-trace
                        style={
                            "color": nn_style["color"],
                            "linestyle": "--", "linewidth": 0.8,
                            "alpha": 0.5 if out else 1.0,
                        },
                    ))
            plot.plot_traces(specs)
            plot.set_xlabel("Strain")
            plot.set_ylabel("Stress (MPa)")
            title = f"σ vs ε (NN solid, {self._model_abbrev()} dashed)"
            if n_extrap:
                title += f" — {n_extrap} rate slice(s) extrapolated"
            plot.set_title(title)
            plot.enable_grid()
            plot.refresh()
            self._overlay_envelope(plot, "strain", surf_dir)

            if legend is not None and rates:
                legend.set_range(rates[0], rates[-1])
        except Exception as e:
            logger.warning("Failed to plot σ vs ε: %s", e)

    # ------------------------------------------------------------------
    # σ vs ε̇ (strain-coded, log-x)
    # ------------------------------------------------------------------

    def _plot_sigma_vs_edot(self, surf_dir: Path) -> None:
        """Render σ vs ε̇ on a log-x axis with one curve pair per strain.

        Mirrors notebook cell ``22``.  Column prefix differs from
        Tab 1 — here NN columns are named ``sigma_nn_eps<strain>``
        and the analytic counterparts ``<model_column>_eps<strain>``
        (``sigma_jc`` / ``sigma_za`` per model).  Switches the
        x-axis to log scale via :meth:`Axes.set_xscale` when the
        matplotlib backend is available; falls back to linear
        otherwise.
        """
        plot = self._plots.get("sigma_vs_edot")
        legend = self._legends.get("sigma_vs_edot")
        if plot is None:
            return
        plot.clear()

        csv_path = surf_dir / "sigma_vs_edot.csv"
        if not csv_path.exists():
            plot.set_title(f"σ vs ε̇ — {csv_path.name} not found")
            plot.refresh()
            return

        try:
            from matplotlib import colormaps
        except ImportError:
            plot.refresh()
            return

        try:
            edot, nn_by_strain, jc_by_strain = self._read_rate_indexed_csv(
                csv_path, x_col="strain_rate",
                prefix_nn="sigma_nn_eps",
                prefix_jc=f"{self.state.model.stress_column}_eps",
            )
            if not nn_by_strain:
                plot.set_title("σ vs ε̇ — no NN columns in CSV")
                plot.refresh()
                return

            strains = sorted(nn_by_strain.keys())
            # Here the *curves* are strain slices and the x-axis is
            # rate, so the two marks are orthogonal: a curve dims when
            # its own strain is unsupported, and the shaded x-bands
            # below/above the sustained-rate span cut across all of
            # them.  On SS316 roughly half this axis is below the rate
            # floor, which is where NN and analytic diverge by 30+ MPa.
            ranges = self._supported_domain(surf_dir)
            eps_span = ranges[0] if ranges else None
            cmap = colormaps["viridis"]
            specs: list[TraceSpec] = []
            n_extrap = 0
            for i, eps in enumerate(strains):
                t = (i / max(len(strains) - 1, 1)) * 0.8 + 0.1
                r, g, b, _ = cmap(t)
                color = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
                out = eps_span is not None and self._extrapolated(eps, eps_span)
                n_extrap += out
                nn_style = {
                    "color": self._dim(color) if out else color,
                    "linestyle": ":" if out else "-",
                    "linewidth": 1.2 if out else 1.5,
                }
                specs.append(TraceSpec(
                    x=edot, y=nn_by_strain[eps],
                    label=f"NN ε={eps:.2f}" + (" (extrap)" if out else ""),
                    style=nn_style,
                ))
                jc = jc_by_strain.get(eps)
                if jc is not None:
                    specs.append(TraceSpec(
                        x=edot, y=jc,
                        label=None,
                        style={
                            "color": nn_style["color"],
                            "linestyle": "--", "linewidth": 0.8,
                            "alpha": 0.5 if out else 1.0,
                        },
                    ))
            plot.plot_traces(specs)
            plot.set_xlabel("Strain Rate (/s)")
            plot.set_ylabel("Stress (MPa)")
            title = "σ vs ε̇"
            if n_extrap:
                title += f" — {n_extrap} strain slice(s) extrapolated"
            plot.set_title(title)
            plot.enable_grid()

            # Switch to log-x via the underlying axes when matplotlib
            # is the backend.  Plotly fallback stays linear.
            if hasattr(plot, "get_axes"):
                try:
                    plot.get_axes().set_xscale("log")
                except Exception:
                    logger.debug(
                        "Log x-scale unavailable on this backend; staying linear",
                        exc_info=True,
                    )
            plot.refresh()
            self._overlay_envelope(plot, "rate", surf_dir)

            if legend is not None and strains:
                legend.set_range(strains[0], strains[-1])
        except Exception as e:
            logger.warning("Failed to plot σ vs ε̇: %s", e)

    # ------------------------------------------------------------------
    # Residual heatmap
    # ------------------------------------------------------------------

    def _plot_residual_heatmap(self, surf_dir: Path) -> None:
        """Render the NN − JC residual heatmap over the (ε, ε̇) grid.

        Mirrors notebook cell ``24``.  Drops directly into matplotlib
        via :meth:`Axes.pcolormesh` because there's no portable
        heatmap primitive in the plot widget's plot_traces path.
        Uses a symmetric diverging RdBu colormap so positive /
        negative bands are visually obvious; the rate axis goes log
        because the surface generator samples rates logarithmically.
        """
        plot = self._plots.get("residual_heatmap")
        if plot is None:
            return
        # Drop the prior colorbar BEFORE clearing the axes — matplotlib
        # raises if you remove a colorbar whose parent axes is gone.
        if self._residual_cbar is not None:
            try:
                self._residual_cbar.remove()
            except Exception:
                logger.debug(
                    "Prior residual colorbar could not be removed", exc_info=True,
                )
            self._residual_cbar = None
        plot.clear()

        csv_path = surf_dir / "residual_surface.csv"
        if not csv_path.exists():
            plot.set_title(f"Residual heatmap — {csv_path.name} not found")
            plot.refresh()
            return

        if not hasattr(plot, "get_axes"):
            plot.set_title("Residual heatmap needs matplotlib backend")
            plot.refresh()
            return

        try:
            strain: list[float] = []
            edot: list[float] = []
            residual: list[float] = []
            with open(csv_path, "r", newline="") as f:
                for row in csv.DictReader(f):
                    strain.append(float(row["strain"]))
                    edot.append(float(row["strain_rate"]))
                    residual.append(float(row["residual"]))

            if not strain:
                plot.set_title("Residual heatmap — CSV empty")
                plot.refresh()
                return

            eps_unique = np.sort(np.unique(np.asarray(strain)))
            edot_unique = np.sort(np.unique(np.asarray(edot)))
            n_eps, n_edot = len(eps_unique), len(edot_unique)

            # Reshape via index lookup — preserves order whether the
            # CSV iterates ε or ε̇ first.
            eps_index = {v: i for i, v in enumerate(eps_unique)}
            edot_index = {v: i for i, v in enumerate(edot_unique)}
            Z = np.full((n_eps, n_edot), np.nan)
            for s, e, r in zip(strain, edot, residual):
                Z[eps_index[s], edot_index[e]] = r

            v_abs = float(np.nanmax(np.abs(Z))) if np.isfinite(Z).any() else 1.0
            if v_abs == 0:
                v_abs = 1.0

            ax = plot.get_axes()
            im = ax.pcolormesh(
                edot_unique, eps_unique, Z,
                cmap="RdBu_r", shading="auto",
                vmin=-v_abs, vmax=v_abs,
            )
            try:
                ax.set_xscale("log")
            except Exception:
                logger.debug(
                    "Log x-scale unavailable on the heatmap axes; staying linear",
                    exc_info=True,
                )
            ax.set_xlabel("Strain Rate (/s)")
            ax.set_ylabel("Strain")
            # σ_JC / σ_ZA per the active model's analytic-stress column.
            _analytic = "σ_" + self.state.model.stress_column.split("_", 1)[-1].upper()
            ax.set_title(f"σ_NN − {_analytic} Residual")
            try:
                self._residual_cbar = plot.figure.colorbar(
                    im, ax=ax, label="MPa",
                )
            except Exception:
                logger.debug(
                    "Residual colorbar could not be attached", exc_info=True,
                )
            plot.refresh()
            self._overlay_envelope(plot, "heatmap", surf_dir)
        except Exception as e:
            logger.warning("Failed to plot residual heatmap: %s", e)

    # ------------------------------------------------------------------
    # Strain hardening rate (dσ/dε)
    # ------------------------------------------------------------------

    def _plot_strain_hardening(self, surf_dir: Path) -> None:
        """Render dσ/dε vs ε for NN and JC with a zero reference line.

        Mirrors notebook cell ``26``.  Reads ``sensitivity.csv``
        (columns ``strain`` / ``dsigma_deps_nn`` / ``dsigma_deps_jc``)
        and overlays the two tangent-modulus curves on a single axes.
        A horizontal reference line at 0 MPa makes negative
        excursions — where thermal softening starts overtaking work
        hardening — instantly readable.
        """
        plot = self._plots.get("strain_hardening")
        if plot is None:
            return
        plot.clear()

        csv_path = surf_dir / "sensitivity.csv"
        if not csv_path.exists():
            plot.set_title(
                f"Strain Hardening Rate — {csv_path.name} not found"
            )
            plot.refresh()
            return

        try:
            strain: list[float] = []
            nn: list[float] = []
            jc: list[float] = []
            with open(csv_path, "r", newline="") as f:
                for row in csv.DictReader(f):
                    strain.append(float(row["strain"]))
                    nn.append(float(row["dsigma_deps_nn"]))
                    jc.append(float(row["dsigma_deps_jc"]))

            if not strain:
                plot.set_title("Strain Hardening Rate — CSV empty")
                plot.refresh()
                return

            strain_arr = np.asarray(strain)
            specs = [
                TraceSpec(
                    x=strain_arr, y=np.asarray(nn),
                    label="dσ/dε NN",
                    style={"color": "#1f77b4", "linestyle": "-", "linewidth": 1.2},
                ),
                TraceSpec(
                    x=strain_arr, y=np.asarray(jc),
                    label=f"dσ/dε {self._model_abbrev()}",
                    style={"color": "#d62728", "linestyle": "--", "linewidth": 1.2},
                ),
            ]
            plot.plot_traces(specs)
            if hasattr(plot, "add_reference_line"):
                try:
                    plot.add_reference_line(
                        "h", 0.0, color="gray", linestyle="-",
                        alpha=0.7, label="0",
                    )
                except Exception:
                    logger.debug(
                        "Zero reference line skipped (backend lacks support)",
                        exc_info=True,
                    )
            plot.set_xlabel("Strain")
            plot.set_ylabel("dσ/dε (MPa)")
            plot.set_title(f"Strain Hardening Rate: NN vs {self._model_abbrev()}")
            plot.enable_grid()
            plot.refresh()
            self._overlay_envelope(plot, "strain")
        except Exception as e:
            logger.warning("Failed to plot strain hardening rate: %s", e)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _read_rate_indexed_csv(
        self,
        csv_path: Path,
        *,
        x_col: str,
        prefix_nn: str,
        prefix_jc: str,
    ) -> tuple[np.ndarray, dict[float, np.ndarray], dict[float, np.ndarray]]:
        """Parse a wide CSV with one NN and one JC column per scalar value.

        Used by both line-plot tabs.  Returns ``(x_array, nn_by_key,
        jc_by_key)`` where the dict keys are the trailing scalar in
        each ``<prefix><value>`` column header.  Headers that don't
        parse as floats are silently skipped — typically the file
        has none, but guarding here keeps us robust if the surface
        generator ever adds non-numeric annotation columns.
        """
        rows: list[dict[str, str]] = []
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            for row in reader:
                rows.append(row)

        if not rows:
            return np.array([]), {}, {}

        x_vals = np.asarray([float(r[x_col]) for r in rows])
        nn_by: dict[float, np.ndarray] = {}
        jc_by: dict[float, np.ndarray] = {}

        def _parse(header: str, prefix: str) -> float | None:
            if not header.startswith(prefix):
                return None
            try:
                return float(header[len(prefix):])
            except ValueError:
                return None

        for h in headers:
            key = _parse(h, prefix_nn)
            if key is not None:
                nn_by[key] = np.asarray([float(r[h]) for r in rows])
                continue
            key = _parse(h, prefix_jc)
            if key is not None:
                jc_by[key] = np.asarray([float(r[h]) for r in rows])
        return x_vals, nn_by, jc_by

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset every plot + the info strip after a restart."""
        if self._browser is not None:
            self._browser.clear()
        if self._info_label:
            self._info_label.setText("Artefacts not located yet.")
        # Drop the heatmap colorbar before clearing axes — see the
        # __init__ comment for why this is tracked separately.
        if self._residual_cbar is not None:
            try:
                self._residual_cbar.remove()
            except Exception:
                logger.debug(
                    "Heatmap colorbar could not be removed during reset",
                    exc_info=True,
                )
            self._residual_cbar = None
        for plot in self._plots.values():
            if plot:
                plot.clear()
        for legend in self._legends.values():
            if legend:
                legend.set_range(0.0, 0.0)
