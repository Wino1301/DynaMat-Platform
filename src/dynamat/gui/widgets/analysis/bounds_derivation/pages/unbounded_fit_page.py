"""Unbounded fit page — free reference fit, bootstrap sigma, corridor proposal.

Role
----
Page 3 of the bounds-derivation wizard.  The user picks the model
family, the reference strain rate the card will anchor at, which
parameters are held (m is unidentifiable from adiabatic SHPB data and
defaults to held), and the bootstrap settings; Run Fit executes the
box-less LM fit plus the cluster bootstrap in a worker thread.  The
results land in two tables — fitted θ ± σ, and the corridor proposal
(center ± k·σ_bootstrap) with per-edge editing — and the fit overlays
the dataset in the plot pane (table-plot pair idiom), both drawn only
where the fit read them: inside each test's loading window.

Held parameters take their corridor from the predecessor card
(``carried_over`` provenance) when one exists; otherwise the row is
flagged for manual entry and the export validation holds until both
edges are typed.

Every Lower / Upper cell is hand-editable (double-click) — the ±k·σ
proposal is a suggestion, and the operator may widen edges the dataset
under-constrains.  Both the raw proposal and the authored corridors are
recorded in the derivation JSON, so the editing trail survives on disk.
(A structured widen-against-condition-priors action — e.g. corridors
from quasi-static campaigns — is deferred until such priors exist as
cards to reference.)

Ontology Terms
--------------
- ``dyn:hasReferenceStrainRate`` — the load-bearing anchor the fit runs
  at and the card declares.
- ``dyn:hasSurfaceTstarRef`` — informational card field edited here.
- ``dyn:hasProposalSigmaMultiplier`` — the k spin box.
- ``dyn:hasCorridorProvenanceFlag`` — ``carried_over`` rows.

Related Modules
---------------
- :mod:`dynamat.models.calibration.bounds.engine` — the numerics the
  worker runs.
- :mod:`..workers` — :class:`BoundsFitWorker`.
- :mod:`..derivation_wizard` — hosts this page.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QLabel, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import value_colors
from ...strength_model_calibration.constants import (
    MODEL_JOHNSON_COOK, MODEL_ZERILLI_ARMSTRONG,
)
from ..workers import BoundsFitWorker

logger = logging.getLogger(__name__)

# Corridor-table columns.  Lower/Upper are the editable pair.
_COL_PARAM = 0
_COL_LOWER = 1
_COL_UPPER = 2
_COL_SOURCE = 3

#: Parameters held by default per family — m is unidentifiable from
#: adiabatic SHPB data (no independent temperature sweep), so its
#: corridor is carried over rather than derived.
_DEFAULT_HELD = {"m"}


class UnboundedFitPage(BaseWizardPage):
    """Free fit + bootstrap + corridor authoring.

    Reads ``state.dataset`` (from the exploration page); writes
    ``fit_result`` / ``fit_model`` / ``bootstrap_sigma`` / ``corridors``
    / ``carried_over`` / the card-reference fields to
    :class:`~..state.BoundsState`.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)
        self.setTitle("Unbounded Reference Fit")
        self.setSubTitle(
            "Fit the model with no box, bootstrap the test-to-test "
            "scatter, and author the corridor proposal."
        )

        self._family_combo: QComboBox | None = None
        self._edot_spin: QDoubleSpinBox | None = None
        self._edot_hint: QLabel | None = None
        self._tstar_spin: QDoubleSpinBox | None = None
        self._hold_row: QHBoxLayout | None = None
        self._hold_controls: list[tuple[str, QCheckBox, QDoubleSpinBox]] = []
        self._replicates_spin: QSpinBox | None = None
        self._seed_spin: QSpinBox | None = None
        self._k_spin: QDoubleSpinBox | None = None
        self._run_btn: QPushButton | None = None
        self._repropose_btn: QPushButton | None = None
        self._theta_table: QTableWidget | None = None
        self._corridor_table: QTableWidget | None = None
        self._plot = None
        self._worker: BoundsFitWorker | None = None
        self._populating = False
        # Per-parameter corridor provenance for the current table rows:
        # "derived" | "carried" | "manual".
        self._row_kind: dict[str, str] = {}
        # Predecessor card info resolved on entry / family change.
        self._pred_corridors: dict[str, tuple] = {}
        self._pred_label: str | None = None
        # Reference rate the current fit actually ran at — compared
        # against the spin box in validatePage (an edited anchor
        # invalidates the C evidence).
        self._fit_edot_ref: float | None = None
        self._defaults_loaded = False

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()
        # Half the width to the plot, half to the controls + tables —
        # the two result tables sit side by side in the left pane.
        splitter, params_layout, plot_layout = self._create_splitter_layout(
            sizes=[500, 500],
        )
        layout.addWidget(splitter, stretch=1)

        # ── Fit configuration ──
        cfg = self._create_group_box("Fit Configuration")
        form = QFormLayout(cfg)

        self._family_combo = QComboBox()
        self._family_combo.addItem("Johnson-Cook", MODEL_JOHNSON_COOK)
        self._family_combo.addItem("Zerilli-Armstrong", MODEL_ZERILLI_ARMSTRONG)
        self._family_combo.currentIndexChanged.connect(self._on_family_changed)
        form.addRow("Model family:", self._family_combo)

        self._edot_spin = QDoubleSpinBox()
        self._edot_spin.setRange(1e-6, 1e9)
        self._edot_spin.setDecimals(3)
        self._edot_spin.setValue(1.0)
        self._edot_spin.setToolTip(
            "Reference strain rate the card anchors at "
            "(dyn:hasReferenceStrainRate).  The rate-term corridor is "
            "meaningless without it — the fit runs against this value."
        )
        form.addRow("Reference strain rate (1/s):", self._edot_spin)
        self._edot_hint = QLabel("")
        self._edot_hint.setStyleSheet("color: gray; font-style: italic;")
        form.addRow("", self._edot_hint)

        self._tstar_spin = QDoubleSpinBox()
        self._tstar_spin.setRange(0.0, 1.0)
        self._tstar_spin.setDecimals(3)
        self._tstar_spin.setSingleStep(0.01)
        self._tstar_spin.setValue(0.08)
        self._tstar_spin.setToolTip(
            "Informational recommended T* evaluation slice recorded on "
            "the card (dyn:hasSurfaceTstarRef) — seeds run defaults and "
            "the OOD surface pages; not consumed by the fit."
        )
        form.addRow("Surface T* ref (informational):", self._tstar_spin)

        hold_container = QWidget()
        self._hold_row = QHBoxLayout(hold_container)
        self._hold_row.setContentsMargins(0, 0, 0, 0)
        form.addRow("Hold fixed:", hold_container)

        self._replicates_spin = QSpinBox()
        self._replicates_spin.setRange(10, 1000)
        self._replicates_spin.setValue(50)
        self._replicates_spin.setToolTip(
            "Cluster-bootstrap replicates (whole-test resample + refit). "
            "Each is a seconds-scale fit; 40 replicates ≈ 70 s on a "
            "22-test campaign."
        )
        form.addRow("Bootstrap replicates:", self._replicates_spin)

        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 999_999)
        self._seed_spin.setValue(0)
        form.addRow("Bootstrap seed:", self._seed_spin)

        params_layout.addWidget(cfg)

        self._run_btn = QPushButton("Run Unbounded Fit")
        self._run_btn.clicked.connect(self._on_run)
        params_layout.addWidget(self._run_btn)

        # ── Result tables, side by side (fitted θ | corridor) ──
        tables_row = QHBoxLayout()

        theta_group = self._create_group_box("Fitted Parameters (unbounded)")
        tg = QVBoxLayout(theta_group)
        self._theta_table = QTableWidget(0, 4)
        self._theta_table.setHorizontalHeaderLabels(
            ["Parameter", "Value", "σ bootstrap", "σ Jacobian"],
        )
        self._theta_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers)
        self._theta_table.horizontalHeader().setStretchLastSection(True)
        tg.addWidget(self._theta_table)
        tables_row.addWidget(theta_group, stretch=1)

        cor_group = self._create_group_box("Corridor Proposal")
        cg = QVBoxLayout(cor_group)
        k_row = QHBoxLayout()
        k_row.addWidget(QLabel("k (± k·σ):"))
        self._k_spin = QDoubleSpinBox()
        self._k_spin.setRange(0.1, 10.0)
        self._k_spin.setSingleStep(0.5)
        self._k_spin.setValue(2.0)
        k_row.addWidget(self._k_spin)
        self._repropose_btn = QPushButton("Re-propose")
        self._repropose_btn.setToolTip(
            "Rebuild every derived corridor as center ± k·σ_bootstrap — "
            "discards hand edits on derived rows (carried-over rows are "
            "kept)."
        )
        self._repropose_btn.clicked.connect(self._propose_corridors)
        self._repropose_btn.setEnabled(False)
        k_row.addWidget(self._repropose_btn)
        k_row.addStretch()
        cg.addLayout(k_row)

        self._corridor_table = QTableWidget(0, 4)
        self._corridor_table.setHorizontalHeaderLabels(
            ["Parameter", "Lower", "Upper", "Source"],
        )
        self._corridor_table.setToolTip(
            "Double-click a Lower or Upper cell to edit the corridor "
            "by hand."
        )
        self._corridor_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed,
        )
        self._corridor_table.horizontalHeader().setStretchLastSection(True)
        cg.addWidget(self._corridor_table)
        tables_row.addWidget(cor_group, stretch=1)

        params_layout.addLayout(tables_row, stretch=1)

        # ── Plot pane ──
        self._plot = self._create_plot(layout=plot_layout, label="Fit Overlay")
        note = QLabel(
            "Solid = observed (rate-coloured) · Dashed = unbounded fit · "
            "loading window only"
        )
        note.setStyleSheet("color: gray; font-style: italic;")
        plot_layout.addWidget(note)

        self._add_status_area()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initializePage(self) -> None:
        """Load fit defaults once, on first entry only.

        Re-entry leaves the user's edits alone — the guard is what makes
        stepping back from Export non-destructive.

        A fit made stale by a new dataset keeps its own tables and plot
        on screen, marked as such; drawing it over the new data would
        show a fit that was never made.

        See Also
        --------
        PyQt6.QtWidgets.QWizardPage.initializePage : Base behaviour.
        """
        super().initializePage()
        if not self._defaults_loaded:
            self._load_defaults()
            self._defaults_loaded = True
        if self.state.fit_is_stale():
            self.set_status(
                "The dataset changed after the last fit - run the fit "
                "again before advancing.",
                is_error=True,
            )
        elif self.state.has_fit():
            self._render_result()
        else:
            self.set_status(
                "Configure the fit and click Run Unbounded Fit.",
            )

    def _load_defaults(self) -> None:
        """Seed the controls from the predecessor card + dataset.

        A wizard opened through Revise seeds from the revised card
        instead of resolving the newest live one: its family preselects
        the combo, its corridors become the Prior column, and its
        recorded bootstrap settings land in the spins (via the state
        fields the wizard seeded).
        """
        source = getattr(self.state, "revise_source", None)
        if source is not None:
            idx = self._family_combo.findData(source.model_family)
            if idx >= 0:
                self._family_combo.blockSignals(True)
                self._family_combo.setCurrentIndex(idx)
                self._family_combo.blockSignals(False)
        self._rebuild_hold_row()
        if source is not None:
            pred_edot, pred_tstar = self._use_revise_source(source)
        else:
            pred_edot, pred_tstar = self._resolve_predecessor()
        if self.state.bounds_edot_ref is not None:
            pred_edot = self.state.bounds_edot_ref
        if self.state.bounds_tstar_ref is not None:
            pred_tstar = self.state.bounds_tstar_ref
        self._replicates_spin.setValue(int(self.state.n_bootstrap))
        self._seed_spin.setValue(int(self.state.bootstrap_seed))
        self._k_spin.setValue(float(self.state.sigma_multiplier))

        ds = self.state.dataset
        median_rate = self._dataset_sustained_median(ds)
        tstar_max = self._dataset_tstar_max(ds)
        hint_bits = []
        if median_rate is not None:
            hint_bits.append(f"dataset sustained-rate median ≈ {median_rate:g} /s")
        if tstar_max is not None:
            hint_bits.append(f"T* max seen ≈ {tstar_max:g}")
        if self._edot_hint is not None and hint_bits:
            self._edot_hint.setText(" · ".join(hint_bits))

        edot_default = pred_edot
        if edot_default is None and ds is not None:
            edot_default = getattr(ds, "edot_ref", None)
        if edot_default is None:
            edot_default = median_rate or 1.0
        self._edot_spin.setValue(float(edot_default))

        if pred_tstar is not None:
            self._tstar_spin.setValue(float(pred_tstar))

    @staticmethod
    def _dataset_sustained_median(dataset) -> float | None:
        """Median of the per-test sustained (in-window median) |rates|."""
        if dataset is None or not dataset.tests:
            return None
        sustained = []
        for t in dataset.tests:
            m = t.w_point > 0
            r = np.abs(t.strain_rate[m])
            r = r[r > 0]
            if r.size:
                sustained.append(float(np.median(r)))
        return float(np.median(sustained)) if sustained else None

    @staticmethod
    def _dataset_tstar_max(dataset) -> float | None:
        """Maximum in-window T* over the included tests.

        Context for the informational ``surface_tstar_ref`` spin — the
        adiabatic dataset never reaches far up the homologous scale, so
        the ceiling the data actually saw is the honest reference point.
        """
        if dataset is None or not dataset.tests:
            return None
        # suggested_input_domain falls back to (0, 1) when no test has
        # in-window points — that ceiling is a placeholder, not data.
        if not any(np.any(t.w_point > 0) for t in dataset.tests):
            return None
        return dataset.suggested_input_domain()["tstar"][1]

    # ------------------------------------------------------------------
    # Model / predecessor resolution
    # ------------------------------------------------------------------

    def _current_family(self) -> str:
        return self._family_combo.currentData() or MODEL_JOHNSON_COOK

    def _resolve_model(self):
        """Resolve the concrete model for the current family + material."""
        from dynamat.ontology.query import CalibrationExperimentLoader
        loader = CalibrationExperimentLoader(self.ontology_manager)
        return loader._resolve_model(
            self._current_family(), self.state.material_uri,
        )

    def _use_revise_source(self, card) -> tuple[float | None, float | None]:
        """Adopt the card being revised as the predecessor context.

        See Also
        --------
        _resolve_predecessor : the fresh-derivation counterpart that
            resolves the newest live card / legacy graph walk instead.
        """
        self._pred_corridors = {}
        self._pred_label = card.card_uri.rsplit("#", 1)[-1]
        self.state.predecessor_uri = card.card_uri
        self.state.predecessor_folder = card.folder
        self.state.predecessor_digest = card.value_digest or None
        try:
            model = self._resolve_model()
            prop_to_param = {
                p.split(":", 1)[-1]: name
                for name, p in model.bounds_props.items()
            }
            for prop_local, rng in card.bounds.items():
                name = prop_to_param.get(prop_local)
                if name:
                    self._pred_corridors[name] = rng
        except Exception as e:
            logger.warning("Revise: corridor mapping failed: %s", e)
        return card.edot_ref, card.surface_tstar_ref

    def _resolve_predecessor(self) -> tuple[float | None, float | None]:
        """Find the card this derivation supersedes / carries from.

        A live folder card is the true predecessor (supersedable in
        place).  With none, the legacy graph walk supplies carry-over
        corridors — a material-specific (Level 2) individual counts as a
        predecessor URI; a class-level fallback only seeds the numbers.

        Returns
        -------
        tuple
            ``(edot_ref, surface_tstar_ref)`` of the predecessor, both
            ``None`` when unavailable — consumed as control defaults.
        """
        self._pred_corridors = {}
        self._pred_label = None
        self.state.predecessor_uri = None
        self.state.predecessor_folder = None
        self.state.predecessor_digest = None
        pred_edot: float | None = None
        pred_tstar: float | None = None

        try:
            model = self._resolve_model()
        except Exception as e:
            logger.warning("Bounds fit: model resolution failed: %s", e)
            return None, None

        from dynamat.config import config
        from dynamat.ontology.query.bounds_card_index import resolve_active_card
        from dynamat.ontology.query.calibration_browse_queries import (
            _material_slug,
        )

        uri = self.state.material_uri
        slugs = []
        if self.state.material_name:
            slugs.append(_material_slug(self.state.material_name))
        local = uri.rsplit("#", 1)[-1]
        if local not in slugs:
            slugs.append(local)

        card = None
        for slug in slugs:
            card = resolve_active_card(
                config.calibration_roots(), slug, uri, model.family,
            )
            if card is not None:
                break

        if card is not None:
            prop_to_param = {
                p.split(":", 1)[-1]: name
                for name, p in model.bounds_props.items()
            }
            for prop_local, rng in card.bounds.items():
                name = prop_to_param.get(prop_local)
                if name:
                    self._pred_corridors[name] = rng
            self.state.predecessor_uri = card.card_uri
            self.state.predecessor_folder = card.folder
            # Of the card file the corridors above were parsed from.
            self.state.predecessor_digest = card.value_digest or None
            self._pred_label = card.card_uri.rsplit("#", 1)[-1]
            return card.edot_ref, card.surface_tstar_ref

        # Legacy graph walk (folder index found nothing).
        try:
            from dynamat.ontology.query import CalibrationExperimentLoader
            loader = CalibrationExperimentLoader(self.ontology_manager)
            bounds = loader._resolve_bounds(
                uri, model, self.state.material_name,
            )
        except Exception as e:
            logger.info("Bounds fit: no legacy bounds resolvable: %s", e)
            return None, None
        for name in bounds.names():
            self._pred_corridors[name] = bounds[name]
        if bounds.level >= 2:
            self.state.predecessor_uri = bounds.source_uri
            # Of the graph the loader read the corridors above from.
            self.state.predecessor_digest = bounds.value_digest or None
            self._pred_label = bounds.source_uri.rsplit("#", 1)[-1]
        try:
            pred_edot = loader._extract_reference_strain_rate(
                bounds.source_uri,
            )
        except Exception:
            pred_edot = None
        return pred_edot, pred_tstar

    def _rebuild_hold_row(self) -> None:
        """Rebuild the hold-fixed checkboxes for the current family."""
        while self._hold_row.count():
            item = self._hold_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._hold_controls = []
        try:
            model = self._resolve_model()
        except Exception as e:
            logger.warning("Bounds fit: cannot list parameters: %s", e)
            return
        for name in model.param_names:
            box = QCheckBox(name)
            box.setChecked(name in _DEFAULT_HELD)
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 1e6)
            spin.setDecimals(6)
            spin.setValue(1.0)
            spin.setMaximumWidth(110)
            spin.setEnabled(box.isChecked())
            box.toggled.connect(spin.setEnabled)
            self._hold_row.addWidget(box)
            self._hold_row.addWidget(spin)
            self._hold_controls.append((name, box, spin))
        self._hold_row.addStretch()

    def _on_family_changed(self, _index: int) -> None:
        """Family toggled — rebuild holds, re-resolve predecessor."""
        self._rebuild_hold_row()
        source = getattr(self.state, "revise_source", None)
        if source is not None and source.model_family == self._current_family():
            pred_edot, pred_tstar = self._use_revise_source(source)
        else:
            pred_edot, pred_tstar = self._resolve_predecessor()
        if pred_edot is not None:
            self._edot_spin.setValue(float(pred_edot))
        if pred_tstar is not None:
            self._tstar_spin.setValue(float(pred_tstar))
        self.set_status(
            "Model family changed — run the fit again before advancing.",
        )

    # ------------------------------------------------------------------
    # Fit execution
    # ------------------------------------------------------------------

    def _held_params(self) -> dict[str, float]:
        return {
            name: spin.value()
            for name, box, spin in self._hold_controls
            if box.isChecked()
        }

    def _on_run(self) -> None:
        if not self.state.has_dataset() or not self.state.dataset.tests:
            self.show_warning(
                "No Dataset",
                "Load a dataset on the previous page before fitting.",
            )
            return
        try:
            model = self._resolve_model()
        except Exception as e:
            self.show_error("Model Resolution Failed", str(e))
            return

        self.state.fit_model = model
        self._fit_edot_ref = float(self._edot_spin.value())
        self._run_btn.setEnabled(False)
        self.show_progress(indeterminate=True)
        self.set_status("Starting unbounded fit...")

        self._worker = BoundsFitWorker(
            self.state.dataset,
            model,
            self._held_params(),
            self._fit_edot_ref,
            self._replicates_spin.value(),
            self._seed_spin.value(),
            parent=self,
        )
        dataset = self.state.dataset
        self._worker.finished_ok.connect(
            lambda result, sigma: self._on_fit_ok(result, sigma, dataset)
        )
        self._worker.finished_error.connect(self._on_fit_error)
        self._worker.status.connect(lambda msg: self.set_status(msg))
        self._worker.start()

    def _on_fit_ok(self, result, sigma, dataset) -> None:
        """Stash and show a finished fit, with the *dataset* it ran on."""
        self.hide_progress()
        self._run_btn.setEnabled(True)
        self.state.fit_result = result
        self.state.fit_dataset = dataset
        self.state.bootstrap_sigma = dict(sigma) if sigma else None
        self.state.n_bootstrap = self._replicates_spin.value()
        self.state.bootstrap_seed = self._seed_spin.value()
        self._render_result()
        self._propose_corridors()
        self.set_status(
            f"Fit complete — RMS {result.rms_residual:.2f} MPa over "
            f"{result.n_tests} tests ({result.n_effective} points)."
        )

    def _on_fit_error(self, error_msg: str) -> None:
        self.hide_progress()
        self._run_btn.setEnabled(True)
        self.show_error(
            "Unbounded Fit Failed",
            "The fit or bootstrap did not converge.",
            error_msg,
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_result(self) -> None:
        """Populate the θ table + overlay plot from state."""
        result = self.state.fit_result
        if result is None:
            return
        boot = self.state.bootstrap_sigma or {}
        model = self.state.fit_model
        names = list(model.param_names) if model else list(result.params)

        self._theta_table.setRowCount(len(names))
        for row, name in enumerate(names):
            fixed = name in result.fixed_params
            value = result.params.get(name)
            b = boot.get(name)
            j = result.sigma.get(name)
            cells = [
                name + ("  (held)" if fixed else ""),
                f"{value:.6g}" if value is not None else "—",
                f"{b:.4g}" if b else "—",
                f"{j:.4g}" if j and math.isfinite(j) else "—",
            ]
            for col, text in enumerate(cells):
                self._theta_table.setItem(row, col, QTableWidgetItem(text))
        self._theta_table.resizeColumnsToContents()
        self._repropose_btn.setEnabled(True)
        self._render_overlay()

    def _propose_corridors(self) -> None:
        """(Re)build the corridor table from the proposal rule.

        Derived rows come from ``center ± k·σ_bootstrap``; held rows
        carry the predecessor corridor (or demand manual entry).  This
        overwrites derived rows — hand edits there are re-derivable by
        construction; carried/manual rows are re-seeded from the same
        source they came from.
        """
        result = self.state.fit_result
        if result is None:
            return
        from dynamat.models.calibration.bounds import propose_corridors

        carry: dict[str, tuple] = {}
        self._row_kind = {}
        for name in result.fixed_params:
            if name in self._pred_corridors:
                carry[name] = self._pred_corridors[name]
                self._row_kind[name] = "carried"
            else:
                carry[name] = (float("nan"), float("nan"))
                self._row_kind[name] = "manual"
        # A derived parameter whose sigma degenerated (all replicates
        # agree to machine precision) also needs a carry-over seed.
        sigmas = self.state.bootstrap_sigma or result.sigma
        for name in result.params:
            if name in carry:
                continue
            s = sigmas.get(name, float("nan"))
            if not (isinstance(s, float) and math.isfinite(s) and s > 0.0):
                carry[name] = self._pred_corridors.get(
                    name, (float("nan"), float("nan")),
                )
                self._row_kind[name] = (
                    "carried" if name in self._pred_corridors else "manual"
                )

        k = self._k_spin.value()
        corridors = propose_corridors(
            result, k=k, carry_over=carry,
            sigma_override=self.state.bootstrap_sigma,
        )

        model = self.state.fit_model
        names = list(model.param_names) if model else list(corridors)
        self._populating = True
        self._corridor_table.setRowCount(len(names))
        for row, name in enumerate(names):
            lo, hi = corridors.get(name, (float("nan"), float("nan")))
            kind = self._row_kind.get(name, "derived")
            if kind == "carried":
                source = f"carried over — {self._pred_label or 'predecessor'}"
            elif kind == "manual":
                source = "not derived — enter bounds manually"
            else:
                source = f"derived ± {k:g}σ"
            param_item = QTableWidgetItem(name)
            param_item.setFlags(
                param_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            source_item = QTableWidgetItem(source)
            source_item.setFlags(
                source_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if kind == "manual":
                source_item.setForeground(Qt.GlobalColor.red)
            self._corridor_table.setItem(row, _COL_PARAM, param_item)
            self._corridor_table.setItem(
                row, _COL_LOWER,
                QTableWidgetItem("" if math.isnan(lo) else f"{lo:.6g}"),
            )
            self._corridor_table.setItem(
                row, _COL_UPPER,
                QTableWidgetItem("" if math.isnan(hi) else f"{hi:.6g}"),
            )
            self._corridor_table.setItem(row, _COL_SOURCE, source_item)
        self._corridor_table.resizeColumnsToContents()
        self._populating = False

    def _render_overlay(self) -> None:
        """Observed curves (rate-coloured) + fitted model (dashed).

        Only the points the fit read (``w_point > 0``) are drawn, of both:
        outside the window the model is an extrapolation nobody asked for,
        and drawing it there reads as a fit that ignored the window.
        """
        if self._plot is None:
            return
        result = self.state.fit_result
        ds = self.state.fit_dataset
        model = self.state.fit_model
        if result is None or ds is None or model is None or not ds.tests:
            return
        from dataclasses import replace

        from dynamat.models.constitutive import context_from_dataset

        # Shared dataset-derived context, then the page's own edot_ref
        # override (the unbounded fit may have run at a rate other than
        # the dataset's declared reference).
        ctx = context_from_dataset(ds)
        if self._fit_edot_ref:
            ctx = replace(ctx, edot_ref=float(self._fit_edot_ref))
        tests = [t for t in ds.tests if np.any(t.w_point > 0)]
        colors = value_colors([
            float(np.mean(np.abs(t.strain_rate[t.assessment_mask]))) for t in tests
        ])

        self._plot.clear()
        # NaN, not a cut: a gate can drop points inside the window too,
        # and a cut would join the two sides with a line.
        strains = [np.where(t.w_point > 0, t.strain, np.nan) for t in tests]
        for t, strain, c in zip(tests, strains, colors):
            self._plot.add_trace(
                strain, t.stress, label=t.test_id, color=c,
                linewidth=1.0, alpha=0.7,
            )
        for t, strain in zip(tests, strains):
            try:
                pred = model.stress_np(
                    result.params, t.strain, t.strain_rate, t.T_star, ctx,
                )
            except Exception as e:
                logger.warning("Overlay prediction failed for %s: %s",
                               t.test_id, e)
                continue
            self._plot.add_trace(
                strain, pred, color="black",
                linewidth=1.0, alpha=0.6, linestyle="--",
            )
        self._plot.set_xlabel("True Strain")
        self._plot.set_ylabel("True Stress (MPa)")
        self._plot.set_title(
            f"Unbounded {result.model_key} fit — "
            f"RMS {result.rms_residual:.1f} MPa"
        )
        self._plot.enable_grid()
        self._plot.refresh()

    # ------------------------------------------------------------------
    # State persistence + validation
    # ------------------------------------------------------------------

    def _read_corridor_table(self) -> tuple[dict, list[str]]:
        """Parse the corridor table.

        Returns
        -------
        tuple
            ``(corridors, problems)`` — corridors as
            ``{param: (lo, hi)}`` for every parseable, ordered row;
            problems as human-readable strings for the rest.
        """
        corridors: dict = {}
        problems: list[str] = []
        for row in range(self._corridor_table.rowCount()):
            name_item = self._corridor_table.item(row, _COL_PARAM)
            lo_item = self._corridor_table.item(row, _COL_LOWER)
            hi_item = self._corridor_table.item(row, _COL_UPPER)
            if name_item is None:
                continue
            name = name_item.text().split()[0]
            try:
                lo = float(lo_item.text()) if lo_item else float("nan")
                hi = float(hi_item.text()) if hi_item else float("nan")
            except ValueError:
                problems.append(f"{name}: edges are not numbers")
                continue
            if not (math.isfinite(lo) and math.isfinite(hi)):
                problems.append(f"{name}: corridor incomplete")
                continue
            if not lo < hi:
                problems.append(f"{name}: lower ≥ upper ({lo:g}, {hi:g})")
                continue
            corridors[name] = (lo, hi)
        return corridors, problems

    def _save_state(self) -> None:
        """Persist controls + corridor table to state."""
        self.state.model_family = self._current_family()
        self.state.sigma_multiplier = self._k_spin.value()
        self.state.bounds_edot_ref = self._fit_edot_ref
        self.state.bounds_tstar_ref = self._tstar_spin.value()
        corridors, _ = self._read_corridor_table()
        self.state.corridors = corridors or None
        carried = {
            name: (self.state.predecessor_uri or "manual"
                   if kind == "carried" else "manual")
            for name, kind in self._row_kind.items()
            if kind in ("carried", "manual")
        }
        self.state.carried_over = carried or None

    def validatePage(self) -> bool:
        """Require a current fit + a complete, ordered corridor set."""
        if not self.state.has_fit():
            self.show_warning(
                "No Fit", "Run the unbounded fit before continuing.",
            )
            return False
        if self.state.fit_is_stale():
            self.show_warning(
                "Stale Fit",
                "The dataset changed after the last fit (a new load or an "
                "Include toggle) - run the fit again so the corridors come "
                "from the tests and loading window now selected.",
            )
            return False
        model = self.state.fit_model
        if model is not None and model.family != self._current_family():
            self.show_warning(
                "Stale Fit",
                "The model family changed after the last fit — run the "
                "fit again so the corridors match the selected family.",
            )
            return False
        if (self._fit_edot_ref is not None
                and abs(self._edot_spin.value() - self._fit_edot_ref)
                > 1e-9 * max(1.0, self._fit_edot_ref)):
            self.show_warning(
                "Stale Reference Rate",
                "The reference strain rate changed after the last fit. "
                "The rate-term corridor is authored against the fit's "
                "anchor — run the fit again at the new reference rate.",
            )
            return False

        corridors, problems = self._read_corridor_table()
        missing = [
            n for n in (model.param_names if model else corridors)
            if n not in corridors
        ]
        if problems or missing:
            lines = problems + [f"{n}: corridor missing" for n in missing]
            self.show_warning(
                "Incomplete Corridors",
                "Fix these corridor rows before continuing:\n\n"
                + "\n".join(lines),
            )
            return False

        self._save_state()
        return True

    def cleanupPage(self) -> None:
        """Persist edits on Back navigation too."""
        if self.state.has_fit():
            self._save_state()
        super().cleanupPage()
