"""Export Page — calibration summary + write-time artefact gate.

Role
----
Page 12 of the Strength-Model Calibration Wizard.  The single write-time
gate where every calibration artefact lands on disk and gets SHACL-
validated.  Earlier pages cache results in memory
(:class:`CalibrationState`); this page promotes that state to a
canonical directory under :attr:`Config.CALIBRATION_DIR` and runs
``pyshacl`` on the emitted TTL so the user never ships a graph that
fails the platform's shapes.

Layout follows the wizard's left-controls / right-plots idiom: a
read-only summary card on the left (material, method, JC parameter
table, key metrics, applicability ranges, destination path), and a
two-tab right pane on the right — Artefacts (planned vs written
file list) and SHACL Validation (severity-tagged issue list).  The
Export button gates both writes and validation; clicking it triggers
the full pipeline and re-renders the tabs.

The left column is a :class:`QScrollArea`, and its bounded tables are
fixed to their row count rather than left elastic — the Page 4 idiom.
Eight stacked blocks in one ``QVBoxLayout`` divide the viewport between
themselves, which is how the parameter card ended up showing less than
one row and the Snapshot / Destination group boxes collapsed to their
frames even maximised.

What gets written, by mode:

- **Single-seed**: calibration_activity.ttl, parameter_card.ttl,
  training_card.json (emitted fresh from in-memory state), plus the
  entire trainer output tree (CSVs, checkpoints, surfaces) copied
  to the destination.
- **Ensemble**: every per-seed TTL + JSON plus the ensemble-level
  cards were already written during training (from the run's
  snapshot stage — see below); this page only copies the tree.  The
  exception is a rebuilt ensemble, where
  :func:`~..state.calibration_writer.rewrite_ensemble_artefacts`
  rewrites the whole card family first.
- **Both modes** (when Page 10's predictions are cached):
  per-rate ``load_curve_<RATE>s.csv`` files and the combined
  ``mat224_table1.csv`` under ``<destination>/mat224/``.
- **Both modes** (opt-in via the "Save per-test residual CSVs"
  checkbox): per-test ``residuals/<slug>_residual.csv`` files —
  written under ``<destination>/assessment/`` (single-seed) or each
  ``<destination>/<seed_label>/assessment/`` (ensemble).  Default
  off; the wizard renders Page 5 from in-memory arrays so the
  on-disk family is diagnostic-only.  The write fires *after* SHACL
  passes, so the gating invariant (no residuals leak from a failed
  export) is preserved — same validate-first / write-on-pass
  pattern as the TTL artefacts in 0fb43e5.

Export snapshot (PINN): the **Export Snapshot** combo + *Rebuild
Artefacts from Snapshot* button re-derive every derived artefact
(card head, Hessian SE, identifiability, assessment CSVs, surface
CSVs) from a chosen stage checkpoint via
:func:`~dynamat.models.calibration.pinn.assessment.snapshot.rederive_snapshot`,
recorded as ``dyn:hasExportSnapshot``.  Closes the run-058/059 split
where a ``best_clean`` tabulated surrogate shipped beside final-epoch
cards.  On a loaded (view-mode) run the controls stay interactive
(``viewModeExempt``) and a successful rebuild reveals *Re-export
(update run in place)* — the retrofit path: same folder, URIs, and
hub slot, claim machinery skipped in favour of a plain fail-soft
push.

**Renumber** (view mode) is the other thing the Run # control does.  A
seed campaign allocates sequentially and most members fail their gate,
so once the failures are deleted the survivors sit scattered across a
sparse range that ``_next_run_sequence`` — which returns ``max + 1`` and
never fills a hole — will not reclaim.  On a loaded run the spinner
stays live (``viewModeExempt``) and moving it reveals *Renumber Run to
NNN…*, which **moves** the run to that slot: a rename, not a second
export, because the file prefixes and the ``dyn:<run>_Calib*`` URIs come
from the folder name while the trainer tree already on disk carries the
old token.  Guards, dialogs, and the ``prov:hadMember`` rules live in
:mod:`..state.run_renumber`; :meth:`ExportPage._on_renumber_clicked` is
the presentation half.  A renumber with a snapshot rebuild pending folds
the in-place re-export into the same confirm rather than asking twice.

One network, two pins: the tabulated surrogate follows
``dyn:hasForwardCheckpoint`` (Page 10's Compute) and the cards follow
``dyn:hasExportSnapshot``, so the two can name different stages.  Page
10's combo now opens on the stage the run already names instead of a
hardcoded ``best_data``, which is what used to put *every* run on
opposite sides of that split; when they still disagree,
:meth:`ExportPage._resolve_snapshot_split` offers to re-derive the
cards from the surrogate's stage and re-fires the export when the
rebuild lands.  Shipping the split stays possible — it is recorded
honestly in the activity TTL — it is just no longer the easiest path.

Ensembles take the same controls.  The combo offers the union of
stages across the seed folders, Rebuild fans the re-derivation over
every member and re-aggregates the consensus
(:func:`~dynamat.models.calibration.pinn.ensemble.snapshot.rederive_ensemble_snapshot`),
and the export rewrites the per-seed cards, the ensemble cards and
the ``ensemble_summary/`` CSVs together.  Because ``best_clean`` is a
latch, an ensemble can legitimately span two stages; that is a
confirm, not a block — see :func:`..state._artefact_preflight.mixed_snapshot_seeds`.

Ontology Terms
--------------
No URIs added by this page UI code.  Every triple flows through
:func:`dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter`
called from :func:`export_calibration_session`.  SHACL validation
runs through :class:`~dynamat.ontology.input_contract.InputContract`
(:func:`..state._export_validation.validate_export_tree`): every
freshly-written ``*.ttl`` in the destination is merged, validated in
one pass against the platform shapes, and each issue is attributed to
the file that owns its focus node.

Related Modules
---------------
- :mod:`..state.calibration_writer` —
  :func:`export_calibration_session` does the TTL + JSON write and
  copies the trainer tree.
- :mod:`dynamat.ontology.input_contract` — :class:`InputContract` runs
  ``pyshacl`` on each per-file augmented graph.
- :mod:`..pages.forward_predictions_page` — Page 10 caches
  predictions on ``state.forward_predictions`` for the MAT_224
  emission this page performs, and pins the checkpoint tag those
  predictions came from.
- :mod:`..state.run_renumber` — :func:`check_renumberable` /
  :func:`renumber_run`, the pre-flight and the move behind the Renumber
  button.  The module decides; this page only renders blockers as a
  refusal and warnings as confirm text.
- :mod:`..state._artefact_preflight` — three pre-export guards run
  from :meth:`ExportPage._on_export`: a blocking card-vs-checkpoint
  comparison (ensemble-aware — this page supplies the seed folders,
  without which every ensemble export was blocked on a missing root
  checkpoint), a confirm-only check for a pinned forward checkpoint
  whose predictions were cleared, and a confirm-only check for an
  ensemble whose seeds span more than one snapshot stage.
- :mod:`..workers.validation_worker` — :class:`ValidationWorker`
  runs :meth:`ExportPage._run_shacl_validation` off the GUI thread.
- :mod:`dynamat.sync.reconcile` / :mod:`.....sync_ui` — multi-writer
  run-slot scheme (mirrors the specimen ID suggest/confirm layers):
  page entry pulls the hub before the Run # auto-default is scanned,
  the post-export push claims the slot, and a contested claim
  auto-renumbers via :func:`rename_calibration_run`.

Public API
----------
- :class:`ExportPage`
- :func:`_build_type_index`
- :func:`_augment_with_cross_refs`
"""

from __future__ import annotations

import csv
import logging
import re
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QPlainTextEdit, QPushButton, QScrollArea,
    QSpinBox, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem,
    QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from rdflib import Graph

from ....base.base_wizard_page import BaseWizardPage
from .....sync_ui import push_saved_paths, start_background_sync
from dynamat.ontology.input_contract import InputContract, get_cached_contract
from dynamat.ontology.kept_analyses import kept_copies, unkept_note
from ......models.calibration.io.run_names import (
    parse_run_name, renumbered_run_name,
)
from ......ontology.validation import ValidationSeverity
from . import _snapshot_rebuild
from .._table_items import fit_table_height
from ..constants import DYN_NS, METHOD_SIMPLIFIED_FIT
from ..state._export_validation import (
    augment_with_cross_refs as _augment_with_cross_refs,
    build_type_index as _build_type_index,
    validate_export_tree,
)

logger = logging.getLogger(__name__)

# Contested-slot auto-renumber ceiling — each retry bumps to the next
# free local sequence, so this many consecutive hub conflicts means the
# hub is gaining runs faster than this session can claim; stop and
# leave the run local (it syncs on the next sync-out).
_MAX_CLAIM_ATTEMPTS = 3


# _build_type_index / _augment_with_cross_refs moved to
# ..state._export_validation (2026-08-10) so the seed campaign's
# unattended export validates through the exact same closure; imported
# above under their historical names for this module's tests.


def _scrolled_column(parent: QWidget | None = None) -> tuple[QScrollArea, QVBoxLayout]:
    """A vertically scrolling container for a stacked left column.

    Blocks stacked in a plain ``QVBoxLayout`` share one viewport's
    height, and past roughly four of them Qt resolves the contest by
    squeezing every block at once — which on this page meant a
    parameter table showing less than one row and two group boxes
    collapsed to their frames on a maximised window.  Scrolling the
    column instead lets each block render at its own height.

    Returns
    -------
    (QScrollArea, QVBoxLayout)
        The area to hand to the splitter, and the layout to add blocks
        to.  Horizontal scrolling is off: a wide child scrolls inside
        itself rather than sliding the whole column sideways.

    See Also
    --------
    .._table_items.fit_table_height : the other half of the idiom —
        bounded tables must be fixed to their row count, or they simply
        reproduce the squeeze one level down as internal scrollboxes.
    """
    area = QScrollArea(parent)
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    content = QWidget()
    area.setWidget(content)
    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 0, 0, 0)
    return area, layout


class ExportPage(BaseWizardPage):
    """Final calibration summary + write-time artefact gate.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads every prior page's contribution
        (material, method, JC params, assessment, training output
        dir, cached forward predictions) and stamps
        ``state.exported_file_path`` on success.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.  The ontology
        manager is required by :func:`export_calibration_session`
        for namespace resolution and by the cached
        :class:`~dynamat.ontology.input_contract.InputContract` for
        SHACL validation.

    Attributes
    ----------
    _material_label, _method_label, _ensemble_label : QLabel
        Top-of-summary one-line descriptors.
    _param_table : QTableWidget
        Read-only JC parameter card mirroring the Page 4 view.
    _summary_labels : dict[str, QLabel]
        Median RMSE / CCC / Adequacy from ``state.assessment`` (or
        ensemble median-seed fallback).
    _applicability_labels : dict[str, QLabel]
        Strain / strain-rate / T* bounds echo for the parameter
        card's applicability triples.
    _destination_label : QLabel
        Read-only echo of the canonical destination path resolved
        from :func:`resolve_calibration_destination`.  The directory
        layout is fixed so every export lands under
        :attr:`Config.CALIBRATION_DIR` in a shape downstream tools
        and audits can rely on; only the run sequence is adjustable.
    _run_seq_spin : QSpinBox
        Run-sequence (``NNN``) selector.  Defaults to the next free
        slot from the local scan — refreshed by a fail-soft hub pull
        on page entry so a slot another workstation already exported
        is skipped ("suggest" layer) — and stays user-overridable for
        deliberate slot choices.  The export's hub push doubles as the
        slot claim ("confirm" layer): a conflict auto-renumbers the
        run to the next free sequence via the sync rename engine.  On
        a **loaded** run the spinner stays live (``viewModeExempt``)
        and seeds to that run's own sequence: there it names where the
        run would be *moved*, not where a new one would be written.
    _renumber_btn : QPushButton
        Moves a loaded single-seed run to the spinner's slot.  Visible
        in view mode only, enabled once the spinner differs from the
        run's own sequence.  See :meth:`_on_renumber_clicked`.
    _artefact_tree : QTreeWidget
        Planned-then-written artefact list.
    _shacl_table : QTableWidget
        SHACL validation result list, severity-tagged.
    _validation_status : QLabel
        One-line conformance verdict above the SHACL table.
    _export_btn : QPushButton
        Triggers the full write + validate pipeline.
    _view_violations_btn : QPushButton
        Opens :class:`ValidationResultsDialog` with the most recent
        SHACL results.  The table summarises issues at a glance; the
        dialog provides copyable text — the user cannot select-and-
        copy from the table cleanly, so the pop-up is the canonical
        copy affordance (same pattern as the specimen form and the
        SHPB export page).
    _save_residuals_checkbox : QCheckBox
        Opt-in for persisting the per-test residual CSVs to disk.
        Default unchecked — the wizard renders Page 5 from the
        assessor's in-memory ``per_test_arrays`` dict, so the on-disk
        CSV family is diagnostic-only and not needed for the wizard
        UX.  When checked, the residual CSVs are emitted *after*
        SHACL validation passes — same validate-first / write-on-pass
        ordering the TTL artefacts use (the 0fb43e5 pattern), so a
        SHACL-failing run never leaves residual CSVs in the
        destination.
    _last_validation : dict[Path, ValidationResult] or None
        Cache of the most recent ``_run_shacl_validation`` results so
        the View Violations button can re-open the dialog without
        re-running validation.
    """

    #: Campaign Report tab schema: (header, report-row key).  Rows come
    #: from ``state.campaign.build_report_row``; the verdict + criteria
    #: mirror what each member's card records as DQV measurements.
    _CAMPAIGN_COLUMNS: tuple[tuple[str, str], ...] = (
        ("Seed",             "seed"),
        ("Run",              "run_name"),
        ("Status",           "status"),
        ("Gate",             "surface_gate_passed"),
        ("Inversions",       "surface_rate_inversions"),
        ("Depth (MPa)",      "surface_max_inversion_depth_mpa"),
        ("Spread",           "surface_rate_spread_frac"),
        ("f_rate fall",      "surface_f_rate_fall"),
        ("f_temp ratio",     "surface_f_temp_ratio"),
        ("f_temp rebound",   "surface_f_temp_rebound"),
        ("Delta swing (MPa)", "surface_delta_swing_mpa"),
        ("Delta dominance",  "surface_delta_dominance"),
        ("Delta nonlin",     "surface_delta_nonlinearity"),
        ("Delta rate-order", "surface_delta_rate_order"),
        ("Delta reversal",   "surface_delta_strain_reversal"),
        ("Delta crossings",  "surface_delta_band_crossings"),
        ("Delta knee",       "surface_delta_knee_share"),
        ("Backbone rate",    "surface_backbone_rate_share"),
        ("Backbone strain",  "surface_backbone_strain_share"),
        ("Head off-data",    "surface_forward_bias_share"),
        ("Head bias (MPa)",  "surface_forward_bias_mpa"),
        ("Solver RMSE (MPa)", "surface_solver_rmse_mpa"),
        ("Solver fast/rest", "surface_solver_fast_rmse_ratio"),
        ("Solver early trend", "surface_solver_early_rate_trend"),
        ("Solver late trend", "surface_solver_late_rate_trend"),
        ("Phase-1 f_T ratio", "surface_phase1_thermal_ratio"),
        ("RMSE",             "RMSE_median"),
        ("CCC",              "CCC_median"),
        ("Detail",           "detail"),
    )

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Export")
        self.setSubTitle(
            "Review the calibration summary, then click Export to "
            "write the TTL + JSON + trainer tree to the canonical "
            "calibration directory.  SHACL validation runs against "
            "every emitted graph."
        )

        self._material_label: QLabel | None = None
        self._method_label: QLabel | None = None
        self._ensemble_label: QLabel | None = None
        self._param_table: QTableWidget | None = None
        self._summary_labels: dict[str, QLabel] = {}
        self._applicability_labels: dict[str, QLabel] = {}
        self._destination_label: QLabel | None = None
        self._artefact_tree: QTreeWidget | None = None
        self._shacl_table: QTableWidget | None = None
        self._validation_status: QLabel | None = None
        self._export_btn: QPushButton | None = None
        self._view_violations_btn: QPushButton | None = None
        self._save_residuals_checkbox: QCheckBox | None = None
        self._mark_active_checkbox: QCheckBox | None = None
        self._last_validation: dict[Path, Any] | None = None
        # TTL preview tab — nested QTabWidget with one per-file pane
        # showing the staged TTL contents after Export (so the user can
        # eyeball the graph that just landed without leaving the page).
        # Mirrors the read-only ``QPlainTextEdit`` + monospaced font
        # pattern from :class:`dynamat.gui.widgets.forms.IndividualManagerWidget`.
        self._ttl_preview_tabs: QTabWidget | None = None
        self._ttl_preview_placeholder: QLabel | None = None
        # Campaign Report tab — one row per seed-campaign member
        # (state.campaign_report), populated on page entry.  The tab
        # shows the placeholder outside a campaign session.
        self._campaign_table: QTableWidget | None = None
        self._campaign_placeholder: QLabel | None = None
        # Worker slot — set while background validation is running so
        # the button can stay disabled and the worker stays referenced.
        self._validation_worker: Any | None = None
        # Captured during _on_export and consumed by _on_validation_done.
        self._pending_destination: Path | None = None
        self._pending_staged_dir: Path | None = None
        self._pending_mark_active: bool = False
        # Run-slot claim bookkeeping (multi-writer hub sync).  The Run #
        # spinner overrides the auto-allocated sequence; the claim
        # fields carry the contested-slot resolution across the
        # background sync callback.
        self._run_seq_spin: QSpinBox | None = None
        self._renumber_btn: QPushButton | None = None
        self._run_seq_user_set: bool = False
        self._pending_run_claim: Path | None = None
        self._claim_attempts: int = 0
        self._last_export_status: str = ""
        # Export-snapshot selector (single-seed PINN only).  The
        # combo carries the ``viewModeExempt`` dynamic property so a
        # loaded (view-mode) run can still be retrofitted: pick a
        # stage, Rebuild, then Re-export in place.  ``_derived_stage``
        # tracks which stage the state's derived artefacts currently
        # describe ("final" = as-trained).
        self._snapshot_combo: QComboBox | None = None
        self._rebuild_btn: QPushButton | None = None
        self._snapshot_status: QLabel | None = None
        self._snapshot_group: Any = None
        self._rebuild_worker: Any | None = None
        self._reexport_btn: QPushButton | None = None
        self._derived_stage: str = "final"
        # T*_ref captured at Rebuild launch (resolve_surface_tstar_ref:
        # pin, card, mid-envelope); folded into form data on success so
        # dyn:hasSurfaceTstarRef describes the regenerated CSVs.
        self._pending_tstar_ref: float | None = None
        # True while an in-place re-export (loaded run) is in flight;
        # routes _on_export's destination to state.output_dir and
        # _on_validation_done past the claim/renumber machinery.
        self._pending_in_place: bool = False
        # Last successful ensemble rebuild, held so the export can
        # rewrite the per-seed cards + ensemble_summary/ CSVs from the
        # same numbers the summary pane is showing.  ``None`` until an
        # ensemble rebuild completes.
        self._pending_ensemble_bundle: Any = None
        # Export deferred behind a snapshot rebuild the user asked for
        # from the surrogate/card split dialog.  ``None`` = nothing
        # deferred; a bool carries that export's ``in_place`` flag
        # across the background rebuild.
        self._pending_export_after_rebuild: bool | None = None

    def _view_mode_protected_buttons(self) -> list[QPushButton]:
        """Hide the Export button when browsing a past run.

        The run is already on disk; the View / Copy Violations…
        button stays visible so the user can still inspect any SHACL
        violations from the original write.
        """
        return [self._export_btn] if self._export_btn is not None else []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left summary pane + right artefacts/validation tabs."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: summary card ──
        # Scrolled, not elastic.  The column has grown to eight stacked
        # blocks (run, parameter card, snapshot, assessment,
        # applicability, destination, two checkboxes, Export) and a
        # plain QVBoxLayout divides the viewport between them however
        # it must to fit — which at eight blocks means the parameter
        # card showing less than one row and the Snapshot / Destination
        # group boxes collapsing to their frames, even maximised.
        # Scrolling the *column* lets every block render at its own
        # height; same idiom as Page 4 (Evaluation) and Page 6 (Branch
        # Decomposition), which hit this first.
        left_pane, lp = _scrolled_column()

        run_group = self._create_group_box("Run")
        rg = QGridLayout(run_group)
        rg.addWidget(QLabel("Material:"), 0, 0)
        self._material_label = QLabel("—")
        self._material_label.setStyleSheet("font-weight: bold;")
        rg.addWidget(self._material_label, 0, 1)
        rg.addWidget(QLabel("Method:"), 1, 0)
        self._method_label = QLabel("—")
        self._method_label.setStyleSheet("font-weight: bold;")
        rg.addWidget(self._method_label, 1, 1)
        rg.addWidget(QLabel("Mode:"), 2, 0)
        self._ensemble_label = QLabel("—")
        self._ensemble_label.setStyleSheet("font-weight: bold;")
        rg.addWidget(self._ensemble_label, 2, 1)
        rg.setColumnStretch(1, 1)
        lp.addWidget(run_group)

        param_group = self._create_group_box("Parameter Card")
        pg = QVBoxLayout(param_group)
        names = self.state.param_names()
        units = self.state.param_units()
        self._param_table = QTableWidget(len(names), 3)
        self._param_table.setHorizontalHeaderLabels(["Parameter", "Value", "± SE"])
        self._param_table.horizontalHeader().setStretchLastSection(True)
        self._param_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for row, (name, unit) in enumerate(zip(names, units)):
            label = f"{name} ({unit})" if unit != "—" else name
            self._param_table.setItem(row, 0, QTableWidgetItem(label))
            self._param_table.setItem(row, 1, QTableWidgetItem("—"))
            self._param_table.setItem(row, 2, QTableWidgetItem("—"))
        # Fixed to its row count, not capped at a maximum: the row count
        # is bounded and small (5 for JC, 6-7 for ZA), so an internal
        # scrollbar only hides parameters behind a gesture.  Re-applied
        # on every populate — the height is a snapshot of the row count,
        # and a reloaded ZA run resizes the table.
        fit_table_height(self._param_table)
        pg.addWidget(self._param_table)
        lp.addWidget(param_group)

        # ── Export snapshot (single-seed PINN only) ──
        # Which checkpoint the run's *derived* artefacts describe.
        # Historically always the final epoch while the tabulated
        # surrogate followed dyn:hasForwardCheckpoint (058/059 shipped
        # a best_clean surrogate beside a final-epoch card); the
        # selector + Rebuild re-derive head / SE / assessment /
        # surfaces from one chosen stage.  Exempt from view mode so a
        # loaded run can be retrofitted and re-exported in place.
        self._snapshot_group = self._create_group_box("Export Snapshot")
        sn = QVBoxLayout(self._snapshot_group)
        combo_row = QHBoxLayout()
        combo_row.addWidget(QLabel("Snapshot:"))
        self._snapshot_combo = QComboBox()
        self._snapshot_combo.setProperty("viewModeExempt", True)
        self._snapshot_combo.setToolTip(
            "Training checkpoint the exported parameter card, "
            "uncertainties, assessment CSVs and surface CSVs describe.  "
            "'Final (as trained)' is the historical behaviour.  "
            "Selecting another stage requires Rebuild: the assessors "
            "re-run against that checkpoint so every derived number in "
            "the export describes the same network.  Recorded as "
            "dyn:hasExportSnapshot in the calibration activity TTL."
        )
        self._snapshot_combo.currentIndexChanged.connect(
            self._on_snapshot_changed
        )
        combo_row.addWidget(self._snapshot_combo, stretch=1)
        sn.addLayout(combo_row)
        self._rebuild_btn = QPushButton("Rebuild Artefacts from Snapshot")
        self._rebuild_btn.setProperty("viewModeExempt", True)
        self._rebuild_btn.setEnabled(False)
        self._rebuild_btn.setToolTip(
            "Re-derive the parameter-card head, Hessian standard "
            "errors, identifiability flags, assessment CSVs and OOD "
            "surface CSVs from the selected checkpoint (seconds; runs "
            "in the background).  The parameter table above refreshes "
            "with the snapshot's values when done."
        )
        self._rebuild_btn.clicked.connect(self._on_rebuild_snapshot)
        sn.addWidget(self._rebuild_btn)
        self._reexport_btn = QPushButton("Re-export (update run in place)")
        self._reexport_btn.setProperty("viewModeExempt", True)
        self._reexport_btn.setVisible(False)
        self._reexport_btn.setToolTip(
            "Rewrite this loaded run's cards + JSON in its own folder "
            "with the rebuilt snapshot numbers, re-run SHACL, and push "
            "the update to the hub.  The run keeps its name, URIs and "
            "slot — no new run folder is created."
        )
        self._reexport_btn.clicked.connect(self._on_reexport_in_place)
        sn.addWidget(self._reexport_btn)
        self._snapshot_status = QLabel("Artefacts describe: final (as trained)")
        self._snapshot_status.setWordWrap(True)
        self._snapshot_status.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 2px;"
        )
        sn.addWidget(self._snapshot_status)
        lp.addWidget(self._snapshot_group)

        summary_group = self._create_group_box("Assessment Summary")
        sg = QGridLayout(summary_group)
        for col, (label, key) in enumerate((
            ("RMSE (median)", "rmse"),
            ("CCC (median)", "ccc"),
            ("Adequacy", "adequacy"),
        )):
            sg.addWidget(QLabel(f"{label}:"), 0, col * 2)
            value_label = QLabel("—")
            value_label.setStyleSheet("font-weight: bold;")
            self._summary_labels[key] = value_label
            sg.addWidget(value_label, 0, col * 2 + 1)
        lp.addWidget(summary_group)

        app_group = self._create_group_box("Applicability")
        ag = QGridLayout(app_group)
        for row, (label, key) in enumerate((
            ("Strain (ε):", "strain"),
            ("Strain rate (ε̇):", "strain_rate"),
            ("T*:", "T_star"),
        )):
            ag.addWidget(QLabel(label), row, 0)
            value_label = QLabel("—")
            self._applicability_labels[key] = value_label
            ag.addWidget(value_label, row, 1)
        ag.setColumnStretch(1, 1)
        lp.addWidget(app_group)

        dest_group = self._create_group_box("Destination")
        dl = QVBoxLayout(dest_group)
        seq_row = QHBoxLayout()
        seq_row.addWidget(QLabel("Run #:"))
        self._run_seq_spin = QSpinBox()
        # 0 renders as "auto" (special value) until the page syncs the
        # spinner to the freshly scanned next-free slot on entry; the
        # user can then bump it to claim a specific slot manually
        # (e.g. one agreed with another workstation).
        self._run_seq_spin.setRange(0, 999)
        self._run_seq_spin.setSpecialValueText("auto")
        # Live on a loaded run too: there it selects the slot to *move*
        # the run to, which is the campaign-cleanup path the Renumber
        # button below implements.  Without the exemption the base
        # class's read-only sweep would freeze it at the loaded value.
        self._run_seq_spin.setProperty("viewModeExempt", True)
        self._run_seq_spin.setToolTip(
            "Run sequence for this export.  Defaults to the next free "
            "slot for this material + method (refreshed from the hub "
            "on page entry when sync is on).  Override it only to "
            "claim a specific slot — if the hub already holds the "
            "chosen slot when the export pushes, the run is "
            "automatically renumbered to the next free one.\n\n"
            "On a loaded run this names the slot to move it to; press "
            "Renumber to carry out the move."
        )
        self._run_seq_spin.valueChanged.connect(self._on_run_seq_changed)
        seq_row.addWidget(self._run_seq_spin)
        seq_row.addStretch(1)
        dl.addLayout(seq_row)
        self._renumber_btn = QPushButton("Renumber Run")
        self._renumber_btn.setProperty("viewModeExempt", True)
        self._renumber_btn.setVisible(False)
        self._renumber_btn.setEnabled(False)
        self._renumber_btn.setToolTip(
            "Move this loaded run to the Run # above: the folder, every "
            "filename, and the activity / card URIs are rewritten to the "
            "new sequence, and the artefacts that reference it "
            "(ensembles, FEA bundles) are retargeted in the same pass.  "
            "The old slot is freed — this moves the run, it does not "
            "copy it.\n\n"
            "Use it to compact a seed campaign's survivors after the "
            "failures have been deleted.  An occupied target slot is "
            "confirmed twice and then permanently deleted; a slot whose "
            "run an ensemble aggregates is refused outright."
        )
        self._renumber_btn.clicked.connect(self._on_renumber_clicked)
        dl.addWidget(self._renumber_btn)
        self._destination_label = QLabel("—")
        self._destination_label.setWordWrap(True)
        self._destination_label.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        self._destination_label.setToolTip(
            "Canonical export path resolved from the calibration "
            "config: user_data/calibration/<material>/"
            "{single_seed,ensemble}/<PREFIX>_<material>_<NNN>.  Only "
            "the NNN sequence is adjustable (Run # above); the rest "
            "of the layout is fixed so downstream tools and audits "
            "can rely on it."
        )
        dl.addWidget(self._destination_label)
        lp.addWidget(dest_group)

        # Opt-in for per-test residual CSV persistence.  Default off —
        # the wizard reads from the assessor's in-memory arrays so the
        # on-disk family is diagnostic-only.  The actual write happens
        # *after* SHACL validation passes (in _on_export below), so a
        # failed validation never leaves residual CSVs in the
        # destination.  Toggling the checkbox re-renders the artefact
        # tree so the planned-files list reflects the choice live.
        self._save_residuals_checkbox = QCheckBox(
            "Save per-test residual CSVs (post-hoc analysis only)"
        )
        self._save_residuals_checkbox.setChecked(False)
        self._save_residuals_checkbox.setToolTip(
            "Persist <destination>/assessment/residuals/<test>_residual.csv "
            "for every test — full time-series observed / NN / model stress "
            "arrays plus the assessment-window mask.  Diagnostic-only: the "
            "wizard's per-test overlay reads these arrays from RAM either "
            "way; turn this on only if you want post-hoc disk-backed "
            "access (cross-run comparison, external notebooks, audit).  "
            "Scales by N_tests × N_seeds — a 100-test ensemble on 5 seeds "
            "produces 500 CSVs."
        )
        self._save_residuals_checkbox.stateChanged.connect(
            lambda _state: self._populate_artefact_tree(written=False)
        )
        lp.addWidget(self._save_residuals_checkbox)

        # ``dyn:isActive`` checkbox — global singleton per material.
        # When checked, the new parameter card lands with
        # ``dyn:isActive true`` and every other card under
        # ``<material>/{single_seed,ensemble}/**/*.ttl`` is demoted
        # to ``false``.  Default unchecked because a freshly-trained
        # card is not authoritative until the user has reviewed the
        # diagnostics and decided to promote it.  Toggling re-renders
        # the artefact tree so the planned line reflects the choice.
        self._mark_active_checkbox = QCheckBox(
            "Mark this card as active (dyn:isActive = true)"
        )
        self._mark_active_checkbox.setChecked(False)
        self._mark_active_checkbox.setToolTip(
            "Set dyn:isActive=true on the freshly-written parameter "
            "card and demote any prior active card under the same "
            "material (across both single_seed/ and ensemble/) to "
            "dyn:isActive=false.  Default unchecked — a freshly-"
            "trained card is not authoritative until you have "
            "reviewed the diagnostics and decided to promote it."
        )
        self._mark_active_checkbox.stateChanged.connect(
            lambda _state: self._populate_artefact_tree(written=False)
        )
        lp.addWidget(self._mark_active_checkbox)

        self._export_btn = QPushButton("Export")
        self._export_btn.setToolTip(
            "Write the calibration TTL + JSON, copy the run's output "
            "tree to the destination, and run SHACL validation on every "
            "emitted graph.  PINN runs additionally copy the checkpoint "
            "tree and emit MAT_224 CSVs when Page 10 predictions are "
            "cached; SimplifiedFit runs write only the assessment CSVs."
        )
        self._export_btn.clicked.connect(self._on_export)
        lp.addWidget(self._export_btn)

        # ``_setup_ui`` runs lazily on first ``initializePage`` — so when
        # the launcher's Load action applied view mode before the user
        # had visited this page, ``_view_mode_protected_buttons()``
        # returned ``[]`` (button was still None at that point) and the
        # base class hide was a no-op.  Catch up here: if view mode is
        # already active when ``_setup_ui`` runs, hide the mutation
        # widgets that were just instantiated.  Same idempotency
        # contract as the base class.
        if self._view_mode_active:
            for widget in (
                self._export_btn,
                self._save_residuals_checkbox,
                self._mark_active_checkbox,
            ):
                if widget is not None:
                    widget.setVisible(False)

        lp.addStretch(1)
        splitter.addWidget(left_pane)

        # ── Right pane: artefacts + validation tabs ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        tabs = QTabWidget()

        artefact_tab = QWidget()
        atl = QVBoxLayout(artefact_tab)
        self._artefact_tree = QTreeWidget()
        self._artefact_tree.setHeaderLabels(["File", "Status"])
        self._artefact_tree.setRootIsDecorated(True)
        self._artefact_tree.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch,
        )
        atl.addWidget(self._artefact_tree)
        tabs.addTab(artefact_tab, "Artefacts")

        shacl_tab = QWidget()
        stl = QVBoxLayout(shacl_tab)
        header_row = QHBoxLayout()
        self._validation_status = QLabel("Not yet exported.")
        self._validation_status.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        header_row.addWidget(self._validation_status, stretch=1)
        self._view_violations_btn = QPushButton("View / Copy Violations…")
        self._view_violations_btn.setToolTip(
            "Open the validation results dialog with the full text of "
            "every violation, warning, and info — selectable so you "
            "can copy them out for triage.  Mirrors the pop-up the "
            "specimen form and SHPB export page use."
        )
        self._view_violations_btn.setEnabled(False)
        self._view_violations_btn.clicked.connect(self._on_view_violations)
        header_row.addWidget(self._view_violations_btn)
        stl.addLayout(header_row)
        self._shacl_table = QTableWidget(0, 4)
        self._shacl_table.setHorizontalHeaderLabels(
            ["Severity", "File", "Focus / Path", "Message"],
        )
        self._shacl_table.horizontalHeader().setStretchLastSection(True)
        self._shacl_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        stl.addWidget(self._shacl_table)
        tabs.addTab(shacl_tab, "SHACL Validation")

        # TTL Preview tab — populated after the Export button stages
        # the TTL artefacts.  Holds a nested QTabWidget with one tab
        # per file (activity, parameter card, and the per-seed cards
        # for ensemble runs); empty-state placeholder until the first
        # successful stage.
        ttl_tab = QWidget()
        ttl_layout = QVBoxLayout(ttl_tab)
        self._ttl_preview_placeholder = QLabel(
            "Click Export to stage the TTL artefacts; previews will "
            "appear here after staging."
        )
        self._ttl_preview_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ttl_preview_placeholder.setStyleSheet(
            "color: gray; font-style: italic; padding: 12px;"
        )
        ttl_layout.addWidget(self._ttl_preview_placeholder)
        self._ttl_preview_tabs = QTabWidget()
        self._ttl_preview_tabs.setVisible(False)
        ttl_layout.addWidget(self._ttl_preview_tabs)
        tabs.addTab(ttl_tab, "TTL Preview")

        # ── Campaign Report tab — one row per campaign member with its
        # export status and Surface Physicality gate verdict.  Only
        # meaningful after a seed campaign ran in this session
        # (state.campaign_report); the durable record is each member's
        # card, so the tab is a session-scoped convenience, not an
        # artefact.
        campaign_tab = QWidget()
        ctl = QVBoxLayout(campaign_tab)
        self._campaign_placeholder = QLabel(
            "No seed campaign in this session.  Enable 'Run Seed "
            "Campaign' on the training page to run one configuration "
            "across sequential seeds; each member's export status and "
            "surface-gate verdict lands here."
        )
        self._campaign_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._campaign_placeholder.setWordWrap(True)
        self._campaign_placeholder.setStyleSheet(
            "color: gray; font-style: italic; padding: 12px;"
        )
        ctl.addWidget(self._campaign_placeholder)
        self._campaign_table = QTableWidget()
        self._campaign_table.setColumnCount(len(self._CAMPAIGN_COLUMNS))
        self._campaign_table.setHorizontalHeaderLabels(
            [header for header, _key in self._CAMPAIGN_COLUMNS]
        )
        self._campaign_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self._campaign_table.setVisible(False)
        ctl.addWidget(self._campaign_table)
        tabs.addTab(campaign_tab, "Campaign Report")

        rp.addWidget(tabs, stretch=1)
        splitter.addWidget(right_pane)

        # 40 / 60 split — summary card on the left is information-dense
        # but narrow; artefacts + SHACL results want the wider canvas.
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([440, 660])

        self._add_status_area()

    # ------------------------------------------------------------------
    # Page lifecycle
    # ------------------------------------------------------------------

    def _populate_campaign_report(self) -> None:
        """Fill the Campaign Report tab from ``state.campaign_report``.

        Placeholder outside a campaign session.  Cell rendering:
        the gate value shows PASS / FAIL / em-dash (unknown), other
        numerics print with general precision, absent values as
        em-dash.
        """
        if self._campaign_table is None:
            return
        report = self.state.campaign_report
        has_report = bool(report)
        self._campaign_table.setVisible(has_report)
        if self._campaign_placeholder is not None:
            self._campaign_placeholder.setVisible(not has_report)
        if not has_report:
            self._campaign_table.setRowCount(0)
            return

        self._campaign_table.setRowCount(len(report))
        for row_idx, row in enumerate(report):
            for col_idx, (_header, key) in enumerate(self._CAMPAIGN_COLUMNS):
                value = row.get(key)
                if key == "surface_gate_passed":
                    text = (
                        "PASS" if value == 1.0
                        else "FAIL" if value == 0.0
                        else "—"
                    )
                elif value is None or value == "":
                    text = "—"
                elif isinstance(value, float):
                    text = f"{value:.4g}"
                else:
                    text = str(value)
                self._campaign_table.setItem(
                    row_idx, col_idx, QTableWidgetItem(text),
                )
        self._campaign_table.resizeColumnsToContents()

    def _on_page_ready(self) -> None:
        """Populate the summary card + destination preview + planned artefacts."""
        # Before the training-result guard: a campaign whose every
        # member failed leaves no result to fold, but its report is
        # exactly what the user needs to see.
        self._populate_campaign_report()
        if not self.state.has_training_result():
            self.set_status(
                "No training result on state; finish training before exporting.",
                is_error=True,
            )
            if self._export_btn is not None:
                self._export_btn.setEnabled(False)
            return

        if self._export_btn is not None:
            self._export_btn.setEnabled(True)

        # A campaign exports every member unattended; the folded last
        # member already sits in its finalized slot, so a manual Export
        # here would duplicate it into a fresh one.
        if self.state.campaign_report and self.state.exported_file_path:
            if self._export_btn is not None:
                self._export_btn.setEnabled(False)
            self.set_status(
                "Campaign members are already exported — see the "
                "Campaign Report tab, then build the ensemble from the "
                "passers via the model browser."
            )

        self._populate_run_block()
        self._populate_param_card()
        self._populate_summary()
        self._populate_applicability()
        self._populate_snapshot_selector()
        # Fresh visit → the Run # spinner re-defaults to the scanned
        # auto slot; a manual override only sticks within one visit.
        self._run_seq_user_set = False
        self._refresh_destination()
        # Unconditional, not only on the view-mode branch of
        # _refresh_destination: leaving view mode must take the button
        # away again, and set_view_mode(False) does not touch a widget
        # that opted out of its sweep.
        self._sync_renumber_controls()
        self._populate_artefact_tree(written=False)
        self._reset_validation_view()

        # Layer 1 of the run-slot scheme ("suggest"): fail-soft
        # background pull so the auto slot reflects runs other
        # workstations already pushed.  Skipped while browsing a past
        # run — nothing will be allocated in view mode.
        if not self._view_mode_active:
            self._refresh_hub_state()

        # Loaded read-only runs already have their TTLs finalized on
        # disk under ``state.output_dir`` (set by
        # :meth:`CalibrationState.from_run_folder` to the loaded run
        # folder).  Surface them in the TTL Preview tab eagerly so the
        # user can read the graph without firing Export — which is
        # hidden in view mode anyway, and which would mis-write into
        # the loaded folder if it ever did fire (the destination
        # resolver allocates a new ``_NNN`` slot but the writer stages
        # into ``state.output_dir``).
        if self._view_mode_active and self.state.output_dir is not None:
            out = Path(self.state.output_dir)
            if out.is_dir() and any(out.rglob("*.ttl")):
                self._populate_ttl_preview(out)

    def _populate_run_block(self) -> None:
        """Fill material / method / ensemble labels."""
        if self._material_label is None:
            return
        self._material_label.setText(self.state.material_name or "—")
        method = "—"
        if self.state.method_uri:
            method = self.state.method_uri.rsplit("#", 1)[-1]
        self._method_label.setText(method)
        if self.state.is_ensemble():
            n = getattr(self.state.training_result, "n_successful_seeds", None)
            if n is None:
                n = self.state.ensemble_size
            self._ensemble_label.setText(f"Ensemble ({n} seeds)")
        else:
            self._ensemble_label.setText("Single seed")

    def _populate_param_card(self) -> None:
        """Mirror Page 4's parameter card — value + ± SE columns only."""
        if self._param_table is None:
            return
        jc = self.state.get_params() or {}
        se = self.state.get_standard_errors() or {}
        names = self.state.param_names()
        units = self.state.param_units()
        # Resize + relabel: a reloaded ZA run has 6/7 rows vs the JC-sized
        # table built at construction.
        self._param_table.setRowCount(len(names))
        for row, (name, unit) in enumerate(zip(names, units)):
            label = f"{name} ({unit})" if unit != "—" else name
            self._param_table.setItem(row, 0, QTableWidgetItem(label))
            val = jc.get(name)
            self._param_table.setItem(
                row, 1,
                QTableWidgetItem(f"{val:.4g}" if val is not None else "—"),
            )
            se_val = se.get(name)
            self._param_table.setItem(
                row, 2,
                QTableWidgetItem(
                    f"± {se_val:.4g}" if se_val is not None else "—"
                ),
            )
        self._param_table.resizeColumnsToContents()
        # After setRowCount above — fit_table_height snapshots the count.
        fit_table_height(self._param_table)

    def _populate_summary(self) -> None:
        """Fill the median RMSE / CCC / Adequacy labels with ensemble fallback."""
        assessment = self.state.assessment or self._ensemble_assessment_fallback()
        if not assessment:
            return
        summary = assessment.get("summary", {}) or {}
        self._summary_labels["rmse"].setText(
            f"{summary.get('RMSE_median', 0):.2f} ± "
            f"{summary.get('RMSE_iqr', 0):.2f}"
        )
        self._summary_labels["ccc"].setText(
            f"{summary.get('CCC_median', 0):.4f}"
        )
        self._summary_labels["adequacy"].setText(
            f"{summary.get('adequacy_ratio_median', 0):.3f}"
        )

    # ------------------------------------------------------------------
    # Export snapshot (single-seed PINN)
    # ------------------------------------------------------------------

    #: Human labels for the snapshot combo, keyed by stage tag.  Order
    #: mirrors ``SNAPSHOT_STAGES``; only stages with a checkpoint on
    #: disk are offered.
    _SNAPSHOT_LABELS: dict[str, str] = {
        "final": "Final (as trained)",
        "best_clean": "Best clean (phase-3 monotone)",
        "best_data": "Best data",
        "best_phys": "Best physics",
        "phase1_end": "Phase 1 end (data only)",
        "phase2_mid": "Phase 2 mid (ramp 50%)",
        "phase3_start": "Phase 3 start (full weight)",
    }

    def _seed_dirs(self) -> list[Path]:
        """Per-seed run folders of an ensemble, in member order.

        Empty for a single-seed run.  Sourced from
        ``EnsembleResult.seed_results`` rather than a glob so both
        layouts resolve: a fresh run's staged ``seed_NN/`` subfolders
        and a loaded run's members, which ``_finalize_ensemble_export``
        scattered into the sibling ``single_seed/`` slots.
        """
        if not self.state.is_ensemble():
            return []
        seed_results = getattr(
            self.state.training_result, "seed_results", None,
        ) or []
        dirs = []
        for sr in seed_results:
            out = getattr(sr, "output_dir", None)
            if out:
                dirs.append(Path(out))
        return dirs

    def _populate_snapshot_selector(self) -> None:
        """Fill the snapshot combo from the run's checkpoints.

        PINN only — SimplifiedFit is a closed-form scipy fit with no
        checkpoints to choose between.  Both run shapes are offered:

        - **Single-seed**: stages present in ``state.output_dir``.
        - **Ensemble**: stages present in *any* seed folder.  The
          union rather than the intersection, because a seed missing
          the requested stage falls back to ``final`` on its own
          rather than blocking the rebuild for the whole ensemble.

        The current derivation stage comes from
        ``dyn:hasExportSnapshot`` in the calibration config form data
        (restored by the run-folder loader) and defaults to ``final``.
        """
        if self._snapshot_combo is None or self._snapshot_group is None:
            return
        if self.state.method_uri == METHOD_SIMPLIFIED_FIT:
            self._snapshot_group.setVisible(False)
            return

        if self.state.is_ensemble():
            from dynamat.models.calibration.pinn.ensemble.snapshot import (
                available_ensemble_stages,
            )
            seed_dirs = self._seed_dirs()
            stages = available_ensemble_stages(seed_dirs) if seed_dirs else []
        elif self.state.output_dir:
            from dynamat.models.calibration.pinn.assessment.snapshot import (
                available_snapshot_stages,
            )
            stages = available_snapshot_stages(Path(self.state.output_dir))
        else:
            stages = []

        if not stages:
            self._snapshot_group.setVisible(False)
            return
        self._snapshot_group.setVisible(True)

        self._derived_stage = _snapshot_rebuild.current_stage(self.state)
        self._snapshot_combo.blockSignals(True)
        self._snapshot_combo.clear()
        for stage in stages:
            self._snapshot_combo.addItem(
                self._SNAPSHOT_LABELS.get(stage, stage), stage,
            )
        idx = self._snapshot_combo.findData(self._derived_stage)
        self._snapshot_combo.setCurrentIndex(max(idx, 0))
        self._snapshot_combo.blockSignals(False)
        self._on_snapshot_changed()

    def _selected_snapshot_stage(self) -> str:
        """Stage tag behind the combo's current row (``final`` fallback)."""
        if self._snapshot_combo is None:
            return "final"
        return self._snapshot_combo.currentData() or "final"

    def _on_snapshot_changed(self, _index: int = 0) -> None:
        """Gate Rebuild on a selection that differs from the derivation."""
        stage = self._selected_snapshot_stage()
        pending = stage != self._derived_stage
        if self._rebuild_btn is not None:
            self._rebuild_btn.setEnabled(
                pending and self._rebuild_worker is None
            )
        if self._snapshot_status is not None:
            if pending:
                self._snapshot_status.setText(
                    f"Artefacts describe: {self._derived_stage} — rebuild "
                    f"to re-derive them from '{stage}'."
                )
            else:
                self._snapshot_status.setText(
                    f"Artefacts describe: {self._derived_stage}"
                    + (" (as trained)" if self._derived_stage == "final" else "")
                )
        # A pending (un-rebuilt) selection must not be exportable —
        # the card would describe a different network than the pin.
        if self._export_btn is not None and not self._view_mode_active:
            self._export_btn.setEnabled(not pending)
        if self._reexport_btn is not None and pending:
            self._reexport_btn.setVisible(False)
        # Reached on rebuild completion and failure as well as on a
        # combo change, so it doubles as the Renumber button's
        # re-enable once the worker slot clears.
        self._sync_renumber_controls()

    def _on_rebuild_snapshot(self) -> bool:
        """Launch the background snapshot rebuild for the selected stage.

        Returns
        -------
        bool
            ``True`` when a worker was started, ``False`` when a guard
            fired (already surfaced to the user).  Qt ignores the value
            on the ``clicked`` connection;
            :meth:`_resolve_snapshot_split` reads it to decide whether an
            export can be deferred behind the rebuild.
        """
        if self._rebuild_worker is not None:
            return False
        stage = self._selected_snapshot_stage()
        if self.state.dataset is None:
            self.show_warning(
                "No Dataset",
                "The run's dataset is not loaded — cannot re-run the "
                "assessors.  Load the run through the launcher (which "
                "reloads the dataset with the run's own window settings) "
                "and try again.",
            )
            return False
        from ..workers.snapshot_rebuild_worker import SnapshotRebuildWorker
        # Same ctx derivation the run-folder loader uses for the
        # stress backend of a reloaded run — sibling module of this
        # feature, deliberate private import.
        from ..state._run_folder_loader import _ctx_from_dataset

        seed_dirs = self._seed_dirs()
        if self.state.is_ensemble() and not seed_dirs:
            self.show_warning(
                "No Seed Folders",
                "This ensemble's per-seed run folders could not be "
                "resolved, so there is nothing to re-derive.  Load the "
                "ensemble through the launcher (which resolves each "
                "prov:hadMember card back to its single_seed/ folder) "
                "and try again.",
            )
            return False

        if self._rebuild_btn is not None:
            self._rebuild_btn.setEnabled(False)
        # Slice the regenerated surface CSVs at the T*_ref the OOD page
        # pinned (dyn:hasSurfaceTstarRef), else the bounds card's, else
        # the dataset's mid-envelope, so a rebuild never re-bakes the
        # generator's dataset-blind 0.15.  Captured here so the recorded
        # value and the artefacts cannot drift.
        from dynamat.ontology.query import resolve_surface_tstar_ref

        self._pending_tstar_ref = resolve_surface_tstar_ref(
            self.state.calibration_config_form_data, self.state.dataset,
        )
        scope = f" across {len(seed_dirs)} seeds" if seed_dirs else ""
        self.set_status(
            f"Rebuilding artefacts from '{stage}'{scope} "
            f"(surfaces at T*_ref {self._pending_tstar_ref:.3f}) …"
        )
        self._rebuild_worker = SnapshotRebuildWorker(
            run_dir=Path(self.state.output_dir),
            stage=stage,
            dataset=self.state.dataset,
            training_config=self.state.training_config,
            model=self.state.model,
            ctx=_ctx_from_dataset(self.state.dataset),
            tstar_ref=self._pending_tstar_ref,
            seed_dirs=seed_dirs or None,
            parent=self,
        )
        self._rebuild_worker.finished_ok.connect(self._on_rebuild_done)
        self._rebuild_worker.finished_error.connect(self._on_rebuild_error)
        self._rebuild_worker.progress.connect(self._on_rebuild_progress)
        self._rebuild_worker.start()
        self._sync_renumber_controls()
        return True

    def _on_rebuild_progress(
        self, completed: int, total: int, label: str,
    ) -> None:
        """Per-seed progress line during an ensemble rebuild."""
        suffix = f" — re-deriving {label}" if label else ""
        self.set_status(
            f"Rebuilding from '{self._selected_snapshot_stage()}': "
            f"{completed}/{total} seeds{suffix} …"
        )

    def _on_rebuild_done(self, bundle) -> None:
        """Fold the rebuilt bundle into state and refresh the summary panes."""
        self._rebuild_worker = None
        if self.state.is_ensemble():
            stage, detail = self._apply_ensemble_bundle(bundle)
        else:
            stage, detail = self._apply_single_seed_bundle(bundle)

        _snapshot_rebuild.record_stage(
            self.state, stage, self._pending_tstar_ref,
        )
        self._derived_stage = stage

        self._populate_param_card()
        self._populate_summary()
        self._on_snapshot_changed()
        self.set_status(
            f"Artefacts rebuilt from '{stage}' ({detail}).  Export now "
            "describes that network."
        )
        # Retrofit path: a loaded (view-mode) run re-exports in place —
        # the normal Export button stays hidden by view mode.
        if self._reexport_btn is not None and self._view_mode_active:
            self._reexport_btn.setVisible(True)

        # Deferred export: the user resolved a surrogate/card split by
        # asking for the rebuild, so finish the export they started.
        # The in-place flag is restored first — _on_export reads it to
        # decide between the loaded folder and a new run slot.
        if self._pending_export_after_rebuild is not None:
            in_place = self._pending_export_after_rebuild
            self._pending_export_after_rebuild = None
            self._pending_in_place = in_place
            try:
                self._on_export()
            finally:
                self._pending_in_place = False

    def _apply_single_seed_bundle(self, bundle) -> tuple[str, str]:
        """Patch state from a :class:`SnapshotBundle`; return (stage, detail).

        See Also
        --------
        _snapshot_rebuild.apply_single_seed_bundle : the shared
            implementation, so the Residual Overlay page's rebuild
            performs the identical state transition.
        """
        return _snapshot_rebuild.apply_single_seed_bundle(self.state, bundle)

    def _apply_ensemble_bundle(self, bundle) -> tuple[str, str]:
        """Patch state from an :class:`EnsembleSnapshotBundle`.

        Records the bundle for the seed-card retrofit at export time,
        then delegates the state transition.

        See Also
        --------
        _snapshot_rebuild.apply_ensemble_bundle : the shared
            implementation.
        """
        outcome = _snapshot_rebuild.apply_ensemble_bundle(self.state, bundle)
        self._pending_ensemble_bundle = bundle
        return outcome

    def _on_rebuild_error(self, traceback_str: str) -> None:
        """Surface a rebuild failure without leaving the page wedged."""
        self._rebuild_worker = None
        # An export deferred behind this rebuild dies with it — the
        # cards still describe the old stage, which is the split the
        # user asked to close.  Drop the deferral rather than exporting
        # the state they declined.
        self._pending_export_after_rebuild = None
        self._on_snapshot_changed()
        self.show_error(
            "Snapshot Rebuild Failed",
            "The assessors could not be re-run against the selected "
            "checkpoint.  The state still describes the previous "
            "derivation.",
            details=traceback_str,
        )
        self.set_status("Snapshot rebuild failed.", is_error=True)

    def _on_reexport_in_place(self) -> None:
        """Re-export a loaded run into its own folder (same name / URIs)."""
        if not self.state.output_dir:
            return
        if not self.confirm_action(
            "Update Run In Place",
            f"Rewrite the cards of\n{Path(self.state.output_dir).name}\n"
            f"with the '{self._derived_stage}' snapshot derivation?  "
            "The run keeps its folder, URIs and hub slot.",
        ):
            return
        self._pending_in_place = True
        try:
            self._on_export()
        finally:
            # _on_export captures the flag into _pending_destination
            # before returning; reset so a later normal export is
            # unaffected.  (The validation callback reads the captured
            # destination, not this flag.)
            self._pending_in_place = False

    def _resolve_snapshot_split(
        self, forward_pin: str, in_place: bool,
    ) -> bool:
        """Offer to align a surrogate/card stage split; report whether to go on.

        The tabulated surrogate (``dyn:hasForwardCheckpoint``, pinned by
        Page 10's Compute) and the card artefacts
        (``dyn:hasExportSnapshot``) must name the same network or the
        export ships two — the 058/059 defect.  The old dialog only
        reported the split and told the user to go fix it elsewhere,
        which is friction on the common path: a run that computes a
        sweep at a stage other than the one its cards describe hits
        this on *every* export attempt.

        So the dialog now carries the remedy.  When the run actually
        holds a ``forward_pin`` checkpoint, the default button
        re-derives the cards from it — the same background rebuild the
        Export Snapshot combo offers — and re-fires the export when it
        lands.  The split stays exportable (it is recorded honestly in
        the activity TTL), it is just no longer the path of least
        resistance.

        Parameters
        ----------
        forward_pin : str
            Stage tag the surrogate is pinned to.
        in_place : bool
            Whether this export is a loaded run's re-export.  Carried
            across the deferral so the re-fired export still targets
            the run's own folder.

        Returns
        -------
        bool
            ``True`` to continue the current export, ``False`` to
            abandon it — either the user cancelled, or a rebuild is now
            in flight and :meth:`_on_rebuild_done` will re-fire.
        """
        from PyQt6.QtWidgets import QMessageBox

        can_rebuild = (
            self._snapshot_combo is not None
            and self._snapshot_combo.findData(forward_pin) >= 0
            and self._rebuild_worker is None
        )

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Snapshot / Surrogate Split")
        box.setText(
            f"The tabulated surrogate is pinned to \"{forward_pin}\" "
            f"(Forward Predictions page) but the card artefacts "
            f"describe \"{self._derived_stage}\" (Export Snapshot).  "
            "The export would ship two different networks."
        )
        if can_rebuild:
            box.setInformativeText(
                f"Rebuild re-derives the parameter card, uncertainties, "
                f"assessment and surfaces from \"{forward_pin}\" (a few "
                "seconds, in the background) and then exports.  The "
                "alternative is to recompute the forward sweep on "
                f"\"{self._derived_stage}\" from the Forward Predictions "
                "page, or to ship the split — which is recorded honestly "
                "in the activity TTL."
            )
            rebuild_btn = box.addButton(
                f"Rebuild cards from \"{forward_pin}\", then export",
                QMessageBox.ButtonRole.AcceptRole,
            )
        else:
            box.setInformativeText(
                f"This run has no checkpoint_{forward_pin}.pt, so the "
                "cards cannot be re-derived from it here.  Recompute "
                f"the forward sweep on \"{self._derived_stage}\" from "
                "the Forward Predictions page, or ship the split — "
                "which is recorded honestly in the activity TTL."
            )
            rebuild_btn = None
        split_btn = box.addButton(
            "Export with the split", QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(rebuild_btn or cancel_btn)
        box.exec()
        clicked = box.clickedButton()

        if clicked is split_btn:
            logger.warning(
                "Exporting with hasForwardCheckpoint=%r != "
                "hasExportSnapshot=%r (user confirmed).",
                forward_pin, self._derived_stage,
            )
            return True

        if clicked is rebuild_btn and rebuild_btn is not None:
            self._snapshot_combo.setCurrentIndex(
                self._snapshot_combo.findData(forward_pin)
            )
            if self._on_rebuild_snapshot():
                self._pending_export_after_rebuild = in_place
                return False
            # A rebuild guard fired (no dataset / no seed folders) and
            # already told the user why; leave the page usable.
            self.set_status(
                "Export cancelled: the artefacts could not be rebuilt "
                f"from \"{forward_pin}\".",
                is_error=True,
            )
            self._export_btn.setEnabled(True)
            return False

        self.set_status(
            "Export cancelled: align dyn:hasForwardCheckpoint and "
            "dyn:hasExportSnapshot.",
            is_error=True,
        )
        self._export_btn.setEnabled(True)
        return False

    def _populate_applicability(self) -> None:
        """Echo the three applicability ranges that land on the parameter card."""
        dataset = self.state.dataset
        if dataset is None:
            return
        strain = getattr(dataset, "strain_range", None)
        if strain is not None:
            self._applicability_labels["strain"].setText(
                f"[{strain[0]:.3f}, {strain[1]:.3f}]"
            )
        rate = getattr(dataset, "strain_rate_range", None)
        if rate is not None:
            self._applicability_labels["strain_rate"].setText(
                f"[{rate[0]:.0f}, {rate[1]:.0f}] /s"
            )
        ts = getattr(dataset, "T_star_range", None)
        if ts is not None:
            self._applicability_labels["T_star"].setText(
                f"[{ts[0]:.3f}, {ts[1]:.3f}]"
            )

    def _refresh_destination(self) -> None:
        """Re-derive the auto slot, sync the Run # spinner, update the label.

        The spinner is reset to the freshly scanned next-free sequence
        unless the user has manually overridden it this visit
        (``_run_seq_user_set``) — so a hub pull completing in the
        background moves the default forward without clobbering a
        deliberate manual choice.

        A **loaded** run takes the other branch entirely: it is already
        on disk, so its destination is its own folder, and the spinner
        seeds to its own sequence.  Running the auto scan there showed a
        next-free slot the loaded run has nothing to do with — harmless
        while Export was hidden and the spinner frozen, misleading now
        that the spinner drives the Renumber move.
        """
        if self._destination_label is None:
            return
        run_dir = self._loaded_run_dir()
        if run_dir is not None:
            if self._run_seq_spin is not None and not self._run_seq_user_set:
                seq = self._sequence_of(run_dir.name)
                if seq is not None:
                    self._run_seq_spin.blockSignals(True)
                    self._run_seq_spin.setValue(seq)
                    self._run_seq_spin.blockSignals(False)
            self._show_loaded_destination(run_dir)
            return
        try:
            auto_dest = self._resolve_auto_destination()
        except Exception as e:
            self._destination_label.setText(f"(unresolved: {e})")
            return
        if self._run_seq_spin is not None and not self._run_seq_user_set:
            seq = self._sequence_of(auto_dest.name)
            if seq is not None:
                self._run_seq_spin.blockSignals(True)
                self._run_seq_spin.setValue(seq)
                self._run_seq_spin.blockSignals(False)
        try:
            dest = self._resolve_destination()
        except Exception as e:
            self._destination_label.setText(f"(unresolved: {e})")
            return
        self._destination_label.setText(str(dest))
        self._destination_label.setStyleSheet("color: white; padding: 4px;")

    def _on_run_seq_changed(self, _value: int) -> None:
        """Manual Run # override — re-resolve the destination + planned tree.

        Marks the spinner user-set so background hub refreshes stop
        resetting it for the rest of this page visit.  On a loaded run
        the spinner names a *move* target instead, so the label follows
        the renumber destination and the planned tree — which describes
        a write that is not going to happen — is left alone.
        """
        self._run_seq_user_set = True
        if self._destination_label is None:
            return
        run_dir = self._loaded_run_dir()
        if run_dir is not None:
            self._show_loaded_destination(run_dir)
            return
        try:
            dest = self._resolve_destination()
        except Exception as e:
            self._destination_label.setText(f"(unresolved: {e})")
            return
        self._destination_label.setText(str(dest))
        self._populate_artefact_tree(written=False)

    @staticmethod
    def _sequence_of(run_name: str) -> int | None:
        """Trailing 3-digit sequence of a run name, or ``None``."""
        m = re.search(r"_(\d{3})$", run_name)
        return int(m.group(1)) if m else None

    # ------------------------------------------------------------------
    # Renumber (loaded run)
    # ------------------------------------------------------------------

    def _loaded_run_dir(self) -> Path | None:
        """The loaded run's own on-disk folder, or ``None``.

        ``None`` outside view mode (a live session's ``output_dir`` is a
        temp staging tree, not a run slot) and when the folder has since
        gone.
        """
        if not self._view_mode_active or not self.state.output_dir:
            return None
        path = Path(self.state.output_dir)
        return path if path.is_dir() else None

    def _renumber_target(self) -> tuple[Path, str] | None:
        """``(target folder, new run name)`` the spinner names, or ``None``.

        ``None`` when there is nothing to move to: no loaded run, an
        unparseable name, a sequence outside 1-999, or the run's own
        sequence.  Only the ``NNN`` field is substituted — see
        :func:`~dynamat.models.calibration.io.run_names.renumbered_run_name`
        — so the target is always a sibling of the source.
        """
        run_dir = self._loaded_run_dir()
        if run_dir is None or self._run_seq_spin is None:
            return None
        new_name = renumbered_run_name(run_dir.name, self._run_seq_spin.value())
        if new_name is None or new_name == run_dir.name:
            return None
        return run_dir.with_name(new_name), new_name

    def _show_loaded_destination(self, run_dir: Path) -> None:
        """Point the Destination label at the run, or at its move target."""
        if self._destination_label is None:
            return
        target = self._renumber_target()
        self._destination_label.setText(str(target[0] if target else run_dir))
        self._destination_label.setStyleSheet("color: white; padding: 4px;")
        self._sync_renumber_controls()

    def _work_in_flight(self) -> bool:
        """Whether a background rebuild or SHACL pass is still running."""
        return (
            self._rebuild_worker is not None
            or self._validation_worker is not None
        )

    def _sync_renumber_controls(self) -> None:
        """Show / label the Renumber button for the current spinner value.

        Hidden unless a loaded **single-seed** run is on screen: an
        ensemble renumbers as a family (its folder plus its member
        slots), which is not wired — the pre-flight refuses it, and
        offering a button that always refuses is worse than not offering
        one.  The label carries the target sequence so the move is
        legible before the dialog opens.
        """
        if self._renumber_btn is None:
            return
        run_dir = self._loaded_run_dir()
        parsed = parse_run_name(run_dir.name) if run_dir is not None else None
        eligible = parsed is not None and not parsed.is_ensemble
        self._renumber_btn.setVisible(eligible)
        if not eligible:
            self._renumber_btn.setEnabled(False)
            return
        target = self._renumber_target()
        self._renumber_btn.setEnabled(
            target is not None and not self._work_in_flight()
        )
        self._renumber_btn.setText(
            f"Renumber Run to {target[1].rsplit('_', 1)[-1]}…" if target
            else "Renumber Run"
        )

    def _on_renumber_clicked(self) -> None:
        """Move the loaded run to the Run # slot, guards and dialogs first.

        Presentation only — every decision comes from
        :func:`..state.run_renumber.check_renumberable`: blockers are
        rendered as a refusal, warnings as the confirm body.  An
        occupied target adds a second, destructive-role confirmation,
        because that is the one branch that permanently deletes a run
        the user did not select for deletion.

        A pending snapshot rebuild is folded in rather than asked
        separately: the rebuilt cards are written into the new slot by
        the same in-place export the Re-export button would have run,
        and the renumber confirm says so.
        """
        from ..state.run_renumber import (
            RenumberBlocked, check_renumberable, renumber_run,
        )
        from PyQt6.QtWidgets import QApplication

        run_dir = self._loaded_run_dir()
        target = self._renumber_target()
        if run_dir is None or target is None or self._run_seq_spin is None:
            return
        if self._work_in_flight():
            self.show_warning(
                "Still Working",
                "A rebuild or validation pass is running — wait for it "
                "to finish before moving the run.",
            )
            return

        sequence = self._run_seq_spin.value()
        verdict = check_renumberable(run_dir, sequence, self.ontology_manager)
        if not verdict.ok:
            logger.warning(
                "Renumber of %s to %03d refused: %s",
                run_dir.name, sequence, "; ".join(verdict.blockers),
            )
            self.show_error(
                "Renumber Blocked", "\n\n".join(verdict.blockers),
            )
            self.set_status(
                f"Renumber to {sequence:03d} blocked.", is_error=True,
            )
            return

        reexport = self._reexport_btn is not None and self._reexport_btn.isVisible()
        if not self._confirm_renumber(verdict, reexport=reexport):
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = renumber_run(
                run_dir, sequence, self.ontology_manager, verdict=verdict,
            )
        except RenumberBlocked as exc:
            self.show_error("Renumber Blocked", "\n\n".join(exc.verdict.blockers))
            return
        except Exception as exc:  # noqa: BLE001 - surfaced with the traceback
            logger.error(
                "Renumber of %s to %03d failed: %s",
                run_dir.name, sequence, exc, exc_info=True,
            )
            self.show_error(
                "Renumber Failed",
                "The run could not be moved.  Its folder may be partly "
                "renamed — the rewrite is idempotent, so retrying "
                "completes it.",
                details=str(exc),
            )
            self.set_status("Renumber failed.", is_error=True)
            return
        finally:
            QApplication.restoreOverrideCursor()

        self._after_renumber(result, reexport=reexport)

    def _confirm_renumber(self, verdict, *, reexport: bool) -> bool:
        """Confirm the move; ask twice when a run is about to be replaced.

        Parameters
        ----------
        verdict : RenumberVerdict
            A passing pre-flight.  Its ``warnings`` are the body of the
            first dialog; a non-``None`` ``occupant`` triggers the
            second.
        reexport : bool
            Whether a snapshot rebuild is pending, in which case the
            in-place re-export runs after the move and the first dialog
            says so.

        Returns
        -------
        bool
            ``True`` to proceed.  Both dialogs default to *No*.
        """
        from PyQt6.QtWidgets import QMessageBox

        body = (
            f"Move\n  {verdict.old_name}\nto\n  {verdict.new_name}\n\n"
            "The folder, every filename inside it, and the activity / "
            "card URIs are rewritten.  The old slot is freed."
        )
        if verdict.warnings:
            body += "\n\n" + "\n\n".join(verdict.warnings)
        if reexport:
            body += (
                f"\n\nThe rebuilt '{self._derived_stage}' cards are "
                "written into the new slot as part of this move."
            )
        if verdict.referrers:
            # Every record the move rewrites, behind Show Details: a run
            # the FEA matrix ran on is named by hundreds of simulations.
            if not self.confirm_action(
                "Renumber Run", body,
                details="\n".join(str(p) for p in verdict.referrers),
            ):
                return False
        elif not self.confirm_action("Renumber Run", body):
            return False

        if verdict.occupant is None:
            return True

        # Second gate.  Everything above is reversible by renumbering
        # back; this branch is not — a run the user never selected for
        # deletion is about to go, and on Windows there is no recycle
        # bin behind safe_delete_path.
        active_note = (
            "\n\nIt is this material's ACTIVE card."
            if verdict.occupant_is_active else ""
        )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Replace Run — Final Confirmation")
        box.setText(
            f"{verdict.new_name} will be permanently deleted to free "
            f"slot {verdict.new_name.rsplit('_', 1)[-1]}."
        )
        box.setInformativeText(
            f"{verdict.old_name} then takes its place, its name, and its "
            f"card URI.{active_note}\n\nThis cannot be undone."
        )
        box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes

    def _after_renumber(self, result, *, reexport: bool) -> None:
        """Re-point state + the page at the moved run, then push it.

        The hub push carries **both** paths.  A rename is a delete plus
        an add, and staging only the new folder would leave the hub — and
        every other workstation — holding a ghost copy under the old
        name.  It is a plain fail-soft push, not
        :meth:`_attempt_run_claim`: the claim's contested branch
        auto-renumbers to the next free slot, which is exactly what a
        deliberate slot choice must not do.
        """
        self.state.output_dir = result.new_dir
        self.state.exported_file_path = result.new_dir
        self.ontology_manager.bump_disk_reload_count()
        # The move consumed the override; the spinner now *is* the run's
        # own sequence, so let the next refresh track it again.
        self._run_seq_user_set = False
        self._show_loaded_destination(result.new_dir)
        self._populate_artefact_tree(written=True)
        self._populate_ttl_preview(result.new_dir)

        detail = (
            f", {len(result.referrers)} referrer(s) retargeted"
            if result.referrers else ""
        )
        replaced = f", replaced {result.replaced.name}" if result.replaced else ""
        self._last_export_status = (
            f"Renumbered {result.old_name} → {result.new_name}"
            f"{replaced}{detail}"
        )
        self.set_status(self._last_export_status)

        if result.residual or result.stale:
            self.show_warning(
                "Renumber Incomplete",
                f"{len(result.residual)} path(s) under {result.new_name} "
                f"and {len(result.stale)} record(s) outside it still "
                f"mention {result.old_name}.  The run's identity is "
                "inconsistent — inspect them before relying on the graph.",
                details="\n".join([*result.residual, *map(str, result.stale)]),
            )

        # The rewritten records go with the run: a simulation or a fork
        # left uncommitted would reach the hub only with the exit commit.
        push_saved_paths(
            self.get_main_window(),
            f"calibration: renumber {result.old_name} -> {result.new_name}",
            [result.old_dir, result.new_dir, *result.referrers],
        )

        if reexport:
            self._pending_in_place = True
            try:
                self._on_export()
            finally:
                self._pending_in_place = False

    def _resolve_destination(self) -> Path:
        """Return the export path, honouring the Run # spinner override.

        The directory layout is fixed
        (``<root>/<material>/{single_seed,ensemble}/<PREFIX>_<mat>_<NNN>``);
        only the NNN sequence is user-adjustable via the spinner.  While
        the spinner still shows "auto" (value 0, before the first page
        sync), the sequence is auto-allocated from the local scan.
        Runs on an export-controlled material route to
        :attr:`Config.RESTRICTED_CALIBRATION_DIR` instead (local-only,
        never synced).
        """
        from ..state.calibration_writer import resolve_calibration_destination
        sequence = (
            self._run_seq_spin.value()
            if self._run_seq_spin is not None and self._run_seq_spin.value() > 0
            else None
        )
        return resolve_calibration_destination(
            self.state, ontology_manager=self.ontology_manager,
            sequence=sequence,
        )

    def _refuse_held_number(self, destination: Path) -> bool:
        """Refuse a run number that records outside its folder still name.

        The auto slot is never held (the allocator skips held numbers);
        a number typed into the Run # control can be: a gap left by a
        deleted run whose card a fork or a simulation still names, or
        another run's folder.  Exporting there would hand the new run
        every link that named the old one.

        Returns
        -------
        bool
            ``True`` when the export was refused (a warning was shown).
        """
        from ..state.calibration_writer import (
            describe_holding_records, records_holding_runs,
        )

        holders = records_holding_runs([destination])
        if not holders:
            return False
        self.show_warning(
            "Run Number Held",
            "Records still name this run's card or activity:\n\n"
            + "\n".join(f"  • {line}" for line in describe_holding_records(holders))
            + "\n\nA new run under this number would take over their links. "
              "Pick another Run #: a number frees itself once no record "
              "names it.",
        )
        return True

    def _resolve_auto_destination(self) -> Path:
        """Auto-allocated destination (local next-free scan, no override)."""
        from ..state.calibration_writer import resolve_calibration_destination
        return resolve_calibration_destination(
            self.state, ontology_manager=self.ontology_manager,
        )

    def _ensemble_assessment_fallback(self) -> dict | None:
        """Pick the median seed's assessment for ensemble runs."""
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

    # ------------------------------------------------------------------
    # Artefact tree
    # ------------------------------------------------------------------

    def _planned_artefacts(self) -> list[tuple[str, list[str]]]:
        """Group the planned files for the tree view.

        Returns
        -------
        list[tuple[str, list[str]]]
            ``[(section_title, [relative_path, …]), …]`` so the tree
            can render the groups before / after the write.
        """
        groups: list[tuple[str, list[str]]] = []

        # Run-name prefix derived from the resolved destination — the
        # writer prefixes every top-level file with the destination
        # folder name (e.g. PINN_A356_001) so the planned-tree
        # display matches what will land on disk.  A loaded run is its
        # own destination; resolving one there would name the next free
        # slot and prefix the whole listing with a run that does not
        # exist.
        try:
            run_dir = self._loaded_run_dir()
            run_name = (
                run_dir.name if run_dir is not None
                else self._resolve_destination().name
            )
        except Exception:
            run_name = "<run>"
        prefix = f"{run_name}_"

        if self.state.is_ensemble():
            # Ensemble layout: top-level cards land in the ensemble
            # destination; each per-seed slot lands under
            # ``single_seed/<PINN_<material>_<NNN>>/`` (allocated by
            # ``_finalize_ensemble_export`` at copy time).  Per-seed
            # slot names aren't known until finalize, so the planned
            # tree shows a count + the layout pattern instead of
            # enumerating them.
            from ..state.calibration_writer import (
                _material_slug, _run_prefix,
            )
            n_seeds = self._count_planned_seeds()
            ensemble_files = [
                f"{prefix}calibration_activity.ttl",
                f"{prefix}parameter_card.ttl",
                f"{prefix}training_card.json",
                "ensemble_summary/ (param_spread + surface_uncertainty + "
                "adequacy_concordance CSVs)",
            ]
            groups.append(("Ensemble TTL (this folder)", ensemble_files))
            slot_pattern = (
                f"single_seed/{_run_prefix(self.state)}_"
                f"{_material_slug(self.state.material_name)}_<NNN>/"
            )
            groups.append((
                "Per-seed slots (sibling single_seed/)",
                [f"{slot_pattern}   ×{n_seeds}"],
            ))
        else:
            groups.append(("Calibration TTL", [
                f"{prefix}calibration_activity.ttl",
                f"{prefix}parameter_card.ttl",
                f"{prefix}training_card.json",
            ]))

        # Output tree is method-specific.  SimplifiedFit (scipy
        # least-squares) has no checkpoint, training logs, NN surfaces,
        # or MAT_224 tables — it writes only the per-test assessment
        # CSVs.  Listing the PINN artefacts for a scipy fit was
        # misleading (the dynamic AnalysisFile scan never emits them,
        # but the preview implied they would be written).
        if self.state.method_uri == METHOD_SIMPLIFIED_FIT:
            groups.append(("Fit outputs", [
                "assessment/   (per_test_metrics.csv + material_summary.csv)",
            ]))
        else:
            groups.append(("Trainer tree", [
                f"{prefix}checkpoint_final.pt  (+ best_data / best_phys / phase snapshots)",
                "logs/   (epoch_metrics.csv + diagnostics)",
                "surfaces/   (NN / model trajectory CSVs)",
                "assessment/   (per_test_metrics.csv + material_summary.csv)",
            ]))

            # Tabulated curve output comes from the NN forward solver
            # (PINN Page 10) — not applicable to the closed-form fit.  JC
            # writes a MAT_224 deliverable (mat224/); a model with no native
            # tabulated card (ZA) writes the same curves as a surrogate
            # (tabulated_surrogate/), not a MAT_224 instance.
            tab_label = self.state.model.tabulated_card or "Tabulated surrogate"
            tab_dir = "mat224" if self.state.model.tabulated_card else "tabulated_surrogate"
            if self.state.forward_predictions:
                tab_files = [f"{tab_dir}/load_curve_{r}s.csv"
                             for r in sorted(self.state.forward_predictions.keys())]
                tab_files.append(f"{tab_dir}/mat224_table1.csv")
                groups.append((f"{tab_label} (Page 10 cache)", tab_files))
            else:
                groups.append((f"{tab_label} (Page 10 cache)", [
                    "(no cached predictions — Compute on Page 10 to include)",
                ]))

        if self._save_residuals_checkbox and self._save_residuals_checkbox.isChecked():
            # Don't enumerate every per-test slug — the listing scales with
            # N_tests × N_seeds and would dwarf the rest of the tree.  A
            # parenthesised count is enough to confirm the section will
            # be populated after validation passes.
            n_files = self._count_residual_files_planned()
            scope = "per-seed seed_NN/assessment/" if self.state.is_ensemble() else "assessment/"
            groups.append(("Per-test residual CSVs (opt-in)", [
                f"{scope}residuals/<test>_residual.csv  ×{n_files}",
            ]))

        return groups

    def _count_planned_seeds(self) -> int:
        """Number of per-seed slots :meth:`_planned_artefacts` will preview.

        Returns the count of *successful* seeds carried on
        ``state.training_result.seed_results`` so the planned-tree
        label tracks the actual slot count that
        :func:`_finalize_ensemble_export` will allocate.  ``0`` when
        not an ensemble run or the result is missing — the planned
        line degrades to ``×0`` rather than misreporting.
        """
        if not self.state.is_ensemble():
            return 0
        result = self.state.training_result
        seed_results = getattr(result, "seed_results", None) or []
        return len(seed_results)

    def _count_residual_files_planned(self) -> int:
        """Total residual CSVs that the opt-in save would emit.

        Sums per-seed counts for ensemble runs; falls back to the
        single-seed assessment's test count otherwise.  Returns ``0``
        when no per-test arrays are reachable (training not done yet,
        or a corrupt EnsembleResult) — the planned tree label degrades
        to ``×0`` rather than misreporting.
        """
        if self.state.is_ensemble():
            result = self.state.training_result
            seed_results = getattr(result, "seed_results", []) or []
            total = 0
            for sr in seed_results:
                arrays = (getattr(sr, "assessment", None) or {}).get(
                    "per_test_arrays", {},
                )
                total += len(arrays)
            return total
        assessment = self.state.assessment or self._ensemble_assessment_fallback()
        return len((assessment or {}).get("per_test_arrays", {}))

    def _populate_artefact_tree(self, *, written: bool) -> None:
        """Render the planned / written artefact tree.

        Parameters
        ----------
        written : bool
            ``False`` before Export (status column reads "planned");
            ``True`` afterwards (status reads "written" with file-
            existence verified, or "missing" if the writer skipped).
        """
        if self._artefact_tree is None:
            return
        self._artefact_tree.clear()
        dest = self.state.exported_file_path if written else None

        for section, files in self._planned_artefacts():
            parent = QTreeWidgetItem([section, ""])
            self._artefact_tree.addTopLevelItem(parent)
            for rel in files:
                item = QTreeWidgetItem([rel, ""])
                if written and dest is not None and "(" not in rel:
                    candidate = Path(dest) / rel.rstrip("/")
                    status = "written" if candidate.exists() else "missing"
                    item.setText(1, status)
                else:
                    item.setText(1, "planned")
                parent.addChild(item)
            parent.setExpanded(True)

    def _populate_ttl_preview(self, directory: Path) -> None:
        """Populate the TTL Preview tab from every ``*.ttl`` under ``directory``.

        Walks ``directory.rglob("*.ttl")`` and creates one nested tab
        per file with the file's contents in a read-only monospaced
        ``QPlainTextEdit``.  Tab labels are the path relative to the
        directory so per-seed ensemble cards stay distinguishable
        (e.g. ``seed_42/PINN_A356_001_parameter_card.ttl``).  The
        empty-state placeholder is hidden once at least one TTL is
        loaded.

        Files that cannot be read are surfaced as a single-tab error
        banner rather than silently dropped — a missing read is a real
        defect the user should see.
        """
        if self._ttl_preview_tabs is None:
            return
        self._ttl_preview_tabs.clear()
        ttl_files = sorted(Path(directory).rglob("*.ttl"))
        if not ttl_files:
            self._ttl_preview_tabs.setVisible(False)
            if self._ttl_preview_placeholder is not None:
                self._ttl_preview_placeholder.setText(
                    f"No TTL files found under {directory}."
                )
                self._ttl_preview_placeholder.setVisible(True)
            return

        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.Monospace)
        for ttl_path in ttl_files:
            rel = ttl_path.relative_to(directory)
            editor = QPlainTextEdit()
            editor.setReadOnly(True)
            editor.setFont(mono)
            try:
                editor.setPlainText(ttl_path.read_text(encoding="utf-8"))
            except OSError as exc:
                editor.setPlainText(f"# Could not read {ttl_path}: {exc}")
            # Short tab title — basename is usually unique enough; the
            # relative path is on the tooltip for ensemble runs where
            # multiple seeds share the same basename.
            self._ttl_preview_tabs.addTab(editor, ttl_path.name)
            self._ttl_preview_tabs.setTabToolTip(
                self._ttl_preview_tabs.count() - 1, str(rel),
            )
        if self._ttl_preview_placeholder is not None:
            self._ttl_preview_placeholder.setVisible(False)
        self._ttl_preview_tabs.setVisible(True)

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------

    def _on_export(self) -> None:
        """Validate first, then write — SHPB / specimen-form gating pattern.

        Steps, in order:

        1. Resolve the destination + confirm overwrite if non-empty.
        1b. Confirm any wizard-state contradiction that would ship a
           misleading card — currently
           :func:`..state._artefact_preflight.missing_tabulated_export`
           (a pinned forward checkpoint with no cached predictions).
        2. Call :func:`prepare_calibration_artefacts` — writes TTL +
           JSON into ``state.output_dir`` (temp area beside the
           trainer artefacts).  Nothing leaves the temp area yet.
        3. Launch :class:`ValidationWorker` to run SHACL validation
           against the staged temp artefacts on a background thread.
           The button stays disabled; the rest of the wizard remains
           interactive.  :meth:`_on_validation_done` fires on
           completion.
        """
        if not self.state.has_training_result():
            self.show_warning("No Result", "Train first, then export.")
            return

        from ..state.calibration_writer import prepare_calibration_artefacts

        try:
            # In-place re-export (loaded-run snapshot rebuild): the
            # destination is the loaded folder itself — same name,
            # URIs, and hub slot.  Confirmed by _on_reexport_in_place,
            # so the not-empty overwrite prompt below is skipped.
            in_place = self._pending_in_place
            destination = (
                Path(self.state.output_dir) if in_place
                else self._resolve_destination()
            )
        except Exception as e:
            self.show_error("Destination Unresolvable", str(e))
            return

        if not in_place and self._refuse_held_number(destination):
            return

        if not in_place and destination.exists() and any(destination.iterdir()):
            if not self.confirm_action(
                "Destination Not Empty",
                f"{destination}\nalready contains files.  Overwrite?",
            ):
                return

        self._export_btn.setEnabled(False)

        # Read the "Mark as active" checkbox once and capture for use
        # in both the writer (dyn:isActive triple) and the finalize
        # step triggered by _on_validation_done.  Capturing here avoids
        # reading widget state mid-flight if the user interacts with the
        # UI during the background validation pass.
        self._pending_mark_active = (
            self._mark_active_checkbox is not None
            and self._mark_active_checkbox.isChecked()
        )
        self._pending_destination = destination

        # 1) Write TTL/JSON into the temp area beside the trainer
        # artefacts.  Nothing leaves temp yet.
        # Current user URI is stamped onto the activity + card as
        # ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy`` / ``dyn:hasUser``
        # (same provenance the specimen form lays down on every save).
        # The writer requires a creator (review finding H8), so block
        # here with a message instead of letting it raise.
        wizard = self.wizard()
        current_user = (
            wizard.get_current_user()
            if wizard is not None and hasattr(wizard, "get_current_user")
            else None
        )
        if not current_user:
            self.show_warning(
                "No User Selected",
                "Select a user in the action panel before exporting - "
                "every calibration activity and card records the user "
                "who created it.",
            )
            self._export_btn.setEnabled(True)
            return

        # 0b) Wizard-state pre-flight — no staged files needed, so it
        # runs before anything is written.  Page 10 pins
        # dyn:hasForwardCheckpoint at Compute time and clears the
        # cached predictions whenever the checkpoint combo changes, so
        # browsing a second snapshot without recomputing leaves the pin
        # behind with nothing to write (run ZAPINN_SS316_001,
        # 2026-08-03).  Confirm rather than block: a deliberate
        # metadata-only re-export is legitimate — what was wrong before
        # is that _write_mat224 returned 0 and said nothing.
        from ..state._artefact_preflight import missing_tabulated_export

        pinned_checkpoint = missing_tabulated_export(
            self.state.calibration_config_form_data,
            self.state.forward_predictions,
        )
        if pinned_checkpoint is not None:
            curve_dir = (
                "mat224/" if self.state.model.tabulated_card
                else "tabulated_surrogate/"
            )
            if not self.confirm_action(
                "Forward Predictions Not Computed",
                f"The activity card will record "
                f"dyn:hasForwardCheckpoint = \"{pinned_checkpoint}\", but "
                f"no forward predictions are cached — {curve_dir} will "
                "be omitted from the export.\n\n"
                "This happens when the checkpoint selector is changed "
                "after computing: the change clears the cached sweep "
                "but leaves the pinned tag.\n\n"
                "Cancel, then go back to the Forward Predictions page, "
                f"select \"{pinned_checkpoint}\" and press Compute — or "
                "continue and export the card without the tabulated "
                "curves.",
            ):
                logger.warning(
                    "Export cancelled: dyn:hasForwardCheckpoint=%r pinned "
                    "with no cached forward predictions.", pinned_checkpoint,
                )
                self.set_status(
                    "Export cancelled: recompute the forward predictions "
                    f"with checkpoint \"{pinned_checkpoint}\".",
                    is_error=True,
                )
                self._export_btn.setEnabled(True)
                return
            logger.warning(
                "Exporting with dyn:hasForwardCheckpoint=%r and no cached "
                "forward predictions — %s will be omitted (user confirmed).",
                pinned_checkpoint, curve_dir,
            )

        # 0b-bis) Ensemble stage uniformity.  ``best_clean`` is a
        # latch, so a seed whose phase-3 trajectory never produced a
        # rate-monotone probe has no such checkpoint and falls back to
        # ``final`` on its own — deliberate (dropping it can push the
        # ensemble under its 3-seed minimum) but it means the
        # consensus spans two networks.  Confirm rather than block:
        # the fallback is recorded per seed in the cards and in
        # ensemble_summary/adequacy_concordance.csv, so the export is
        # honest either way; what must not happen is shipping it
        # silently.
        from ..state._artefact_preflight import mixed_snapshot_seeds

        mixed = mixed_snapshot_seeds(self.state.training_result)
        if mixed is not None:
            requested, fallback_labels = mixed
            n_seeds = self._count_planned_seeds()
            # Two distinct situations wear the same fallback flag, and
            # conflating them misleads: every seed falling back is a
            # uniform ensemble at the wrong stage (the cards record
            # 'final' honestly), while some seeds falling back is a
            # consensus genuinely spanning two networks.
            uniform = len(fallback_labels) >= n_seeds > 0
            if uniform:
                title = "Snapshot Stage Unavailable"
                body = (
                    f"No seed has a '{requested}' checkpoint — the "
                    f"latch never fired in this run — so all {n_seeds} "
                    "fell back to 'final'.\n\n"
                    "The export is internally consistent: every card, "
                    "including the ensemble's, records 'final'.  What "
                    f"you will not get is a '{requested}' deliverable.\n\n"
                    "Continue with the final-epoch ensemble, or cancel."
                )
            else:
                title = "Mixed Snapshot Stages"
                body = (
                    f"{len(fallback_labels)} of {n_seeds} seeds have no "
                    f"'{requested}' checkpoint and fell back to 'final':\n"
                    f"  {', '.join(fallback_labels)}\n\n"
                    "The consensus parameters are therefore a median "
                    "over more than one training stage.  This is "
                    "recorded per-seed in the cards and in the snapshot "
                    "column of "
                    "ensemble_summary/adequacy_concordance.csv.\n\n"
                    "Continue, or cancel and rebuild from a stage every "
                    "seed has (e.g. 'final')."
                )
            if not self.confirm_action(title, body):
                self.set_status(
                    f"Export cancelled: {len(fallback_labels)} seed(s) "
                    f"lack a '{requested}' checkpoint.",
                    is_error=True,
                )
                self._export_btn.setEnabled(True)
                return
            logger.warning(
                "Exporting an ensemble with mixed snapshot stages "
                "(requested %r; %s fell back to final) — user confirmed.",
                requested, ", ".join(fallback_labels),
            )

        # 0c) One-network principle: the tabulated surrogate's pin
        # (Page 10) and the card derivation (Export Snapshot) should
        # name the same stage — runs 058/059 shipped a best_clean
        # surrogate beside a final-epoch card, which is exactly the
        # split the snapshot selector exists to close.  Confirm rather
        # than block: a deliberate mixed export stays possible, but
        # never silent.
        forward_pin = (self.state.calibration_config_form_data or {}).get(
            f"{DYN_NS}hasForwardCheckpoint"
        )
        if (
            forward_pin
            and self._snapshot_group is not None
            and self._snapshot_group.isVisible()
            and forward_pin != self._derived_stage
        ):
            if not self._resolve_snapshot_split(str(forward_pin), in_place):
                return

        try:
            self.set_status("Staging artefacts for validation …")
            staged_dir = prepare_calibration_artefacts(
                self.state, self.ontology_manager,
                destination=destination,
                is_active=self._pending_mark_active,
                created_by=current_user,
                ensemble_bundle=self._pending_ensemble_bundle,
            )
        except Exception as e:
            self.show_error("Staging Failed", str(e))
            self._export_btn.setEnabled(True)
            return

        self._pending_staged_dir = staged_dir

        # 1b) Card-vs-checkpoint pre-flight.  SHACL validates that the
        # graph is well formed; it cannot see that the architecture
        # block disagrees with the ``.pt`` file beside it (run 014
        # shipped exactly that).  Block before the SHACL pass so a
        # drifted card never reaches the destination.
        from ..state._artefact_preflight import verify_staged_artefacts

        # Ensemble roots hold no checkpoint of their own — the seed
        # folders do, and a finalized ensemble's live in the sibling
        # single_seed/ tree where no glob of the staged dir reaches
        # them.  Passing them explicitly is what lets the pre-flight
        # check an ensemble at all; before this it reported "No
        # checkpoint_final.pt" and blocked every ensemble export.
        discrepancies = verify_staged_artefacts(
            staged_dir, destination.name,
            seed_dirs=self._seed_dirs() or None,
        )
        if discrepancies:
            logger.error(
                "Artefact pre-flight blocked the export of %s: %s",
                destination.name, "; ".join(discrepancies),
            )
            self.show_error(
                "Artefact Pre-Flight Failed",
                "The staged activity card does not describe the staged "
                "checkpoint.  Export blocked before SHACL validation — "
                "fix the run's artefacts (or re-train) before exporting.",
                details="\n\n".join(discrepancies),
            )
            self.set_status(
                f"Export blocked: {len(discrepancies)} card/checkpoint "
                "discrepancy(ies).",
                is_error=True,
            )
            self._export_btn.setEnabled(True)
            return

        # Populate the TTL Preview tab from the staged artefacts so the
        # user can eyeball what's about to be validated.  Runs before
        # the worker kicks off because the staged tree is stable at
        # this point and the preview is read-only.
        self._populate_ttl_preview(staged_dir)

        # 2) Launch background SHACL validation.  The Export button
        # stays disabled while the worker runs; _on_validation_done
        # handles the conforming / blocking paths.
        from ..workers.validation_worker import ValidationWorker
        worker = ValidationWorker(
            destination=staged_dir,
            ontology_manager=self.ontology_manager,
            parent=self,
        )
        worker.finished_ok.connect(self._on_validation_done)
        worker.finished_error.connect(self._on_validation_error)
        worker.progress.connect(self._on_validation_progress)
        self._validation_worker = worker
        self.set_status("Running SHACL validation on staged artefacts …")
        worker.start()

    def _on_validation_progress(self, completed: int, total: int) -> None:
        """Update the status bar with per-file validation progress.

        Parameters
        ----------
        completed : int
            Number of TTL files validated so far.
        total : int
            Total TTL files in the staged directory.
        """
        self.set_status(
            f"Running SHACL validation … {completed}/{total} files"
        )

    def stop_background_work(self) -> None:
        """Block until the SHACL validation worker exits before teardown.

        Called by :meth:`CalibrationWizard._teardown_pages` on the
        post-export / post-cancel rebuild — destroying a page whose
        :class:`ValidationWorker` QThread is still running aborts the
        process.  The worker has no cooperative stop flag (a pyshacl
        pass is not interruptible), but with the partial-graph fast
        path the merged validation completes in well under a second,
        so a blocking wait is acceptable.  No-op when idle.
        """
        worker = self._validation_worker
        if worker is not None and worker.isRunning():
            worker.wait()
        self._validation_worker = None

    def _on_validation_error(self, traceback_str: str) -> None:
        """Handle an unhandled exception from :class:`ValidationWorker`.

        The worker already logged the full traceback via
        ``logger.error``; here we surface a dialog so the user knows
        the export was aborted and re-enable the button.

        Parameters
        ----------
        traceback_str : str
            Formatted traceback from the worker thread.
        """
        self._validation_worker = None
        self.show_error("Validation Crashed", traceback_str[:2000])
        if self._export_btn is not None:
            self._export_btn.setEnabled(True)

    def _on_validation_done(self, validation: dict) -> None:
        """Handle successful validation completion from :class:`ValidationWorker`.

        Mirrors the second half of the former synchronous ``_on_export``.
        Runs on the GUI thread (Qt signal delivery), so all widget
        access is safe.  Steps:

        - Render the SHACL table and status line.
        - On *any* blocking violation, pop the violations dialog and
          abort — the user-facing destination is never written on
          failure.
        - On conforming verdict: finalize the copy, emit MAT_224 CSVs
          and optional residual CSVs, then re-enable the button.

        Parameters
        ----------
        validation : dict[Path, ValidationResult]
            Per-file results from :class:`ValidationWorker`.
        """
        from ..state.calibration_writer import finalize_calibration_export

        self._validation_worker = None
        self._render_validation(validation)

        any_blocking = any(v.violations for v in validation.values())
        if any_blocking:
            self.set_status(
                "Export blocked — SHACL violations on staged artefacts. "
                "Destination not written.",
                is_error=True,
            )
            if self._export_btn is not None:
                self._export_btn.setEnabled(True)
            self._on_view_violations()
            return

        destination = self._pending_destination
        mark_active = self._pending_mark_active

        # Conforming — promote to the user-facing destination.
        try:
            self.set_status(f"Validation passed — copying to {destination} …")
            exported = finalize_calibration_export(
                self.state, destination, is_active=mark_active,
            )
        except Exception as e:
            self.show_error("Finalize Failed", str(e))
            if self._export_btn is not None:
                self._export_btn.setEnabled(True)
            return

        # Tabulated curve output is a PINN-only artefact (NN forward
        # solver, Page 10).  SimplifiedFit never caches forward
        # predictions, so skip the write + the status counter entirely.
        # JC writes a MAT_224 deliverable; ZA writes the same curves as a
        # generic tabulated surrogate (no native LS-DYNA tabulated card).
        is_simplified = self.state.method_uri == METHOD_SIMPLIFIED_FIT
        tabulated_label = self.state.model.tabulated_card or "Tabulated surrogate"
        mat224_count = 0
        if not is_simplified:
            try:
                mat224_count = self._write_mat224(exported)
            except Exception as e:
                logger.warning("%s write failed: %s", tabulated_label, e)
                self.show_warning(f"{tabulated_label} Write Failed", str(e))
                mat224_count = 0

        # Opt-in residual CSV emission — runs only after validation
        # passes and the destination tree is in place, so the gating
        # invariant (no residuals leak from a failed export) holds.
        try:
            residual_count = self._write_residual_csvs(exported)
        except Exception as e:
            logger.warning("Residual CSV write failed: %s", e)
            self.show_warning("Residual CSVs Write Failed", str(e))
            residual_count = 0

        self._populate_artefact_tree(written=True)
        verdict = (
            "OK" if all(v.conforms for v in validation.values())
            else "warnings only"
        )
        residual_suffix = (
            f", residuals: {residual_count}" if residual_count else ""
        )
        mat224_prefix = (
            "" if is_simplified else f"{tabulated_label} rates: {mat224_count}, "
        )
        self._last_export_status = (
            f"Exported to {exported} — {mat224_prefix}"
            f"SHACL: {verdict}{residual_suffix}"
        )
        self.set_status(self._last_export_status)
        if self._export_btn is not None:
            self._export_btn.setEnabled(True)

        # Claim only here: the run is finished, SHACL-validated, and fully
        # written to the user-facing destination. A run that is still
        # training, was cancelled, was merely staged, or failed SHACL never
        # reaches this point (each aborts at an earlier return), so an
        # incomplete calibration is never pushed. Fail-soft, background —
        # and the push doubles as the run-slot claim (layer 2): a rebase
        # conflict means another workstation already exported this slot,
        # and the run auto-renumbers to the next free one.
        #
        # In-place re-exports skip the claim entirely: the run already
        # owns its slot, and the claim's rebase-conflict path would
        # read the hub's own copy of this run as "slot taken" and
        # spuriously renumber it.  A plain fail-soft push carries the
        # update instead.
        try:
            is_in_place = (
                self.state.output_dir is not None
                and Path(exported).resolve()
                == Path(self.state.output_dir).resolve()
            )
        except OSError:
            is_in_place = False
        if is_in_place:
            push_saved_paths(
                self.get_main_window(),
                f"calibration: update {Path(exported).name} "
                f"(snapshot rebuild: {self._derived_stage})",
                [Path(exported), *kept_copies(Path(exported))],
            )
        else:
            self._claim_attempts = 0
            self._attempt_run_claim(Path(exported))
            # A test analysed again between training and this save, or a copy that failed.
            note = unkept_note(Path(exported))
            if note:
                self._last_export_status += f". {note}"
                self.set_status(self._last_export_status)
                self.show_warning("Test Files Not Kept", note)

        # Surface non-blocking warnings / infos after a successful
        # write so the user sees them but isn't gated on them.
        any_non_blocking = any(
            (v.warnings or v.infos) for v in validation.values()
        )
        if any_non_blocking:
            self._on_view_violations()

    # ------------------------------------------------------------------
    # Run-slot claim (multi-writer hub sync)
    # ------------------------------------------------------------------

    def _sync_manager(self) -> Any | None:
        """The main window's :class:`SyncManager`, or ``None`` when sync is off."""
        mw = self.get_main_window()
        return getattr(mw, "sync_manager", None) if mw is not None else None

    def _refresh_hub_state(self) -> None:
        """Fail-soft background pull so the auto slot sees the hub's runs.

        Layer 1 ("suggest") of the run-slot scheme — mirrors the
        specimen ID widget's local-max default, hub-informed: after
        the ff-only pull completes, the destination (and the spinner
        default, unless manually overridden) is re-derived from the
        refreshed local tree.  This narrows the collision window to
        truly simultaneous exports; the claim layer catches those.
        No-op when sync is off / unwired.  The worker thread parks on
        the main window, not this page, so a wizard teardown mid-pull
        never destroys a live thread.
        """
        mgr = self._sync_manager()
        if mgr is None:
            return
        start_background_sync(
            self.get_main_window(), mgr.pull, self._on_hub_refreshed,
        )

    def _on_hub_refreshed(self, _report: Any) -> None:
        """Re-derive the auto slot after the background pull settles.

        Runs on the GUI thread (queued signal).  The outcome doesn't
        matter — offline pull, conflict, or fast-forward all land here
        and the slot scan simply reads whatever the local tree now
        holds.
        """
        if self._destination_label is None:
            return
        self._refresh_destination()
        self._populate_artefact_tree(written=False)

    def _attempt_run_claim(self, exported: Path) -> None:
        """Claim the run slot at the hub by pushing the exported folder.

        The copies of the test files the run read go in the same commit.

        Layer 2 ("confirm") — mirrors the specimen form's
        ``_attempt_id_claim``: the push is the atomic counter.
        Accepted → slot confirmed; rebase-conflict → another
        workstation already holds the slot → auto-renumber + re-claim
        via :meth:`_renumber_and_reclaim`; unreachable → provisional
        (the run syncs on the next sync-out).  Falls back to the plain
        fail-soft push helper when no :class:`SyncManager` is wired,
        preserving the pre-claim behaviour; skips runs outside the
        synced tree (export-controlled materials, restricted root).
        """
        mw = self.get_main_window()
        mgr = getattr(mw, "sync_manager", None) if mw is not None else None
        message = f"calibration: export {exported.name}"
        paths = [exported, *kept_copies(exported)]
        if mgr is None:
            push_saved_paths(mw, message, paths)
            return
        try:
            repo = Path(mgr.repo_dir).resolve()
            if not exported.resolve().is_relative_to(repo):
                return  # restricted tree — never synced, slot stays local
        except (OSError, ValueError):
            return
        self._pending_run_claim = exported
        start_background_sync(
            mw,
            lambda: mgr.sync_out(message, paths=paths),
            self._on_run_claimed,
        )

    def _on_run_claimed(self, report: Any) -> None:
        """Map the claim :class:`SyncReport` onto status + contested handling."""
        exported = self._pending_run_claim
        self._pending_run_claim = None
        if exported is None:
            return
        if report is not None and report.ok and report.pushed:
            self.set_status(f"{self._last_export_status} — hub: slot confirmed")
            return
        if report is not None and report.conflict:
            if self.state.is_ensemble():
                # An ensemble export spans the ensemble folder plus its
                # per-seed slots — the family rename is not wired yet,
                # so surface the contest instead of half-renaming.
                logger.warning(
                    "Ensemble run slot %s contested at the hub — kept "
                    "locally; renumber manually before the next sync.",
                    exported.name,
                )
                self.set_status(
                    f"{self._last_export_status} — hub: slot "
                    f"{exported.name} already taken (ensemble renumber "
                    "is manual; run kept locally)",
                    is_error=True,
                )
                return
            self._renumber_and_reclaim(exported)
            return
        # Offline / push failed — the run is safe locally and the next
        # sync-out (exit push, later export) retries the claim.
        self.set_status(
            f"{self._last_export_status} — hub: unreachable, run saved "
            "locally (syncs later)"
        )

    def _renumber_and_reclaim(self, exported: Path) -> None:
        """Contested slot: rename to the next free sequence and re-claim.

        Auto, no prompt — unlike a specimen ID, a run sequence has no
        lab-book meaning, so the fastest correct resolution is to take
        the next free local slot (the contested folder itself is local,
        so the scan always lands past it).  Each retry that conflicts
        again bumps one further; bounded by :data:`_MAX_CLAIM_ATTEMPTS`,
        beyond which the run stays local with a warning.

        The rename engine (:func:`dynamat.sync.reconcile.
        rename_calibration_run`) rewrites the run-name token through
        every TTL URI/literal, JSON, filename, and the folder itself;
        :func:`rewrite_referrers` then sweeps every data root
        (:func:`~dynamat.sync.reconcile.referrer_roots`) as a safety net
        (a freshly exported single-seed run normally has no external
        referrers).
        """
        from dynamat.sync.reconcile import (
            referrer_roots, rename_calibration_run, rewrite_referrers,
        )
        from ..state.calibration_writer import (
            _material_slug, _next_run_sequence, _run_prefix,
        )

        if self._claim_attempts >= _MAX_CLAIM_ATTEMPTS:
            self.set_status(
                f"Run slot contested at the hub {self._claim_attempts} "
                f"times — kept locally as {exported.name}; it will "
                "sync on the next push.",
                is_error=True,
            )
            return
        self._claim_attempts += 1

        old_name = exported.name
        prefix = _run_prefix(self.state)
        slug = _material_slug(self.state.material_name)
        seq = _next_run_sequence(
            exported.parent, prefix, slug, ensemble=False,
        )
        new_name = f"{prefix}_{slug}_{seq:03d}"
        try:
            new_dir = rename_calibration_run(exported, old_name, new_name)
            referrers = rewrite_referrers(
                old_name, new_name, referrer_roots(), skip_dir=new_dir,
            )
        except Exception as e:
            logger.error(
                "Contested-slot rename failed for %s: %s",
                old_name, e, exc_info=True,
            )
            self.show_error("Run Renumber Failed", str(e))
            return
        if referrers:
            logger.info(
                "Retargeted %d referrer(s) to %s", len(referrers), new_name,
            )

        self.state.exported_file_path = new_dir
        logger.warning(
            "Run slot %s already claimed at the hub — renamed to %s, "
            "re-claiming.", old_name, new_name,
        )
        # Reflect the new identity across the page: spinner, destination
        # label, artefact tree, TTL preview, and the status base line
        # future claim outcomes append to.
        if self._run_seq_spin is not None:
            self._run_seq_spin.blockSignals(True)
            self._run_seq_spin.setValue(seq)
            self._run_seq_spin.blockSignals(False)
        if self._destination_label is not None:
            self._destination_label.setText(str(new_dir))
        self._populate_artefact_tree(written=True)
        self._populate_ttl_preview(new_dir)
        self._last_export_status = (
            f"Slot {old_name} was taken at the hub — exported as {new_name}"
        )
        self.set_status(f"{self._last_export_status} — re-claiming …")
        self._attempt_run_claim(new_dir)

    def _write_residual_csvs(self, destination: Path) -> int:
        """Emit per-test residual CSVs under ``destination`` when opted in.

        No-op when the checkbox is unchecked.  When checked:

        - Single-seed runs land under
          ``<destination>/assessment/residuals/<slug>_residual.csv``.
        - Ensemble runs land per-seed under
          ``<destination>/<seed_label>/assessment/residuals/`` so the
          on-disk layout matches what the runner produced in the
          temp area before the assessor write was gated off.

        Slug rule + column order mirror
        :meth:`ModelAssessor._write_residual_csv` byte-for-byte — the
        on-disk format is invariant whether the assessor wrote the
        CSV itself or this method did at Export time.  Reuses
        :attr:`ModelAssessor.RESIDUAL_COLS` as the single source of
        truth for the column list.

        Parameters
        ----------
        destination : Path
            User-facing destination — already populated by
            :func:`finalize_calibration_export`.  This method appends
            the per-test files into the existing tree.

        Returns
        -------
        int
            Total per-test CSVs written.  ``0`` when the checkbox is
            unchecked or no ``per_test_arrays`` are reachable.
        """
        if not (
            self._save_residuals_checkbox
            and self._save_residuals_checkbox.isChecked()
        ):
            return 0

        total = 0
        if self.state.is_ensemble():
            result = self.state.training_result
            seed_results = getattr(result, "seed_results", []) or []
            for sr in seed_results:
                arrays = (getattr(sr, "assessment", None) or {}).get(
                    "per_test_arrays", {},
                )
                if not arrays:
                    continue
                label = getattr(
                    sr, "label", f"seed_{getattr(sr, 'seed_index', 0):02d}",
                )
                dest_dir = destination / label / "assessment" / "residuals"
                total += self._dump_residuals_to(dest_dir, arrays)
        else:
            assessment = (
                self.state.assessment or self._ensemble_assessment_fallback()
            )
            arrays = (assessment or {}).get("per_test_arrays", {})
            if arrays:
                dest_dir = destination / "assessment" / "residuals"
                total += self._dump_residuals_to(dest_dir, arrays)
        return total

    @staticmethod
    def _dump_residuals_to(
        dest_dir: Path,
        arrays: dict[str, dict[str, Any]],
    ) -> int:
        """Write one per-test residual CSV per ``test_id`` in ``arrays``.

        Helper for :meth:`_write_residual_csvs`; isolated so the
        single-seed and per-seed branches share one write
        implementation.  Slug rule + column order pinned to
        :attr:`ModelAssessor.RESIDUAL_COLS`.
        """
        from dynamat.models.calibration.pinn.assessment.model_assessor import ModelAssessor
        if not arrays:
            return 0
        dest_dir.mkdir(parents=True, exist_ok=True)
        cols = ModelAssessor.RESIDUAL_COLS
        count = 0
        for test_id, bundle in arrays.items():
            slug = test_id.replace("-", "_").replace(" ", "_")
            path = dest_dir / f"{slug}_residual.csv"
            n = len(bundle["strain"])
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for i in range(n):
                    w.writerow([bundle[c][i] for c in cols])
            count += 1
        return count

    def _write_mat224(self, destination: Path) -> int:
        """Write the per-rate + combined tabulated-curve CSVs.

        The curve content (effective stress vs. plastic strain + T*, per
        rate) is the NN forward surface — model-agnostic.  The *deliverable*
        differs by model: Johnson-Cook has a native LS-DYNA tabulated card
        (``MAT_224``) so the curves land under ``mat224/``; a model with no
        tabulated card (Zerilli-Armstrong) writes the same curves under
        ``tabulated_surrogate/`` as a generic surrogate — they are **not** a
        MAT_224 instance (see :func:`calibration_writer._build_mat224_tables`,
        which suppresses the ``dyn:MAT224Table`` typing for such models).

        Returns
        -------
        int
            Number of rates written.  ``0`` when
            ``state.forward_predictions`` is empty (Page 10 wasn't
            computed).
        """
        predictions = self.state.forward_predictions or {}
        if not predictions:
            return 0
        subdir = "mat224" if self.state.model.tabulated_card else "tabulated_surrogate"
        mat224_dir = destination / subdir
        mat224_dir.mkdir(parents=True, exist_ok=True)

        # Ensemble-aggregated sweeps carry a pointwise stress IQR; the
        # column is appended only when every rate has one so a table's
        # schema is uniform.  Solver consumers ignore the extra column
        # (MAT_224 reads by position on the first three).
        has_iqr = all(
            getattr(pred, "stress_iqr", None) is not None
            for pred in predictions.values()
        )

        for rate, pred in predictions.items():
            path = mat224_dir / f"load_curve_{rate}s.csv"
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                header = [
                    "effective_plastic_strain", "effective_stress_MPa", "T_star",
                ]
                if has_iqr:
                    header.append("effective_stress_iqr_MPa")
                w.writerow(header)
                for k, (eps, sig, ts) in enumerate(
                    zip(pred.strain, pred.stress, pred.T_star)
                ):
                    row = [eps, sig, ts]
                    if has_iqr:
                        row.append(pred.stress_iqr[k])
                    w.writerow(row)

        path = mat224_dir / "mat224_table1.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            header = [
                "strain_rate", "effective_plastic_strain",
                "effective_stress_MPa", "T_star",
            ]
            if has_iqr:
                header.append("effective_stress_iqr_MPa")
            w.writerow(header)
            for rate, pred in predictions.items():
                for k, (eps, sig, ts) in enumerate(
                    zip(pred.strain, pred.stress, pred.T_star)
                ):
                    row = [rate, eps, sig, ts]
                    if has_iqr:
                        row.append(pred.stress_iqr[k])
                    w.writerow(row)
        return len(predictions)

    # ------------------------------------------------------------------
    # SHACL validation
    # ------------------------------------------------------------------

    def _run_shacl_validation(self, destination: Path) -> dict[Path, Any]:
        """Validate every ``*.ttl`` under ``destination``.

        Thin delegate since 2026-08-10 — the per-file-with-closure
        algorithm moved to the state layer so the seed campaign's
        unattended export runs the identical gate.

        See Also
        --------
        dynamat.gui.widgets.analysis.strength_model_calibration.state._export_validation.validate_export_tree
        """
        return validate_export_tree(destination, self.ontology_manager)

    def _render_validation(self, results: dict[Path, Any]) -> None:
        """Populate the SHACL table + status line from per-file results.

        Also caches ``results`` on the page so the View Violations
        button can re-pop the dialog without re-running validation,
        and toggles the button enabled when at least one issue
        exists.
        """
        if self._shacl_table is None or self._validation_status is None:
            return

        self._last_validation = results
        all_issues: list[tuple[Path, Any]] = []
        n_violations = n_warnings = n_infos = 0
        for path, result in results.items():
            for issue in result.violations:
                all_issues.append((path, issue))
                n_violations += 1
            for issue in result.warnings:
                all_issues.append((path, issue))
                n_warnings += 1
            for issue in result.infos:
                all_issues.append((path, issue))
                n_infos += 1
        if self._view_violations_btn is not None:
            self._view_violations_btn.setEnabled(bool(all_issues))

        if not results:
            self._validation_status.setText("No TTL files emitted — nothing to validate.")
            self._validation_status.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )
        elif n_violations == 0 and n_warnings == 0:
            self._validation_status.setText(
                f"{len(results)} TTL file(s) validated — conforms."
            )
            self._validation_status.setStyleSheet(
                "color: #2e7d32; font-weight: bold; padding: 4px;"
            )
        else:
            self._validation_status.setText(
                f"{len(results)} TTL file(s) validated — "
                f"{n_violations} violation(s), "
                f"{n_warnings} warning(s), "
                f"{n_infos} info(s)."
            )
            color = "#c62828" if n_violations else "#ef6c00"
            self._validation_status.setStyleSheet(
                f"color: {color}; font-weight: bold; padding: 4px;"
            )

        self._shacl_table.setSortingEnabled(False)
        self._shacl_table.setRowCount(0)
        for path, issue in all_issues:
            row = self._shacl_table.rowCount()
            self._shacl_table.insertRow(row)
            sev = issue.severity.value if hasattr(issue.severity, "value") else str(issue.severity)
            self._shacl_table.setItem(row, 0, QTableWidgetItem(sev))
            self._shacl_table.setItem(row, 1, QTableWidgetItem(path.name))
            focus = issue.focus_node or ""
            if issue.result_path:
                focus = f"{focus}\n{issue.result_path}".strip()
            self._shacl_table.setItem(row, 2, QTableWidgetItem(focus))
            self._shacl_table.setItem(row, 3, QTableWidgetItem(issue.message or ""))
        self._shacl_table.resizeColumnsToContents()
        self._shacl_table.setSortingEnabled(True)

    def _reset_validation_view(self) -> None:
        """Clear the SHACL pane back to its pre-export state."""
        if self._shacl_table is not None:
            self._shacl_table.setRowCount(0)
        if self._validation_status is not None:
            self._validation_status.setText("Not yet exported.")
            self._validation_status.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )
        self._last_validation = None
        if self._view_violations_btn is not None:
            self._view_violations_btn.setEnabled(False)

    def _on_view_violations(self) -> None:
        """Pop the :class:`ValidationResultsDialog` with the cached results.

        Per-file results are merged into one :class:`ValidationResult`
        with the source file name prefixed into each message so the
        copied text retains "which TTL" context that the per-file
        focus URIs alone don't make obvious.  The dialog matches the
        idiom used by the specimen form and SHPB export — same
        widget, so users see the same UI everywhere SHACL surfaces.
        """
        if not self._last_validation:
            return
        from dynamat.ontology import ValidationIssue, ValidationResult
        from dynamat.gui.widgets.validation_results_dialog import (
            ValidationResultsDialog,
        )

        merged_violations: list[ValidationIssue] = []
        merged_warnings: list[ValidationIssue] = []
        merged_infos: list[ValidationIssue] = []
        conforms = True
        for path, result in self._last_validation.items():
            prefix = f"[{path.name}] "
            if not result.conforms:
                conforms = False
            for issue in result.violations:
                merged_violations.append(self._prefix_issue(issue, prefix))
            for issue in result.warnings:
                merged_warnings.append(self._prefix_issue(issue, prefix))
            for issue in result.infos:
                merged_infos.append(self._prefix_issue(issue, prefix))

        merged = ValidationResult(
            conforms=conforms,
            violations=merged_violations,
            warnings=merged_warnings,
            infos=merged_infos,
        )
        dialog = ValidationResultsDialog(merged, parent=self)
        dialog.exec()

    @staticmethod
    def _prefix_issue(issue: Any, prefix: str) -> Any:
        """Return a copy of ``issue`` with ``prefix`` prepended to its message."""
        from dynamat.ontology import ValidationIssue
        return ValidationIssue(
            severity=issue.severity,
            message=f"{prefix}{issue.message or ''}",
            focus_node=issue.focus_node,
            result_path=issue.result_path,
            value=issue.value,
            source_shape=issue.source_shape,
        )

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def nextId(self) -> int:
        """Always the wizard's final page (shows Finish, never Next).

        Export is no longer the highest-numbered page — the SimplifiedFit
        evaluation pages (PAGE_FIT_SUMMARY / _ASSESSMENT) are registered
        after it — so the default ``nextId`` would fall through into them.
        Returning -1 pins Export as the terminus of every flow.
        """
        return -1

    def validatePage(self) -> bool:
        """Confirm before Finish discards a trained-but-unexported run.

        Finish is not a save — the wizard's ``finished`` handler resets
        the state and rebuilds every page, so pressing it here without
        having pressed Export first loses the run (its artefacts sit in
        a temp directory whose only handle is ``state.output_dir``).
        Returning ``False`` keeps the user on this page.

        Exporting is still optional: the prompt's "Discard Run" branch
        returns ``True``, and a run already exported (or one loaded
        read-only from disk) never prompts at all.
        """
        wizard = self.wizard()
        if wizard is not None and hasattr(wizard, "confirm_discard_unexported"):
            return wizard.confirm_discard_unexported()
        return True

    def _clear_display(self) -> None:
        """Reset every widget back to its pre-export shape."""
        if self._param_table is not None:
            for row in range(self._param_table.rowCount()):
                for col in (1, 2):
                    self._param_table.setItem(row, col, QTableWidgetItem("—"))
        for label in self._summary_labels.values():
            label.setText("—")
        for label in self._applicability_labels.values():
            label.setText("—")
        if self._material_label is not None:
            self._material_label.setText("—")
        if self._method_label is not None:
            self._method_label.setText("—")
        if self._ensemble_label is not None:
            self._ensemble_label.setText("—")
        if self._destination_label is not None:
            self._destination_label.setText("—")
            self._destination_label.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )
        if self._renumber_btn is not None:
            self._renumber_btn.setVisible(False)
            self._renumber_btn.setEnabled(False)
            self._renumber_btn.setText("Renumber Run")
        if self._artefact_tree is not None:
            self._artefact_tree.clear()
        self._reset_validation_view()


# Silence the F401 by re-exporting via __all__ for static checkers.
__all__ = [
    "ExportPage",
    "ValidationSeverity",
    "_build_type_index",
    "_augment_with_cross_refs",
]
