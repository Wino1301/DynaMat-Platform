"""Page 0 launcher for the Strength-Model Calibration Wizard.

Role
----
First page in the wizard.  Lets the user pick between four workflows
for working with calibration runs:

- **New** — start a fresh calibration; clears state and advances to
  :data:`PAGE_DQV_SETUP`.
- **Load (Read-Only)** — reopen a past run in view-only mode;
  reconstructs :class:`CalibrationState` from the on-disk folder via
  :meth:`CalibrationState.from_run_folder`, calls
  :meth:`BaseWizardPage.set_view_mode` on every page, and advances to
  :data:`PAGE_EVALUATION`.
- **Fork** — derive a new calibration from a past run.  Pre-populates
  Pages 1-3 with the selected run's config; the export writer emits
  ``prov:wasDerivedFrom`` linking the new card to the parent.  All
  pages stay editable.
- **Continue Training** — warm-start a new training session from the
  selected run's final checkpoint.  Pages 1+2 locked, Page 3 partially
  locked (only ``max_epochs`` + curriculum knobs editable); the export
  writer emits ``prov:wasInformedBy`` linking the new activity to the
  parent.

Alongside them sits **Set Active / Clear Active**, the post-run
promotion.  The Export page's "Mark as active" checkbox only fires at
write time, so a run exported unmarked had no way back to
``dyn:isActive true`` — and that flag is the sole input to the FEA deck
builder's card selection
(:func:`dynamat.mechanical.shpb.sim.resolve_material_card_spec`).  This
page is deliberately the only place the flag moves: promotion is a
user decision about which calibration is authoritative, not something
the FEA runner should infer from a list of discovered cards.

**Delete** and **Merge into Ensemble** are the two actions that read the
whole multi-row selection rather than the cursor row; every other
action is single-run.  Delete's referential-integrity rule — an
ensemble's ``prov:hadMember`` blocks its member cards — carries one
concession to the multi-row case: a member is released when the
ensemble holding it is in the same delete set, since nothing is left
pointing at it afterwards.  See :meth:`_prov_blocked_runs`.

The page hosts :class:`CalibrationBrowsePanel` (Agent E's Wave 2
widget) for the run picker and uses an injected
``query_fn: Callable[[str], list[CalibrationRunSummary]]`` so the
production query implementation (the user's
``CalibrationBrowseQueries`` module) plugs in at construction.  Until
that lands the wizard defaults to an empty-list stub — the panel
shows the "No runs found for this material" placeholder for every
material, and only the New action is meaningful.

Ontology Terms
--------------
- :class:`dyn:Material` — populates the material combo via
  ``ontology_manager.domain_queries.get_instances_of_class``.
- ``dyn:isActive`` — moved on the selected run's parameter card by the
  Set / Clear Active action, via
  :func:`..state.calibration_writer.set_run_active`.  One active card
  per material; promoting demotes every other card under the material.
- ``prov:wasDerivedFrom`` — emitted by the Export writer on the new
  parameter card when ``state.workflow_mode == "fork"`` or
  ``"continue"`` (Wave 3.5 / 3.6).
- ``prov:wasInformedBy`` — emitted on the new activity when
  ``state.workflow_mode == "continue"`` (Wave 3.6).

Related Modules
---------------
- :mod:`..widgets.calibration_browse_panel` — the embedded table +
  detail panel.
- :mod:`..state.calibration_state` — :meth:`from_run_folder` rebuilds
  state for Load / Fork / Continue.
- :mod:`...base.base_wizard_page` — :meth:`set_view_mode` is the
  per-page read-only primitive Load uses.

Public API
----------
- :class:`CalibrationLauncherPage`
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from .....sync_ui import push_saved_paths
from ....base.base_wizard_page import BaseWizardPage
from ..constants import (
    MATERIAL_URI,
    PAGE_DQV_SETUP, PAGE_EVALUATION, PAGE_TRAINING_CONFIG,
    view_target_page,
)
from ..state.calibration_state import CalibrationState
from ..state.ensemble_merge import MIN_MEMBERS
from ..widgets.calibration_browse_panel import (
    CalibrationBrowsePanel,
    CalibrationRunSummary,
)

if TYPE_CHECKING:
    from ......ontology import OntologyManager
    from ......ontology.qudt import QUDTManager

logger = logging.getLogger(__name__)

# Two faces of the one promote/demote button.  Kept as constants so the
# label the tests assert on and the label the button renders cannot drift.
_SET_ACTIVE_LABEL = "Set Active"
_CLEAR_ACTIVE_LABEL = "Clear Active"

# Re-exported from the merge engine so the button's enable rule and the
# contract's own check cannot disagree about what counts as an ensemble.
_MIN_MERGE_MEMBERS = MIN_MEMBERS

# Delete-button label for a one-row selection.  The multi-row face is
# built from the count ("Delete 4 Runs") so the button itself says how
# much is about to go before the user commits to the dialog.
_DELETE_LABEL = "Delete Run"

# Above this many runs the confirm dialog stops naming each one and
# reports the overflow as a count: a forty-row list turns the dialog
# into something that scrolls off-screen and stops being read.
_DELETE_LIST_LIMIT = 12


def _empty_query_fn(material_uri: str) -> list[CalibrationRunSummary]:
    """Default ``query_fn`` returning no runs for any material.

    Placeholder until ``CalibrationBrowseQueries.list_runs_for_material``
    is wired in.  Keeps the launcher operational (the New action
    works regardless) but Load / Fork / Continue Training have nothing
    to act on.
    """
    return []


def _format_run_list(runs: list[CalibrationRunSummary]) -> str:
    """Bulleted run names for a confirm dialog, truncated past the limit.

    Parameters
    ----------
    runs : list of CalibrationRunSummary
        Runs to name, in selection order.

    Returns
    -------
    str
        One ``  • name`` line per run up to :data:`_DELETE_LIST_LIMIT`,
        then a single ``… and N more`` line so the dialog stays a
        readable height regardless of how much was selected.
    """
    shown = runs[:_DELETE_LIST_LIMIT]
    lines = [f"  • {s.run_name}" for s in shown]
    remaining = len(runs) - len(shown)
    if remaining:
        lines.append(f"  … and {remaining} more")
    return "\n".join(lines)


class CalibrationLauncherPage(BaseWizardPage):
    """Wizard page 0 — workflow picker for new vs. existing runs.

    Parameters
    ----------
    state : CalibrationState
        Wizard-shared state.
    ontology_manager : OntologyManager
        Active ontology manager; used to populate the material combo.
    qudt_manager : QUDTManager or None, optional
        Forwarded to :class:`BaseWizardPage`; not used by the launcher
        itself.
    query_fn : Callable[[str], list[CalibrationRunSummary]] or None
        Run-summary fetcher consumed by
        :class:`CalibrationBrowsePanel`.  When ``None``, defaults to
        :func:`_empty_query_fn` (the launcher renders but every
        material shows no past runs).
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    _material_combo : QComboBox
        Top-row material picker; selection drives a
        :meth:`CalibrationBrowsePanel.set_material` call.
    _browse_panel : CalibrationBrowsePanel
        The embedded table + detail panel.
    _selected_summary : CalibrationRunSummary or None
        Latest row selection; mirrors the panel's ``run_selected``
        signal.  ``None`` when no row is selected (the initial state
        and after a material change).
    """

    def __init__(
        self,
        state: "CalibrationState",
        ontology_manager: "OntologyManager",
        qudt_manager: "QUDTManager | None" = None,
        query_fn: Callable[[str], list[CalibrationRunSummary]] | None = None,
        parent=None,
    ):
        super().__init__(state, ontology_manager, qudt_manager, parent)
        self.setTitle("Model Browser")
        self.setSubTitle(
            "Start a new calibration or pick an existing run to load, "
            "fork, or continue training."
        )
        self._query_fn = query_fn or _empty_query_fn
        self._materials: list[dict] = []
        self._selected_summary: CalibrationRunSummary | None = None
        self._material_combo: QComboBox | None = None
        self._browse_panel: CalibrationBrowsePanel | None = None
        self._btn_new: QPushButton | None = None
        self._btn_load: QPushButton | None = None
        self._btn_fork: QPushButton | None = None
        self._btn_continue: QPushButton | None = None
        self._btn_merge: QPushButton | None = None
        self._btn_active: QPushButton | None = None
        self._btn_delete: QPushButton | None = None
        # Target page for the next ``wizard().next()`` call.  Action
        # handlers set this before navigating so the launcher's
        # ``nextId()`` override sends the user to the right page
        # (DQV Setup for New / Fork, Evaluation for Load, Training
        # Config for Continue).
        self._next_target_id: int = PAGE_DQV_SETUP

    def _setup_ui(self) -> None:
        layout = self._create_base_layout()

        material_row = QHBoxLayout()
        material_row.addWidget(QLabel("Material:"))
        self._material_combo = QComboBox()
        self._material_combo.currentIndexChanged.connect(self._on_material_changed)
        material_row.addWidget(self._material_combo, stretch=1)
        layout.addLayout(material_row)

        self._browse_panel = CalibrationBrowsePanel(self._query_fn, self)
        self._browse_panel.run_selected.connect(self._on_run_selected)
        self._browse_panel.selection_changed.connect(self._update_action_buttons)
        layout.addWidget(self._browse_panel, stretch=1)

        actions_row = QHBoxLayout()
        actions_row.addStretch()

        self._btn_new = QPushButton("New Calibration")
        self._btn_new.clicked.connect(self._on_new_clicked)
        actions_row.addWidget(self._btn_new)

        self._btn_load = QPushButton("Load (Read-Only)")
        self._btn_load.clicked.connect(self._on_load_clicked)
        actions_row.addWidget(self._btn_load)

        self._btn_fork = QPushButton("Fork")
        self._btn_fork.clicked.connect(self._on_fork_clicked)
        actions_row.addWidget(self._btn_fork)

        self._btn_continue = QPushButton("Continue Training")
        self._btn_continue.clicked.connect(self._on_continue_clicked)
        actions_row.addWidget(self._btn_continue)

        self._btn_merge = QPushButton("Merge into Ensemble")
        self._btn_merge.setToolTip(
            "Combine the selected runs into a new ensemble: their median "
            "becomes the consensus parameter card, with prov:hadMember "
            "links back to each member. Select 3 or more runs (Ctrl-click). "
            "Members must be comparable — same material, model, method, "
            "bounds, and dataset."
        )
        self._btn_merge.clicked.connect(self._on_merge_clicked)
        actions_row.addWidget(self._btn_merge)

        self._btn_active = QPushButton(_SET_ACTIVE_LABEL)
        self._btn_active.clicked.connect(self._on_active_clicked)
        actions_row.addWidget(self._btn_active)

        self._btn_delete = QPushButton(_DELETE_LABEL)
        self._btn_delete.setToolTip(
            "Permanently delete every selected run's folder (TTLs, "
            "checkpoints, logs). Ctrl / Shift-click to delete several at "
            "once. A single-seed run referenced by an ensemble is blocked "
            "unless that ensemble is deleted in the same selection."
        )
        self._btn_delete.clicked.connect(self._on_delete_clicked)
        actions_row.addWidget(self._btn_delete)

        layout.addLayout(actions_row)

        self._add_status_area()
        self._update_action_buttons()

    def initializePage(self) -> None:
        """Populate materials once and restore downstream page editability.

        The restore matters when the user navigated Back out of a
        Load-mode browsing session, which had locked those pages.

        See Also
        --------
        PyQt6.QtWidgets.QWizardPage.initializePage : Base behaviour.
        """
        super().initializePage()
        if not self._materials:
            self._populate_materials()
        # Restore full editability on every downstream page in case
        # the user navigated Back from a Load-mode browsing session.
        wizard = self.wizard()
        if wizard is not None and hasattr(wizard, '_apply_view_mode_all_pages'):
            wizard._apply_view_mode_all_pages(False)

    def nextId(self) -> int:
        """Return the page id the action buttons selected.

        See Also
        --------
        PyQt6.QtWidgets.QWizardPage.nextId : Base behaviour.
        """
        return self._next_target_id

    def refresh_runs(self) -> None:
        """Re-query the browse panel for the currently selected material.

        The run table is only as fresh as the last ``set_material``
        call, and that only fired on material-combo *changes* — after
        the post-export ``wizard.restart()`` the combo keeps its
        selection, so a run exported moments earlier never appeared
        until the app was restarted (2026-08-03).  The wizard now
        calls this from its ``currentIdChanged`` hook on every
        navigation into this page (restart, first show, and Back —
        the last of which never triggers ``initializePage``).

        No-op until ``_setup_ui`` has built the widgets, or while no
        material is selected.  The stale ``_selected_summary`` is
        dropped before the re-query; ``set_material`` then auto-
        selects row 0 of the fresh cohort (when non-empty), which
        re-establishes a *freshly queried* selection via
        ``run_selected``.  Cost is one disk walk of the selected
        material's run folders — the same work a combo change does.
        """
        self._selected_summary = None
        material_uri = (
            self._material_combo.currentData() if self._material_combo else None
        )
        if material_uri and self._browse_panel is not None:
            self._browse_panel.set_material(material_uri)
        self._update_action_buttons()

    def _populate_materials(self) -> None:
        try:
            instances = self.ontology_manager.domain_queries.get_instances_of_class(
                MATERIAL_URI, include_subclasses=True,
            )
            self._materials = instances
            self._material_combo.blockSignals(True)
            self._material_combo.clear()
            self._material_combo.addItem("— Select Material —", None)
            for inst in instances:
                label = (
                    inst.get("label") or inst.get("name")
                    or inst["uri"].split("#")[-1]
                )
                self._material_combo.addItem(label, inst["uri"])
            self._material_combo.blockSignals(False)
        except Exception as e:
            logger.error("Failed to load materials: %s", e)
            self.set_status(f"Error loading materials: {e}", is_error=True)

    def _on_material_changed(self, _index: int) -> None:
        material_uri = self._material_combo.currentData()
        self._selected_summary = None
        if material_uri:
            self._browse_panel.set_material(material_uri)
        self._update_action_buttons()

    def _on_run_selected(self, summary: CalibrationRunSummary) -> None:
        self._selected_summary = summary
        self._update_action_buttons()

    def _update_action_buttons(self) -> None:
        has_selection = self._selected_summary is not None
        picked = self._selected_runs()
        if self._btn_new is not None:
            self._btn_new.setEnabled(True)
        if self._btn_load is not None:
            self._btn_load.setEnabled(has_selection)
        if self._btn_fork is not None:
            self._btn_fork.setEnabled(has_selection)
        if self._btn_continue is not None:
            self._btn_continue.setEnabled(has_selection)
        if self._btn_delete is not None:
            # Delete is the second multi-selection action: it acts on
            # the whole selection, not on the cursor row, so the label
            # carries the count to keep the two visibly distinct from
            # the single-run actions beside it.
            n_doomed = len(picked)
            self._btn_delete.setEnabled(n_doomed > 0)
            self._btn_delete.setText(
                _DELETE_LABEL if n_doomed <= 1 else f"Delete {n_doomed} Runs"
            )
        if self._btn_merge is not None:
            # Merge needs at least MIN_MEMBERS single-seed runs, and an
            # ensemble can never be a member of another ensemble.
            mergeable_count = sum(1 for s in picked if not s.is_ensemble)
            self._btn_merge.setEnabled(mergeable_count >= _MIN_MERGE_MEMBERS)
        if self._btn_active is not None:
            # Label follows the selection: a run that is already the
            # active card can only be cleared, any other can only be
            # promoted.  One button, never an ambiguous "toggle".
            summary = self._selected_summary
            clearing = summary is not None and summary.is_active
            self._btn_active.setEnabled(has_selection)
            self._btn_active.setText(
                _CLEAR_ACTIVE_LABEL if clearing else _SET_ACTIVE_LABEL
            )
            self._btn_active.setToolTip(
                "Clear dyn:isActive on this run, leaving the material with "
                "no active card. The FEA Batch Runner then blocks every "
                "specimen of this material until one is promoted."
                if clearing else
                "Make this run the material's active calibration card — the "
                "one the FEA Batch Runner pulls into its deck. Every other "
                "card under this material is demoted (one active card per "
                "material)."
            )

    # Action handlers --------------------------------------------------

    def _on_new_clicked(self) -> None:
        """Start a fresh calibration with blank state.

        Replaces the shared :class:`CalibrationState` with a default
        instance, propagates it to every page, restores full
        editability, and advances to :data:`PAGE_DQV_SETUP`.
        """
        wizard = self.wizard()
        if wizard is None:
            logger.warning("CalibrationLauncherPage.New: no parent wizard")
            return
        wizard.state = CalibrationState()
        self.state = wizard.state
        wizard._propagate_state_to_pages()
        wizard._apply_view_mode_all_pages(False)
        self._next_target_id = PAGE_DQV_SETUP
        self.set_status("Starting new calibration…")
        logger.info("CalibrationLauncherPage: New → PAGE_DQV_SETUP")
        wizard.next()

    def _on_load_clicked(self) -> None:
        """Reopen the selected run in view-only mode.

        Calls :meth:`CalibrationState.from_run_folder`, propagates the
        rebuilt state, locks every downstream page via
        :meth:`BaseWizardPage.set_view_mode`, and advances to
        :data:`PAGE_EVALUATION`.
        """
        if self._selected_summary is None:
            return
        wizard = self.wizard()
        if wizard is None:
            return
        try:
            wizard.state = CalibrationState.from_run_folder(
                self._selected_summary.run_dir, self.ontology_manager,
            )
        except Exception as e:
            logger.error("Load failed for %s: %s", self._selected_summary.run_dir, e)
            self.show_error(
                "Load failed",
                f"Could not load run: {e}",
                details=str(self._selected_summary.run_dir),
            )
            return
        self.state = wizard.state
        wizard._propagate_state_to_pages()
        wizard._apply_view_mode_all_pages(True)
        # SimplifiedFit runs open on their own summary page; PINN runs on
        # PAGE_EVALUATION (the PINN evaluation page has no closed-form-fit
        # content).
        self._next_target_id = view_target_page(wizard.state.method_uri)
        self.set_status(
            f"Loaded {self._selected_summary.run_name} (read-only)",
        )
        logger.info(
            "CalibrationLauncherPage: Load %s → page %d (view mode)",
            self._selected_summary.run_dir, self._next_target_id,
        )
        wizard.next()
        wizard._show_input_check()

    def _on_fork_clicked(self) -> None:
        """Derive a new calibration from the selected run.

        Loads the parent's state via
        :meth:`CalibrationState.from_run_folder` to pre-populate Pages
        1-3 (material + DQV gates + calibration config +
        hyperparameters), clears the past run's training outputs so
        the new session re-trains from scratch, records the parent's
        card URI for the eventual ``prov:wasDerivedFrom`` triple on
        the new card (emitted by the Export writer), and advances to
        :data:`PAGE_DQV_SETUP` in editable mode.
        """
        if self._selected_summary is None:
            return
        wizard = self.wizard()
        if wizard is None:
            return
        try:
            new_state = CalibrationState.from_run_folder(
                self._selected_summary.run_dir, self.ontology_manager,
            )
        except Exception as e:
            logger.error("Fork failed for %s: %s", self._selected_summary.run_dir, e)
            self.show_error(
                "Fork failed",
                f"Could not load parent run: {e}",
                details=str(self._selected_summary.run_dir),
            )
            return
        # Clear the parent's training outputs — Fork pre-populates
        # config only.  Pages 4-11 will re-render once the user
        # re-trains on Page 3.
        new_state.training_result = None
        new_state.assessment = None
        new_state.uncertainty = None
        new_state.forward_predictions = None
        new_state.ensemble_assessment = None
        new_state.output_dir = None
        new_state.exported_file_path = None
        new_state.selected_model_id = None
        new_state.workflow_mode = "fork"
        new_state.parent_card_uri = self._selected_summary.card_uri
        new_state.parent_card_digest = self._selected_summary.card_digest or None
        new_state.parent_activity_uri = self._selected_summary.activity_uri
        wizard.state = new_state
        self.state = wizard.state
        wizard._propagate_state_to_pages()
        wizard._apply_view_mode_all_pages(False)
        self._next_target_id = PAGE_DQV_SETUP
        self.set_status(
            f"Forking from {self._selected_summary.run_name}…",
        )
        logger.info(
            "CalibrationLauncherPage: Fork %s (parent_card=%s) → PAGE_DQV_SETUP",
            self._selected_summary.run_dir,
            self._selected_summary.card_uri,
        )
        wizard.next()

    def _on_continue_clicked(self) -> None:
        """Warm-start a new training session from the selected run's checkpoint.

        Loads the parent's state via
        :meth:`CalibrationState.from_run_folder` to pre-populate
        Pages 1-3, records the parent's card + activity URIs for the
        eventual ``prov:wasDerivedFrom`` + ``prov:wasInformedBy``
        triples (emitted by the Export writer), and resolves the
        parent's ``checkpoint_final.pt`` so
        :meth:`TrainingWorker._run_continued` can warm-start via
        :meth:`PINNTrainer.from_checkpoint`.

        Locks Pages 1-2 in view mode (the parent's material + DQV
        gates + calibration config + dataset selection must not
        change for warm-start to be meaningful).  Page 3 stays
        editable so the user can bump ``max_epochs`` — the wizard
        relies on the user not editing other hyperparameters since
        :meth:`PINNTrainer.from_checkpoint` reloads the
        :class:`TrainingConfig` from the checkpoint regardless of
        what the form holds.  A banner on Page 3 explains the
        contract.

        Continue is single-seed only by design — ensemble continue
        would require per-seed checkpoint paths and an ensemble-shaped
        from_checkpoint factory.  Selecting an ensemble row falls
        back to the per-seed median seed's checkpoint (the same
        seed the Pages 4-11 default to via
        :meth:`CalibrationState.active_seed_index`).
        """
        if self._selected_summary is None:
            return
        wizard = self.wizard()
        if wizard is None:
            return
        try:
            new_state = CalibrationState.from_run_folder(
                self._selected_summary.run_dir, self.ontology_manager,
            )
        except Exception as e:
            logger.error(
                "Continue Training failed for %s: %s",
                self._selected_summary.run_dir, e,
            )
            self.show_error(
                "Continue Training failed",
                f"Could not load parent run: {e}",
                details=str(self._selected_summary.run_dir),
            )
            return
        checkpoint_path = self._resolve_parent_checkpoint(
            self._selected_summary,
        )
        if checkpoint_path is None:
            self.show_error(
                "Continue Training failed",
                "Parent run has no checkpoint_final.pt; warm-start needs "
                "the trainer's final checkpoint to resume.",
                details=str(self._selected_summary.run_dir),
            )
            return
        new_state.workflow_mode = "continue"
        new_state.parent_card_uri = self._selected_summary.card_uri
        new_state.parent_card_digest = self._selected_summary.card_digest or None
        new_state.parent_activity_uri = self._selected_summary.activity_uri
        new_state.parent_checkpoint_path = checkpoint_path
        wizard.state = new_state
        self.state = wizard.state
        wizard._propagate_state_to_pages()
        # Lock every downstream page first…
        wizard._apply_view_mode_all_pages(True)
        # …then re-unlock Page 3 so the user can bump max_epochs.
        # The training page itself shows a banner explaining which
        # fields are safe to edit (max_epochs / curriculum knobs).
        training_page = getattr(wizard, "training_page", None)
        if training_page is not None and hasattr(training_page, "set_view_mode"):
            training_page.set_view_mode(False)
        self._next_target_id = PAGE_TRAINING_CONFIG
        self.set_status(
            f"Continuing training from {self._selected_summary.run_name}…",
        )
        logger.info(
            "CalibrationLauncherPage: Continue %s (parent_card=%s, "
            "parent_activity=%s, checkpoint=%s) → PAGE_TRAINING_CONFIG",
            self._selected_summary.run_dir,
            self._selected_summary.card_uri,
            self._selected_summary.activity_uri,
            checkpoint_path,
        )
        wizard.next()

    def _selected_runs(self) -> list[CalibrationRunSummary]:
        """Every selected run, or the single tracked selection.

        The panel owns the multi-row selection; ``_selected_summary``
        only ever holds the row the cursor last landed on.  Falls back
        to that when the panel isn't built yet (tests drive the page
        without showing it).

        Read by both multi-row actions — :meth:`_on_merge_clicked` and
        :meth:`_on_delete_clicked` — and by
        :meth:`_update_action_buttons` for their enable rules.
        """
        if self._browse_panel is not None:
            picked = self._browse_panel.selected_summaries()
            if picked:
                return picked
        return [self._selected_summary] if self._selected_summary else []

    def _on_merge_clicked(self) -> None:
        """Merge the selected runs into a new ensemble.

        The mergeability contract is checked first and blocks by
        default.  A failure that is *purely* about comparability
        (method, bounds, dataset selection, snapshot stage) is offered
        as an explicit override, because a knowing user may have a
        reason; a structural failure (fewer than three runs, mixed
        materials or models, a repeated network — same seed *and* same
        constitutive-init mode) is refused outright, since no override
        makes that median mean anything.

        Runs synchronously under a wait cursor.  The cost is dominated
        by loading one checkpoint per member; moving it onto a worker
        is deferred until a merge is slow enough to be worth the
        thread — the trigger is a member count where the freeze is
        noticeable (roughly 8+).
        """
        from ..state.ensemble_merge import (
            MergeBlocked, check_mergeable, merge_runs_into_ensemble,
        )

        runs = [s for s in self._selected_runs() if not s.is_ensemble]
        if len(runs) < _MIN_MERGE_MEMBERS:
            return

        run_dirs = [Path(s.run_dir) for s in runs]
        verdict = check_mergeable(run_dirs)
        allow_mismatch = False
        if not verdict.ok:
            # Overridable only when relaxing the comparability checks
            # would clear every blocker.
            relaxed = check_mergeable(run_dirs, allow_mismatch=True)
            if not relaxed.ok:
                self.show_error(
                    "Cannot Merge These Runs",
                    "These runs cannot form an ensemble:\n\n"
                    + "\n".join(f"  • {b}" for b in relaxed.blockers),
                )
                return
            reply = QMessageBox.question(
                self, "Merge Runs That Do Not Match?",
                "These runs were not calibrated comparably:\n\n"
                + "\n".join(f"  • {b}" for b in verdict.blockers)
                + "\n\nA median across runs trained differently is not a "
                  "consensus. Merge anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            allow_mismatch = True

        wizard = self.wizard()
        created_by = (
            wizard.get_current_user()
            if wizard is not None and hasattr(wizard, "get_current_user")
            else None
        )
        # The merged ensemble's activity and card record their creator
        # (the writers require one; review finding H8).
        if not created_by:
            self.show_warning(
                "No User Selected",
                "Select a user in the action panel before building an "
                "ensemble - the ensemble activity and card record the "
                "user who created them.",
            )
            return

        from PyQt6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            destination, _merged = merge_runs_into_ensemble(
                run_dirs, self.ontology_manager,
                allow_mismatch=allow_mismatch, created_by=created_by,
            )
        except MergeBlocked as exc:
            self.show_error(
                "Cannot Merge These Runs", "\n".join(exc.verdict.blockers),
            )
            return
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            logger.error("Ensemble merge failed: %s", exc, exc_info=True)
            self.show_error("Merge failed", str(exc))
            return
        finally:
            QApplication.restoreOverrideCursor()

        self.ontology_manager.bump_disk_reload_count()
        self.refresh_runs()
        self.set_status(
            f"Merged {len(run_dirs)} runs into {destination.name} "
            f"(not active — promote it with Set Active)"
        )
        logger.info(
            "CalibrationLauncherPage: merged %s into %s",
            [s.run_name for s in runs], destination,
        )

    def _on_active_clicked(self) -> None:
        """Promote the selected run to the material's active card, or clear it.

        Promotion is guarded on deck-readiness: a card missing any
        parameter its FEA builder requires is refused here rather than
        left to surface later as "no usable active calibration card" in
        the batch runner, with a ● glyph sitting next to it in this very
        table.  :func:`dynamat.mechanical.shpb.sim.deck_binding` owns
        that requirement for both sides.

        Clearing is unguarded — a material with no active card is a
        legitimate "none of these are trustworthy yet" state.
        """
        summary = self._selected_summary
        if summary is None:
            return

        from ..state.calibration_writer import set_run_active

        promote = not summary.is_active
        if promote and not self._check_deck_ready(summary):
            return

        reply = QMessageBox.question(
            self,
            "Confirm Active Card" if promote else "Confirm Clear Active Card",
            (
                f"Make {summary.run_name} the active calibration card for "
                f"this material?\n\n"
                "The FEA Batch Runner will pull this run's parameters into "
                "every deck it assembles for this material. Any other "
                "active card under this material is demoted."
                if promote else
                f"Clear the active flag on {summary.run_name}?\n\n"
                "This material will have no active calibration card, and "
                "the FEA Batch Runner will block every specimen that uses "
                "it until one is promoted."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes if promote
            else QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            demoted = set_run_active(summary.run_dir, active=promote)
        except (OSError, ValueError) as exc:
            # FileNotFoundError is an OSError — a run folder with no
            # parameter card lands here too.
            logger.error(
                "Failed to set dyn:isActive on %s: %s",
                summary.run_dir, exc, exc_info=True,
            )
            self.show_error(
                "Could not change the active card", str(exc),
                details=str(summary.run_dir),
            )
            return

        self.ontology_manager.bump_disk_reload_count()
        self.refresh_runs()
        if promote:
            # Report the sweep's actual count: more than one demotion
            # means the tree had drifted past the singleton and this
            # action repaired it.
            self.set_status(
                f"{summary.run_name} is now the active card"
                + (f" ({demoted} demoted)" if demoted else "")
            )
        else:
            self.set_status(f"Cleared the active flag on {summary.run_name}")
        logger.info(
            "CalibrationLauncherPage: %s %s (%d demoted)",
            "promoted" if promote else "cleared", summary.run_dir, demoted,
        )

    def _check_deck_ready(self, summary: CalibrationRunSummary) -> bool:
        """True when the card carries every parameter its FEA builder needs.

        Shows the blocking dialog itself and returns ``False`` when it
        does not, so the caller reads as a plain guard.  An unknown
        ``model_key`` (a card written by a model no longer in the
        constitutive registry) is also refused — the deck builder would
        have no binding for it.
        """
        from dynamat.mechanical.shpb.sim import deck_binding

        try:
            binding = deck_binding(summary.model_key)
        except KeyError:
            self.show_error(
                "Cannot Promote — Unknown Model",
                f"{summary.run_name} was calibrated with model "
                f"'{summary.model_key}', which is not in the constitutive "
                "registry. No FEA deck can be built from it.",
            )
            return False

        missing = [
            k for k in binding.param_keys if summary.jc_params.get(k) is None
        ]
        if missing:
            self.show_error(
                "Cannot Promote — Card Is Not Deck-Ready",
                f"{summary.run_name} is missing the parameter(s) "
                f"{', '.join(missing)} that the {binding.model} deck card "
                "requires.\n\nPromoting it would leave the FEA Batch Runner "
                "reporting no usable card for this material.",
            )
            return False
        return True

    def _on_delete_clicked(self) -> None:
        """Permanently delete every selected calibration run's folder.

        Acts on the *whole* selection — the second multi-row action
        after Merge — so a material's worth of abandoned runs clears in
        one pass instead of one dialog per row.

        A single-seed run that an ensemble aggregates
        (``prov:hadMember``) is still blocked, with the ensemble named;
        see :meth:`_prov_blocked_runs` for the one case a multi-row
        selection releases.  Ensemble runs are always deletable: their
        constituent single-seed runs live in the sibling
        ``single_seed/`` tree and survive the aggregate's removal.

        Deletion is not atomic — each folder goes on its own — so a
        failure part-way leaves the rest deleted.  Ensembles are removed
        first for that reason: the ordering means an interrupted run can
        leave an aggregate without members (recoverable, and the browse
        query already tolerates it) but never a member card that a
        surviving ensemble still points at.
        """
        from dynamat.gui.parsers import rdf_core

        runs = self._selected_runs()
        if not runs:
            return

        blocked = self._prov_blocked_runs(runs)
        if blocked:
            self.show_error(
                "Delete Blocked — Ensembles Depend On These Runs",
                "These single-seed runs cannot be deleted because an "
                "ensemble aggregates them:\n\n"
                + "\n".join(
                    f"  • {name} — held by {', '.join(holders)}"
                    for name, holders in blocked
                )
                + "\n\nDelete the ensemble runs first, or add them to "
                  "this selection so they go in the same pass.",
            )
            return

        if not self._confirm_delete(runs):
            return

        ordered = sorted(runs, key=lambda s: not s.is_ensemble)
        deleted: list[str] = []
        deleted_dirs: list[Path] = []
        failures: list[tuple[str, str]] = []
        for summary in ordered:
            run_dir = Path(summary.run_dir)
            try:
                rdf_core.safe_delete_path(run_dir)
            except Exception as e:  # noqa: BLE001 - reported per run below
                logger.error(
                    "Failed to delete run %s: %s", run_dir, e, exc_info=True,
                )
                failures.append((summary.run_name, str(e)))
                continue
            deleted.append(summary.run_name)
            deleted_dirs.append(run_dir)
            logger.info("CalibrationLauncherPage: deleted run %s", run_dir)

        if deleted:
            what = deleted[0] if len(deleted) == 1 else f"{len(deleted)} runs"
            push_saved_paths(
                self.get_main_window(), f"calibration: delete {what}", deleted_dirs,
            )
            self.ontology_manager.bump_disk_reload_count()
            # Re-query the panel for the current material so the rows drop.
            self.refresh_runs()

        if failures:
            self.show_error(
                "Delete Incomplete",
                f"Deleted {len(deleted)} run(s); {len(failures)} could not "
                "be removed.",
                details="\n".join(f"{name}: {err}" for name, err in failures),
            )
            return

        self.set_status(
            f"Deleted run {deleted[0]}" if len(deleted) == 1
            else f"Deleted {len(deleted)} runs"
        )

    def _prov_blocked_runs(
        self, runs: list[CalibrationRunSummary],
    ) -> list[tuple[str, list[str]]]:
        """Selected single-seed runs an ensemble would still be left pointing at.

        The single-run rule is unchanged: a run whose parameter card an
        ensemble lists via ``prov:hadMember`` cannot go.  What the
        multi-row selection adds is the exemption that makes the rule
        usable at all — when the referring ensemble is *itself* in the
        same delete set, both disappear together and no dangling
        reference survives, so the member is released.  Without it,
        "select everything, delete" could never succeed on a material
        that has ever been merged.

        One batched lookup covers the whole selection; see
        :func:`...ontology.query.ensembles_referencing_any`.

        Parameters
        ----------
        runs : list of CalibrationRunSummary
            The full selection, ensembles included — the ensemble rows
            are what grant the exemption.

        Returns
        -------
        list[tuple[str, list[str]]]
            ``(run_name, [ensemble local names])`` per still-blocked
            run, in selection order.  Empty when the delete may proceed.
        """
        from dynamat.ontology.query import ensembles_referencing_any

        members = [s for s in runs if not s.is_ensemble and s.card_uri]
        if not members:
            return []

        referrers = ensembles_referencing_any(
            self.ontology_manager, [s.card_uri for s in members],
        )
        if not referrers:
            return []

        ns = self.ontology_manager.namespace_manager
        doomed_ensembles = {
            str(ns.resolve_prefixed_uri(s.card_uri))
            for s in runs if s.is_ensemble and s.card_uri
        }
        holders_by_card: dict[str, set[str]] = {}
        for ref in referrers:
            if ref.referrer_uri in doomed_ensembles:
                continue
            holders_by_card.setdefault(ref.target_uri, set()).add(
                ns.extract_local_name(ref.referrer_uri)
            )

        blocked: list[tuple[str, list[str]]] = []
        for summary in members:
            holders = holders_by_card.get(
                str(ns.resolve_prefixed_uri(summary.card_uri))
            )
            if holders:
                blocked.append((summary.run_name, sorted(holders)))
        return blocked

    @staticmethod
    def _held_numbers_note(runs: list[CalibrationRunSummary]) -> str:
        """Dialog paragraph naming the records outside *runs* that name them.

        A fork's parent link, a simulation's card or an ensemble's member
        outlives the run it names.  The delete goes ahead (an ensemble
        member is blocked earlier, by :meth:`_prov_blocked_runs`); the
        user is told which records will point at a run that is gone, and
        that the run's number stays held, so no new run takes over those
        links, until no record names it.  Empty when nothing outside the
        selection names these runs.
        """
        from ..state.calibration_writer import (
            describe_holding_records, records_holding_runs,
        )

        holders = records_holding_runs([Path(s.run_dir) for s in runs])
        if not holders:
            return ""
        return (
            "Records outside this selection still name these runs:\n"
            + "\n".join(f"  • {line}" for line in describe_holding_records(holders))
            + "\n\nThey will point at a run that no longer exists, and each "
              "run's number stays held (no new run gets it) until no record "
              "names it.\n\n"
        )

    def _confirm_delete(self, runs: list[CalibrationRunSummary]) -> bool:
        """Confirm-gate the delete; a multi-row selection is asked twice.

        One run keeps the original single dialog, naming the folder that
        is about to go.  Several runs get that dialog with the run list
        in place of the folder path, and then a second warning-icon
        dialog that restates the count and calls out the two things a
        user is most likely to have swept up by accident: ensembles and
        the material's active card.  Both default to *No*.

        Parameters
        ----------
        runs : list of CalibrationRunSummary
            The selection about to be deleted; never empty.

        Returns
        -------
        bool
            ``True`` only when every dialog was accepted.
        """
        n_doomed = len(runs)
        held = self._held_numbers_note(runs)
        if n_doomed == 1:
            summary = runs[0]
            reply = QMessageBox.question(
                self, "Confirm Delete Run",
                f"Permanently delete calibration run {summary.run_name}?\n\n"
                f"Folder: {Path(summary.run_dir)}\n\n"
                f"{held}"
                "Every TTL, checkpoint, and log in this run is removed. "
                "This cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            return reply == QMessageBox.StandardButton.Yes

        reply = QMessageBox.question(
            self, "Confirm Delete Runs",
            f"Permanently delete {n_doomed} calibration runs?\n\n"
            f"{_format_run_list(runs)}\n\n"
            f"{held}"
            "Every TTL, checkpoint, and log in each run is removed. "
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return False

        n_ensembles = sum(1 for s in runs if s.is_ensemble)
        n_active = sum(1 for s in runs if s.is_active)
        notes = []
        if n_ensembles:
            notes.append(f"  • {n_ensembles} ensemble run(s)")
        if n_active:
            notes.append(
                f"  • {n_active} run(s) currently active for this material — "
                "the FEA Batch Runner will have no card to pull"
            )
        warning = f"Last chance: {n_doomed} calibration runs are about to go.\n\n"
        if notes:
            warning += "The selection includes:\n" + "\n".join(notes) + "\n\n"
        warning += (
            "The folders are removed from disk — there is no undo and no "
            "recycle bin. Delete them?"
        )
        confirm = QMessageBox.warning(
            self, "Delete Multiple Runs — Final Confirmation", warning,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return confirm == QMessageBox.StandardButton.Yes

    @staticmethod
    def _resolve_parent_checkpoint(
        summary: CalibrationRunSummary,
    ) -> "Path | None":
        """Find ``checkpoint_final.pt`` under the selected run's folder.

        Single-seed runs:  ``<run_dir>/checkpoint_final.pt``.
        Ensemble runs:  ``<run_dir>/single_seed/<seed_run>/checkpoint_final.pt``
        for whichever seed the wizard considers the median (the same
        fall-back :meth:`CalibrationState.active_seed_index` uses for
        non-aggregable views).  Returns ``None`` when no checkpoint
        is found at any of the expected locations.
        """
        from ..state._run_folder_loader import resolve_run_artefact
        direct = resolve_run_artefact(summary.run_dir, "checkpoint_final.pt")
        if direct is not None:
            return direct
        if summary.is_ensemble:
            # Ensemble runs themselves have no checkpoint; fall back to
            # the median constituent seed under the sibling
            # ``single_seed/`` tree.  Note the layout: the ensemble
            # ``run_dir`` is ``<material>/ensemble/<run_name>/`` and
            # the seeds live in ``<material>/single_seed/<seed_run>/``
            # — so the lookup root is two levels up + ``single_seed``.
            single_seed_root = summary.run_dir.parent.parent / "single_seed"
            if single_seed_root.is_dir():
                seed_dirs = sorted(p for p in single_seed_root.iterdir() if p.is_dir())
                if seed_dirs:
                    median_idx = max(0, len(seed_dirs) // 2)
                    candidate = resolve_run_artefact(
                        seed_dirs[median_idx], "checkpoint_final.pt",
                    )
                    if candidate is not None:
                        return candidate
        return None

    def validatePage(self) -> bool:
        """Always allow leaving; the launcher never blocks navigation.

        The action buttons drive page advancement explicitly, so Next on
        this page is equivalent to the New action.

        See Also
        --------
        PyQt6.QtWidgets.QWizardPage.validatePage : Base behaviour.
        """
        return True
