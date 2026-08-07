"""Page 0 launcher for the Strength-Model Calibration Wizard.

Role
----
First page in the wizard.  Lets the user pick between five workflows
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
- **Build Ensemble** — aggregate several already-exported single-seed
  runs (Shift/Ctrl-click rows) into a post-hoc ensemble.  The
  selection is vetted by
  :func:`..state._ensemble_eligibility.evaluate_ensemble_selection`:
  blockers (mixed material / bounds / model / architecture / fixed
  parameters, non-PINN members, nested ensembles) refuse the build,
  warnings (dataset or config divergence, mixed snapshot stages)
  require confirmation.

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

from ....base.base_wizard_page import BaseWizardPage
from ..constants import (
    MATERIAL_URI,
    PAGE_DQV_SETUP, PAGE_EVALUATION, PAGE_TRAINING_CONFIG,
    view_target_page,
)
from ..state.calibration_state import CalibrationState
from ..widgets.calibration_browse_panel import (
    CalibrationBrowsePanel,
    CalibrationRunSummary,
)

if TYPE_CHECKING:
    from .....ontology import OntologyManager
    from .....ontology.qudt import QUDTManager

logger = logging.getLogger(__name__)


def _empty_query_fn(material_uri: str) -> list[CalibrationRunSummary]:
    """Default ``query_fn`` returning no runs for any material.

    Placeholder until ``CalibrationBrowseQueries.list_runs_for_material``
    is wired in.  Keeps the launcher operational (the New action
    works regardless) but Load / Fork / Continue Training have nothing
    to act on.
    """
    return []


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
        self._selected_summaries: list[CalibrationRunSummary] = []
        self._btn_new: QPushButton | None = None
        self._btn_load: QPushButton | None = None
        self._btn_fork: QPushButton | None = None
        self._btn_continue: QPushButton | None = None
        self._btn_build_ensemble: QPushButton | None = None
        self._btn_delete: QPushButton | None = None
        # Live Build Ensemble worker; None when idle.  Held so the
        # QThread survives the handler's scope and double-starts are
        # refused.
        self._ensemble_build_worker = None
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
        self._browse_panel.selection_changed.connect(
            self._on_selection_changed,
        )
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

        self._btn_build_ensemble = QPushButton("Build Ensemble")
        self._btn_build_ensemble.setToolTip(
            "Aggregate the selected single-seed runs into a post-hoc "
            "ensemble. Shift/Ctrl-click to select members (at least "
            "3, same material, bounds, model, and architecture)."
        )
        self._btn_build_ensemble.clicked.connect(
            self._on_build_ensemble_clicked,
        )
        actions_row.addWidget(self._btn_build_ensemble)

        self._btn_delete = QPushButton("Delete Run")
        self._btn_delete.setToolTip(
            "Permanently delete the selected run's folder (TTLs, "
            "checkpoints, logs). A single-seed run referenced by an "
            "ensemble is blocked until the ensemble is removed first."
        )
        self._btn_delete.clicked.connect(self._on_delete_clicked)
        actions_row.addWidget(self._btn_delete)

        layout.addLayout(actions_row)

        self._add_status_area()
        self._update_action_buttons()

    def initializePage(self) -> None:
        super().initializePage()
        if not self._materials:
            self._populate_materials()
        # Restore full editability on every downstream page in case
        # the user navigated Back from a Load-mode browsing session.
        wizard = self.wizard()
        if wizard is not None and hasattr(wizard, '_apply_view_mode_all_pages'):
            wizard._apply_view_mode_all_pages(False)

    def nextId(self) -> int:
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

    def _on_selection_changed(
        self, summaries: list[CalibrationRunSummary],
    ) -> None:
        self._selected_summaries = list(summaries)
        self._update_action_buttons()

    def _update_action_buttons(self) -> None:
        has_selection = self._selected_summary is not None
        if self._btn_new is not None:
            self._btn_new.setEnabled(True)
        if self._btn_load is not None:
            self._btn_load.setEnabled(has_selection)
        if self._btn_fork is not None:
            self._btn_fork.setEnabled(has_selection)
        if self._btn_continue is not None:
            self._btn_continue.setEnabled(has_selection)
        if self._btn_build_ensemble is not None:
            # ≥ 2 rows arms the button; the true minimum (3) is the
            # eligibility engine's rule, reported in its own words so
            # the threshold has one home.  Stays disarmed while a
            # build is running.
            self._btn_build_ensemble.setEnabled(
                len(self._selected_summaries) >= 2
                and self._ensemble_build_worker is None
            )
        if self._btn_delete is not None:
            self._btn_delete.setEnabled(has_selection)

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

    def _on_build_ensemble_clicked(self) -> None:
        """Vet the multi-selection and start a post-hoc ensemble build.

        Runs the selection through
        :func:`..state._ensemble_eligibility.evaluate_ensemble_selection`.
        Blockers refuse the build with every violation listed in one
        dialog; warnings list the divergences and ask for confirmation
        (the agreed same-material / same-bounds / same-architecture
        rule table — blockers strict, dataset/config divergence
        confirmable).
        """
        summaries = list(self._selected_summaries)
        if len(summaries) < 2:
            return

        from ..state._ensemble_eligibility import evaluate_ensemble_selection

        report = evaluate_ensemble_selection(
            [Path(s.run_dir) for s in summaries],
        )

        if not report.ok:
            blocker_lines = "\n".join(
                f"  • {b.message}" for b in report.blockers
            )
            warning_lines = "\n".join(
                f"  • {w.message}" for w in report.warnings
            )
            body = (
                "The selected runs cannot form an ensemble:\n\n"
                + blocker_lines
            )
            if warning_lines:
                body += "\n\nAdditional concerns:\n" + warning_lines
            self.show_error("Build Ensemble — Selection Rejected", body)
            return

        if report.warnings:
            warning_lines = "\n".join(
                f"  • {w.message}" for w in report.warnings
            )
            reply = QMessageBox.question(
                self, "Build Ensemble — Confirm Divergences",
                "The selected runs are aggregable, but they are not "
                "identical replicas:\n\n"
                f"{warning_lines}\n\n"
                "Build the ensemble anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        logger.info(
            "CalibrationLauncherPage: Build Ensemble over %d members: %s",
            len(report.profiles),
            [p.run_name for p in report.profiles],
        )
        self._start_ensemble_build(report)

    def _start_ensemble_build(self, report) -> None:
        """Kick off the off-thread ensemble assembly for a vetted selection.

        Spawns an :class:`..workers.ensemble_build_worker.EnsembleBuildWorker`
        over the selected member folders.  On success the built state
        is installed on the wizard and navigation jumps to the
        evaluation page (pages 4-11 render an assembled ensemble
        exactly like a trained one); on failure the traceback lands in
        an error dialog and the launcher stays put.

        Parameters
        ----------
        report : EligibilityReport
            The vetted selection (no blockers; warnings confirmed).
        """
        if self._ensemble_build_worker is not None:
            return  # a build is already running

        from ..workers.ensemble_build_worker import EnsembleBuildWorker

        member_dirs = [Path(p.run_dir) for p in report.profiles]
        self.set_status(
            f"Assembling ensemble from {len(member_dirs)} runs…",
        )
        if self._btn_build_ensemble is not None:
            self._btn_build_ensemble.setEnabled(False)

        worker = EnsembleBuildWorker(
            member_dirs, self.ontology_manager, parent=self,
        )
        worker.progress.connect(self._on_ensemble_build_progress)
        worker.finished_ok.connect(self._on_ensemble_build_finished)
        worker.finished_error.connect(self._on_ensemble_build_failed)
        self._ensemble_build_worker = worker
        worker.start()

    def _on_ensemble_build_progress(
        self, completed: int, total: int, label: str,
    ) -> None:
        if completed >= total:
            self.set_status("Aggregating ensemble consensus…")
        else:
            self.set_status(
                f"Re-deriving member {completed + 1}/{total} ({label})…",
            )

    def _on_ensemble_build_finished(self, new_state) -> None:
        self._ensemble_build_worker = None
        self._update_action_buttons()
        wizard = self.wizard()
        if wizard is None:
            return
        wizard.state = new_state
        self.state = wizard.state
        wizard._propagate_state_to_pages()
        wizard._apply_view_mode_all_pages(False)
        self._next_target_id = PAGE_EVALUATION
        n = len(new_state.ensemble_members or [])
        self.set_status(f"Built ensemble from {n} runs")
        logger.info(
            "CalibrationLauncherPage: Build Ensemble complete "
            "(%d members) → PAGE_EVALUATION", n,
        )
        wizard.next()

    def _on_ensemble_build_failed(self, tb: str) -> None:
        self._ensemble_build_worker = None
        self._update_action_buttons()
        self.show_error(
            "Build Ensemble failed",
            "Could not assemble the ensemble from the selected runs.",
            details=tb,
        )

    def _on_delete_clicked(self) -> None:
        """Permanently delete the selected calibration run's folder.

        A single-seed run that an ensemble aggregates (``prov:hadMember``)
        is blocked — with the ensemble named — until the ensemble is
        removed first.  Ensemble runs are always deletable: their
        constituent single-seed runs live in the sibling
        ``single_seed/`` tree and survive the aggregate's removal.
        """
        summary = self._selected_summary
        if summary is None:
            return

        from dynamat.gui.parsers import rdf_core
        from dynamat.ontology.query import ensembles_referencing

        run_dir = Path(summary.run_dir)

        if not summary.is_ensemble:
            blockers = ensembles_referencing(self.ontology_manager, summary.card_uri)
            if blockers:
                ns = self.ontology_manager.namespace_manager
                names = "\n".join(
                    f"  • {ns.extract_local_name(b.referrer_uri)}" for b in blockers
                )
                self.show_error(
                    "Delete Blocked — Ensemble Depends On This",
                    "This single-seed run cannot be deleted because an "
                    f"ensemble aggregates it:\n\n{names}\n\n"
                    "Delete the ensemble run(s) first, then retry.",
                )
                return

        reply = QMessageBox.question(
            self, "Confirm Delete Run",
            f"Permanently delete calibration run {summary.run_name}?\n\n"
            f"Folder: {run_dir}\n\n"
            "Every TTL, checkpoint, and log in this run is removed. "
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            rdf_core.safe_delete_path(run_dir)
        except Exception as e:
            logger.error("Failed to delete run %s: %s", run_dir, e, exc_info=True)
            self.show_error(
                "Delete failed", f"Could not delete run: {e}", details=str(run_dir),
            )
            return

        self.ontology_manager.bump_disk_reload_count()
        # Re-query the panel for the current material so the row drops.
        self.refresh_runs()
        self.set_status(f"Deleted run {summary.run_name}")
        logger.info("CalibrationLauncherPage: deleted run %s", run_dir)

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
        # The launcher itself never blocks navigation — the action
        # buttons drive page advancement explicitly; Next on this page
        # is equivalent to the New action.
        return True
