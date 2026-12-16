"""Strength-Model Calibration Wizard — Main container for constitutive model calibration.

A QWizard following the SHPB Analysis Wizard pattern.  Pages are
appended over time as the evaluation workflow expands toward parity
with ``notebooks/JC-PINN/JC_PINN_Evaluation.ipynb``:

  1. DQV Setup — material, manufacturing filter, DQV gates, JC bounds preview,
     CalibrationConfig form (loader data-window knobs).
  2. Dataset Exploration — split layout (Load + manifest on the left,
     three preview tabs on the right, colored by strain rate or
     another value that differs between the tests: Stress-Strain,
     Adiabatic Heating, Loading Windows).
  3. Training Configuration — method (PINN or SimplifiedFit), hyperparameters,
     ensemble toggle, live progress.
  4. Evaluation — parameter card, training diagnostics, export.
  5. Model Assessor — per-test metrics table + three fit-quality figures.
  6. Residual Overlay — row-linked observed/NN/JC overlay; click a
     row in the per-test table to switch which test is plotted.
  7. Model Browser — per-model summary table (1 row for single-run,
     N rows for ensemble seeds) linked to three fit-quality plots
     that re-scope to the selected model on row click.
  8. Branch Decomposition — per-factor view of the network: profile
     plots + ``max/min`` ratios for each 1D branch over the data
     range, ``delta``'s contribution swept along both axes, and the
     hidden-unit dead-capacity probe.  Chains to Trajectory Probes
     (page 15) and from there to page 9.
  9. OOD Surfaces — out-of-distribution constitutive surfaces:
     σ vs ε (rate-coded), σ vs ε̇ (strain-coded, log-x), and the
     NN − JC residual heatmap.  Mirrors notebook §7.2-7.4.
 10. Forward Predictions — synthetic-rate trajectories + MAT_224
     export (notebook cells 28-29).
 11. Forward Validation — per-test forward-solver predictions
     along each test's measured strain-rate profile (notebook cell
     31).
 12. Export — write-time gate: summary card + canonical destination
     resolution, TTL + JSON emission, trainer-tree copy, MAT_224
     CSV write, and SHACL validation against every emitted graph.

Pages 4-11 are PINN-specific (loss curves, NN-vs-JC surfaces,
checkpoints, the forward solver) and have no closed-form-fit analogue.
The **SimplifiedFit** (``models.calibration.fit``) branch therefore skips them:
``TrainingConfigPage.nextId`` routes a SimplifiedFit run to its own
pair of evaluation pages and on to Export —

 13. JC Fit Summary — fitted parameters, bounds position, scipy
     convergence, and the parameter correlation matrix.
 14. JC Fit Assessment — per-test fit-quality table driving
     RMSE/CCC-vs-rate plots and a row-linked observed-vs-JC overlay.

``ExportPage.nextId`` returns -1 so the PINN flow never falls through
into pages 13/14.

 15. Trajectory Probes — trajectory half of the per-run diagnostic
     battery (where the hardening comes from, NN-vs-analytic
     comparison inside the tested range, corner probes outside it).  Its id is appended per
     the stable-ids convention, so it is reached by an explicit
     ``nextId`` from page 8 rather than by workflow order, and chains
     back to page 9.
"""

import logging
from pathlib import Path
from typing import Callable

from PyQt6.QtWidgets import QWizard, QMessageBox
from PyQt6.QtCore import pyqtSignal, QTimer

from .....ontology import OntologyManager
from .....ontology.qudt import QUDTManager
from .state.calibration_state import CalibrationState
from .constants import (
    PAGE_LAUNCHER,
    PAGE_DQV_SETUP, PAGE_DATASET_EXPLORATION, PAGE_TRAINING_CONFIG,
    PAGE_EVALUATION, PAGE_MODEL_ASSESSOR, PAGE_RESIDUAL_OVERLAY,
    PAGE_MODEL_BROWSER, PAGE_BRANCH_DECOMPOSITION, PAGE_MANIFOLD_PROBES,
    PAGE_OOD_SURFACES,
    PAGE_FORWARD_PREDICTIONS, PAGE_FORWARD_VALIDATION, PAGE_EXPORT,
    PAGE_FIT_SUMMARY, PAGE_FIT_ASSESSMENT,
    view_target_page,
)
from .pages import (
    CalibrationLauncherPage,
    DQVSetupPage, DatasetExplorationPage, TrainingConfigPage,
    EvaluationPage, ModelAssessorPage, ResidualOverlayPage,
    ModelBrowserPage, BranchDecompositionPage, ManifoldProbesPage,
    OODSurfacesPage,
    ForwardPredictionsPage, ForwardValidationPage, ExportPage,
    FitSummaryPage, FitAssessmentPage,
)
from .widgets.calibration_browse_panel import CalibrationRunSummary

logger = logging.getLogger(__name__)


class CalibrationWizard(QWizard):
    """Strength-model constitutive model calibration wizard.

    Workflow (pages append as the evaluation pipeline expands toward
    parity with ``notebooks/JC-PINN/JC_PINN_Evaluation.ipynb``):

    1. DQV Setup: choose material, set DQV gates, fill CalibrationConfig form
    2. Dataset Exploration: load tests, inspect manifest, preview three rate-coded tabs
       (stress-strain, adiabatic heating, loading windows)
    3. Training Configuration: select method, set hyperparameters, run training
    4. Evaluation: parameter card + training diagnostics + export
    5. Model Assessor: per-test metrics + fit-quality figures
    6. Residual Overlay: row-linked observed/NN/JC overlay per test
    7. Model Browser: per-model summary table linked to three plots
    8. Branch Decomposition: per-branch profiles + ratios + δ swing
       (chains to Trajectory Probes, page 15, then on to page 9)
    9. OOD Surfaces: σ vs ε, σ vs ε̇, NN − JC residual heatmap
    10. Forward Predictions: synthetic-rate trajectories (cached on state)
    11. Forward Validation: per-test forward solver, table-plot pattern
    12. Export: summary + write-time TTL/JSON/MAT_224 emission + SHACL gate

    Signals:
        calibration_completed: Emitted with output Path when results are saved.
        calibration_cancelled: Emitted when user cancels the wizard.
    """

    calibration_completed = pyqtSignal(Path)
    calibration_cancelled = pyqtSignal()

    def __init__(
        self,
        ontology_manager: OntologyManager,
        qudt_manager: QUDTManager | None = None,
        main_window=None,
        parent=None,
        *,
        query_fn: "Callable[[str], list[CalibrationRunSummary]] | None" = None,
        initial_run_dir: Path | None = None,
    ):
        super().__init__(parent)

        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.logger = logging.getLogger(__name__)
        self._query_fn = query_fn
        # Optional auto-load target.  When set, the launcher page will
        # reconstruct state from this folder and advance to
        # PAGE_EVALUATION in view-only mode on the next event-loop
        # tick (see ``_auto_load_initial_run``).  Mirrors the user-
        # driven Load action but driven by the launcher's caller
        # (e.g. a "Reopen Past Run" button on the main window).
        self._initial_run_dir = initial_run_dir

        # Initialize QUDT manager if not provided
        if qudt_manager is None:
            try:
                self.qudt_manager = QUDTManager()
                self.qudt_manager.load()
            except Exception as e:
                self.logger.warning("Failed to initialize QUDT manager: %s", e)
                self.qudt_manager = None
        else:
            self.qudt_manager = qudt_manager

        # Pre-warm the solver's module-cached MPa→Pa factor with the
        # wizard's already-loaded QUDT manager.  Without this, the
        # first ``constitutive_predict`` call (Page 10 Compute or
        # Page 11 row click) hit the lazy branch in
        # :func:`dynamat.models.calibration.pinn.forward.solver._resolve_mpa_to_pa`
        # and constructed a fresh ``QUDTManager()`` instead of reusing
        # the one the wizard already loaded — the "QUDT Manager
        # initialized … Loaded 698 units from cache" log lines that
        # surprised the user mid-session.  Pre-warming with the
        # shared instance keeps the platform on a single QUDT
        # registry for the wizard's lifetime.
        if self.qudt_manager is not None:
            try:
                from dynamat.ontology.qudt import QUDTConverter
                from dynamat.models.calibration.pinn.forward.solver import (
                    _resolve_mpa_to_pa,
                )
                _resolve_mpa_to_pa(QUDTConverter(self.qudt_manager))
            except Exception as e:
                self.logger.debug(
                    "Could not pre-warm MPa→Pa solver cache: %s", e,
                )

        # Shared state
        self.state = CalibrationState()

        # Setup
        self._setup_wizard()
        self._create_pages()
        self._connect_signals()

        self.logger.info("Calibration Wizard initialized")

        if self._initial_run_dir is not None:
            QTimer.singleShot(0, self._auto_load_initial_run)

    def _auto_load_initial_run(self) -> None:
        """Reconstruct state from ``_initial_run_dir`` + jump to Page 4 (view).

        Runs on the first idle tick after construction so QWizard
        finishes its own initialisation before we mutate page state
        and call :meth:`QWizard.next`.  Mirrors the launcher's Load
        action: rebuild state via
        :meth:`CalibrationState.from_run_folder`, propagate to every
        page, lock the downstream pages, and advance to
        :data:`PAGE_EVALUATION`.

        Failure modes (missing folder, malformed TTL, missing
        checkpoint) bubble up as a logged error — the wizard remains
        on the launcher page so the user can pick a different run or
        start fresh.
        """
        if self._initial_run_dir is None:
            return
        try:
            self.state = CalibrationState.from_run_folder(
                self._initial_run_dir, self.ontology_manager,
            )
        except Exception as e:
            self.logger.error(
                "Auto-load failed for %s: %s", self._initial_run_dir, e,
            )
            return
        self._propagate_state_to_pages()
        self._apply_view_mode_all_pages(True)
        # Route SimplifiedFit runs to their own summary page; PINN runs to
        # PAGE_EVALUATION (see constants.view_target_page).
        target = view_target_page(self.state.method_uri)
        self.launcher_page._next_target_id = target
        self.logger.info(
            "Auto-loaded %s → page %d (view mode)",
            self._initial_run_dir, target,
        )
        self.next()
        self._show_input_check()

    def _show_input_check(self) -> None:
        """Say on the page just opened whether the loaded run's input files changed since."""
        check, page = self.state.input_check, self.currentPage()
        if check is not None and hasattr(page, "set_status"):
            page.set_status(check.summary())

    def _setup_wizard(self) -> None:
        """Configure wizard appearance."""
        self.setWindowTitle("Strength-Model Calibration Wizard")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)

        # No fixed minimum / initial size: the wizard is embedded in the
        # main window's content area, which already caps itself to the
        # screen.  A hard minimum here is in *logical* px, so at a UI scale
        # of 1.5 on a 1920x1080 display (1280x720 logical) it alone
        # outgrew the screen once the main window's chrome sat on top of
        # it, and the Back / Next row was pushed off the bottom edge.

        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage, True)
        self.setOption(QWizard.WizardOption.HaveHelpButton, False)

        self.setButtonText(QWizard.WizardButton.NextButton, "Next >")
        self.setButtonText(QWizard.WizardButton.BackButton, "< Back")
        self.setButtonText(QWizard.WizardButton.FinishButton, "Done")
        self.setButtonText(QWizard.WizardButton.CancelButton, "Cancel")

    def _create_pages(self) -> None:
        """Create and register the wizard pages.

        Adds pages in the order they appear in the workflow.  Page 0
        is the launcher (CalibrationLauncherPage); the rest follow
        sequentially with the historical PAGE_SURFACES slot at 8 left
        vacant per constants.py.
        """
        self.launcher_page = CalibrationLauncherPage(
            self.state, self.ontology_manager, self.qudt_manager,
            query_fn=self._query_fn, parent=self,
        )
        self.setPage(PAGE_LAUNCHER, self.launcher_page)

        self.dqv_page = DQVSetupPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_DQV_SETUP, self.dqv_page)

        self.exploration_page = DatasetExplorationPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_DATASET_EXPLORATION, self.exploration_page)

        self.training_page = TrainingConfigPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_TRAINING_CONFIG, self.training_page)

        self.evaluation_page = EvaluationPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_EVALUATION, self.evaluation_page)

        self.model_assessor_page = ModelAssessorPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_MODEL_ASSESSOR, self.model_assessor_page)

        self.residual_overlay_page = ResidualOverlayPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_RESIDUAL_OVERLAY, self.residual_overlay_page)

        self.model_browser_page = ModelBrowserPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_MODEL_BROWSER, self.model_browser_page)

        # Page ID 8 (vacated when the in-distribution surfaces page was
        # consolidated into PAGE_RESIDUAL_OVERLAY) now carries the
        # per-run diagnostic battery's factor half.  Its nextId chains
        # to PAGE_MANIFOLD_PROBES, which chains back to
        # PAGE_OOD_SURFACES — see constants.PAGE_MANIFOLD_PROBES for
        # why the second page has an appended id.
        self.branch_decomposition_page = BranchDecompositionPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_BRANCH_DECOMPOSITION, self.branch_decomposition_page)

        self.manifold_probes_page = ManifoldProbesPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_MANIFOLD_PROBES, self.manifold_probes_page)

        self.ood_surfaces_page = OODSurfacesPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_OOD_SURFACES, self.ood_surfaces_page)

        self.forward_predictions_page = ForwardPredictionsPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_FORWARD_PREDICTIONS, self.forward_predictions_page)

        self.forward_validation_page = ForwardValidationPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_FORWARD_VALIDATION, self.forward_validation_page)

        self.export_page = ExportPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_EXPORT, self.export_page)

        # SimplifiedFit evaluation pages — reached only on the
        # SimplifiedFit branch via TrainingConfigPage.nextId; both chain
        # forward to PAGE_EXPORT.  Registered after Export but ExportPage
        # forces nextId == -1, so the PINN flow never reaches these.
        self.fit_summary_page = FitSummaryPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_FIT_SUMMARY, self.fit_summary_page)

        self.fit_assessment_page = FitAssessmentPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_FIT_ASSESSMENT, self.fit_assessment_page)

        self.logger.info("Created %d wizard pages", len(self.pageIds()))

    def _connect_signals(self) -> None:
        """Connect wizard signals."""
        self.finished.connect(self._on_wizard_finished)
        self.currentIdChanged.connect(self._on_page_changed)

    def _on_wizard_finished(self, result: int) -> None:
        """Handle wizard completion or cancellation."""
        if result == QWizard.DialogCode.Accepted:
            if self.state.exported_file_path:
                self.logger.info("Calibration completed: %s", self.state.exported_file_path)
                self.calibration_completed.emit(Path(self.state.exported_file_path))
            else:
                self.logger.info("Wizard finished (no export)")
            QTimer.singleShot(0, self._restart_for_new_calibration)
        else:
            self.logger.info("Calibration cancelled by user")
            self.calibration_cancelled.emit()
            # Cancel must land back on a blank launcher, exactly like
            # the post-export path — the wizard instance is cached by
            # the main window, so without this the next visit resumed
            # mid-flight with every form still filled (2026-08-03).
            QTimer.singleShot(0, self._restart_for_new_calibration)

    def reject(self) -> None:
        """Confirm before Cancel / Esc / close discards an unexported run.

        ``QWizard``'s Cancel button, the Escape key, and the window
        close box all funnel through here, and ``_on_wizard_finished``
        answers every one of them with
        :meth:`_restart_for_new_calibration` — a fresh
        :class:`CalibrationState` and a full page teardown.  Since the
        trainer writes into a ``tempfile.mkdtemp`` tree whose only
        handle is ``state.output_dir``, that reset is what strands a
        trained-but-unexported run.  Gate it.

        See Also
        --------
        confirm_discard_unexported : the shared prompt, also used by
            :meth:`ExportPage.validatePage` for the Finish button.
        """
        if not self.confirm_discard_unexported():
            return
        super().reject()

    def confirm_discard_unexported(self) -> bool:
        """Ask the user before an exit path throws away a live run.

        No-op (returns ``True`` immediately) unless
        :meth:`CalibrationState.has_unexported_run` reports a run
        trained this session that never reached the Export gate.  The
        prompt names the trainer's output directory so a deliberate
        discard still leaves the user able to recover the checkpoints
        by hand.

        Returns
        -------
        bool
            ``True`` to let the exit proceed, ``False`` to stay in the
            wizard.
        """
        if not self.state.has_unexported_run():
            return True

        output_dir = self.state.output_dir
        location = (
            f"\n\nThe trainer's output is still on disk at:\n{output_dir}\n"
            "It is a temporary directory — the operating system may "
            "clear it, and the wizard cannot reopen it (only exported "
            "runs appear in the launcher)."
            if output_dir is not None else ""
        )

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Run Not Exported")
        box.setText(
            "This calibration run has not been exported.\n\n"
            "Leaving now resets the wizard and discards the run — "
            "parameters, checkpoints, assessment, and forward "
            f"predictions all go with it.{location}"
        )
        box.setInformativeText(
            "Go back to the Export page and press Export to keep it."
        )
        stay_btn = box.addButton(
            "Return to Wizard", QMessageBox.ButtonRole.RejectRole,
        )
        discard_btn = box.addButton(
            "Discard Run", QMessageBox.ButtonRole.DestructiveRole,
        )
        box.setDefaultButton(stay_btn)
        box.exec()

        discarded = box.clickedButton() is discard_btn
        if discarded:
            self.logger.warning(
                "Unexported calibration run discarded by user "
                "(trainer output: %s)", output_dir,
            )
        else:
            self.logger.info("Exit cancelled — unexported run kept")
        return discarded

    def _on_page_changed(self, page_id: int) -> None:
        """Handle page navigation."""
        page_names = {
            PAGE_LAUNCHER: "Model Browser",
            PAGE_DQV_SETUP: "DQV Setup",
            PAGE_DATASET_EXPLORATION: "Dataset Exploration",
            PAGE_TRAINING_CONFIG: "Training Configuration",
            PAGE_EVALUATION: "Evaluation",
            PAGE_MODEL_ASSESSOR: "Model Assessor",
            PAGE_RESIDUAL_OVERLAY: "Residual Overlay",
            PAGE_MODEL_BROWSER: "Model Browser",
            PAGE_BRANCH_DECOMPOSITION: "Branch Decomposition",
            PAGE_MANIFOLD_PROBES: "Trajectory Probes",
            PAGE_OOD_SURFACES: "OOD Surfaces",
            PAGE_FORWARD_PREDICTIONS: "Forward Predictions",
            PAGE_FORWARD_VALIDATION: "Forward Validation",
            PAGE_EXPORT: "Export",
            PAGE_FIT_SUMMARY: "Fit Summary",
            PAGE_FIT_ASSESSMENT: "Fit Assessment",
        }
        self.logger.info("Navigated to page: %s", page_names.get(page_id, page_id))
        if page_id == PAGE_LAUNCHER:
            # Re-walk the on-disk cohort every time the launcher becomes
            # current.  Covers the two paths initializePage misses: the
            # post-export restart() (the material combo keeps its
            # selection, so no currentIndexChanged fires) and Back-
            # navigation (Qt never calls initializePage on Back).
            # Without this, a run exported in-session only appeared
            # after an app restart (2026-08-03).  hasattr-guarded like
            # _apply_view_mode_all_pages so stubbed pages tolerate it.
            if hasattr(self.launcher_page, 'refresh_runs'):
                self.launcher_page.refresh_runs()

    def reset_calibration(self) -> None:
        """Reset wizard to initial state."""
        if self.state.has_dataset() or self.state.has_training_result():
            reply = QMessageBox.question(
                self, "Reset Calibration",
                "This will clear all data and results. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._restart_for_new_calibration()

    def _restart_for_new_calibration(self) -> None:
        """Reset state, rebuild every page, and restart at the launcher.

        Swapping the :class:`CalibrationState` instance and re-
        propagating it is not enough for a clean slate: the page
        *widgets* survive and keep their contents (combos, line
        edits, tables, plots), so a new run started after an export
        or cancel inherited the previous run's fields — e.g. a
        different material with no fork still showed the old
        configuration (2026-08-03).  Tearing the pages down and
        re-creating them is the only reset that guarantees blank
        forms; the rebuild is cheap because every page defers its UI
        construction to its first ``initializePage``.
        """
        self.state = CalibrationState()
        self._teardown_pages()
        self._create_pages()
        self.restart()
        self.show()
        self.logger.info("Calibration reset: pages rebuilt with fresh state")

    def _teardown_pages(self) -> None:
        """Stop page workers, then remove + destroy every wizard page.

        Pages owning background QThreads (TrainingConfigPage's
        trainer, ExportPage's SHACL validator) are stopped first via
        their ``stop_background_work`` hook — deleting a page whose
        QThread is still running aborts the process.  Wizard signals
        are blocked during removal so the ``currentIdChanged`` churn
        from ``removePage`` never reaches the launcher-refresh hook
        mid-teardown; ``restart()`` re-emits it once the fresh pages
        are in place.
        """
        self.blockSignals(True)
        try:
            for page_id in list(self.pageIds()):
                page = self.page(page_id)
                if hasattr(page, 'stop_background_work'):
                    page.stop_background_work()
                self.removePage(page_id)
                page.deleteLater()
        finally:
            self.blockSignals(False)

    def _propagate_state_to_pages(self) -> None:
        """Reassign ``self.state`` onto every page that holds a state ref.

        Called from the wizard's restart path and from the launcher's
        Load / Fork / Continue actions whenever the shared state is
        replaced (typically by :meth:`CalibrationState.from_run_folder`).
        Pages without a ``state`` attribute are skipped silently — Qt
        intrinsic pages (the launcher's own internal stacked widgets,
        for example) don't carry the wizard state.
        """
        for page_id in self.pageIds():
            page = self.page(page_id)
            if hasattr(page, 'state'):
                page.state = self.state

    def _apply_view_mode_all_pages(self, view_only: bool) -> None:
        """Toggle :meth:`BaseWizardPage.set_view_mode` on every editable page.

        Excludes :data:`PAGE_LAUNCHER` itself — the launcher is the
        control surface that triggers view mode and must stay
        interactive.  Pages without a ``set_view_mode`` method are
        skipped silently so the wizard tolerates non-BaseWizardPage
        pages without crashing.

        Parameters
        ----------
        view_only : bool
            ``True`` to lock every page (Load action), ``False`` to
            restore editability (New / Fork / Continue actions and on
            launcher reentry from a downstream Back).
        """
        for page_id in self.pageIds():
            if page_id == PAGE_LAUNCHER:
                continue
            page = self.page(page_id)
            if hasattr(page, 'set_view_mode'):
                page.set_view_mode(view_only)

    def get_current_user(self) -> str | None:
        """Get currently selected user from main window."""
        if self.main_window and hasattr(self.main_window, 'get_current_user'):
            return self.main_window.get_current_user()
        return None

    def log_message(self, message: str, level: str = "info") -> None:
        """Log message to main window terminal if available."""
        if self.main_window and hasattr(self.main_window, 'log_message'):
            self.main_window.log_message(message, level)
        else:
            getattr(self.logger, level, self.logger.info)(message)
