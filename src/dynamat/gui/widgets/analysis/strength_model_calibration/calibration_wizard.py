"""JC-PINN Calibration Wizard — Main container for constitutive model calibration.

A 3-page QWizard following the SHPB Analysis Wizard pattern:
  1. Data Selection — material, quality gates, experiment loading
  2. Training Configuration — method, hyperparameters, training execution
  3. Results — parameter card, metrics, visualizations, export
"""

import logging
from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import QWizard, QMessageBox
from PyQt6.QtCore import pyqtSignal, QTimer

from .....ontology import OntologyManager
from .....ontology.qudt import QUDTManager
from .state.calibration_state import CalibrationState
from .constants import PAGE_DATA_SELECTION, PAGE_TRAINING_CONFIG, PAGE_RESULTS
from .pages import DataSelectionPage, TrainingConfigPage, ResultsPage

logger = logging.getLogger(__name__)


class CalibrationWizard(QWizard):
    """3-page wizard for JC-PINN constitutive model calibration.

    Workflow:
    1. Data Selection: choose material, configure quality gates, load tests
    2. Training Configuration: select method, set hyperparameters, run training
    3. Results: view fitted parameters, assessment metrics, export TTL

    Signals:
        calibration_completed: Emitted with output Path when results are saved.
        calibration_cancelled: Emitted when user cancels the wizard.
    """

    calibration_completed = pyqtSignal(Path)
    calibration_cancelled = pyqtSignal()

    def __init__(
        self,
        ontology_manager: OntologyManager,
        qudt_manager: Optional[QUDTManager] = None,
        main_window=None,
        parent=None,
    ):
        super().__init__(parent)

        self.ontology_manager = ontology_manager
        self.main_window = main_window
        self.logger = logging.getLogger(__name__)

        # Initialize QUDT manager if not provided
        if qudt_manager is None:
            try:
                self.qudt_manager = QUDTManager()
                self.qudt_manager.load()
            except Exception as e:
                self.logger.warning(f"Failed to initialize QUDT manager: {e}")
                self.qudt_manager = None
        else:
            self.qudt_manager = qudt_manager

        # Shared state
        self.state = CalibrationState()

        # Setup
        self._setup_wizard()
        self._create_pages()
        self._connect_signals()

        self.logger.info("Calibration Wizard initialized")

    def _setup_wizard(self) -> None:
        """Configure wizard appearance."""
        self.setWindowTitle("JC-PINN Calibration Wizard")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)

        self.setMinimumSize(1000, 750)
        self.resize(1100, 800)

        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage, True)
        self.setOption(QWizard.WizardOption.HaveHelpButton, False)

        self.setButtonText(QWizard.WizardButton.NextButton, "Next >")
        self.setButtonText(QWizard.WizardButton.BackButton, "< Back")
        self.setButtonText(QWizard.WizardButton.FinishButton, "Done")
        self.setButtonText(QWizard.WizardButton.CancelButton, "Cancel")

    def _create_pages(self) -> None:
        """Create and register wizard pages."""
        self.data_page = DataSelectionPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_DATA_SELECTION, self.data_page)

        self.training_page = TrainingConfigPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_TRAINING_CONFIG, self.training_page)

        self.results_page = ResultsPage(
            self.state, self.ontology_manager, self.qudt_manager, self,
        )
        self.setPage(PAGE_RESULTS, self.results_page)

        self.logger.info(f"Created {len(self.pageIds())} wizard pages")

    def _connect_signals(self) -> None:
        """Connect wizard signals."""
        self.finished.connect(self._on_wizard_finished)
        self.currentIdChanged.connect(self._on_page_changed)

    def _on_wizard_finished(self, result: int) -> None:
        """Handle wizard completion or cancellation."""
        if result == QWizard.DialogCode.Accepted:
            if self.state.exported_file_path:
                self.logger.info(f"Calibration completed: {self.state.exported_file_path}")
                self.calibration_completed.emit(Path(self.state.exported_file_path))
            else:
                self.logger.info("Wizard finished (no export)")
            QTimer.singleShot(0, self._restart_for_new_calibration)
        else:
            self.logger.info("Calibration cancelled by user")
            self.calibration_cancelled.emit()

    def _on_page_changed(self, page_id: int) -> None:
        """Handle page navigation."""
        page_names = {
            PAGE_DATA_SELECTION: "Data Selection",
            PAGE_TRAINING_CONFIG: "Training Configuration",
            PAGE_RESULTS: "Results",
        }
        self.logger.info(f"Navigated to page: {page_names.get(page_id, page_id)}")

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
        """Reset state and restart wizard."""
        self.state = CalibrationState()

        for page_id in self.pageIds():
            page = self.page(page_id)
            if hasattr(page, 'state'):
                page.state = self.state

        self.restart()
        self.show()
        self.logger.info("Calibration reset to initial state")

    def get_current_user(self) -> Optional[str]:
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
