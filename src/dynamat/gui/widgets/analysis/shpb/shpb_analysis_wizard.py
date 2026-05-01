"""
:class:`QWizard` container that drives the SHPB analysis workflow.

Role
----
Owns one :class:`SHPBAnalysisState` instance and a fixed sequence of
nine pages; each page reads / writes state and transitions are gated
by the page's own ``validatePage``. Connects the wizard lifecycle
signals (``finished``, ``currentIdChanged``) to file-export emission
and main-window logging.

Page sequence currently fixed regardless of pathway. Phase 5c adds
pathway-aware composition (elastic skips reflected-pulse work) via
:class:`WizardPage.REQUIRES`/``PROVIDES`` slot dependencies.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shpb.state.analysis_state` —
  shared state class
- :mod:`dynamat.gui.widgets.analysis.shpb.pages` — page classes
- :mod:`dynamat.gui.widgets.analysis.shared.input_contract` — Phase
  0 SHACL gate that the export page will consume in Phase 5f
"""

import logging
from typing import Optional
from pathlib import Path

from PyQt6.QtWidgets import QWizard, QMessageBox
from PyQt6.QtCore import pyqtSignal, QTimer

from .....ontology import OntologyManager
from .....ontology.qudt import QUDTManager
from .state.analysis_state import SHPBAnalysisState
from .pages import (
    SpecimenSelectionPage,
    RawDataPage,
    EquipmentPage,
    PulseDetectionPage,
    SegmentationPage,
    AlignmentPage,
    ResultsPage,
    TukeyWindowPage,
    ExportPage,
)

logger = logging.getLogger(__name__)


class SHPBAnalysisWizard(QWizard):
    """
    Multi-page wizard for SHPB test analysis.

    Constructs the nine analysis pages in fixed order, holds the
    shared :class:`SHPBAnalysisState`, and emits a single
    :attr:`analysis_completed` signal at the end carrying the path of
    the freshly written TTL.

    Workflow:

    1. Specimen selection (database pick or "no specimen" → elastic)
    2. Raw data loading + column mapping
    3. Equipment configuration
    4. Pulse detection
    5. Pulse segmentation
    6. Pulse alignment
    7. Stress-strain + metrics
    8. Tukey window
    9. Export to RDF

    Parameters
    ----------
    ontology_manager : OntologyManager
        Active manager. Forwarded to every page; consumed for class
        metadata, SPARQL, unit conversion.
    qudt_manager : QUDTManager or None, optional
        QUDT helper. When ``None`` the wizard tries to load one;
        falls back to ``None`` on failure (plotting and a few unit
        conversions degrade but the wizard still works).
    main_window : QMainWindow or None, optional
        Used to source the active user (``get_current_user``) for
        provenance metadata and to forward terminal log messages.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    state : SHPBAnalysisState
        Shared state instance; replaced wholesale on
        :meth:`reset_analysis`.
    PAGE_SPECIMEN, PAGE_RAW_DATA, PAGE_EQUIPMENT, PAGE_DETECTION,
    PAGE_SEGMENTATION, PAGE_ALIGNMENT, PAGE_RESULTS, PAGE_TUKEY,
    PAGE_EXPORT : int
        Page-id constants used by :meth:`setPage` / :meth:`page`.
    analysis_completed : pyqtSignal[Path]
        Emitted with the saved TTL path after a successful export.
    analysis_cancelled : pyqtSignal
        Emitted when the user cancels the wizard.
    """

    # Page IDs
    PAGE_SPECIMEN = 0
    PAGE_RAW_DATA = 1
    PAGE_EQUIPMENT = 2
    PAGE_DETECTION = 3
    PAGE_SEGMENTATION = 4
    PAGE_ALIGNMENT = 5
    PAGE_RESULTS = 6
    PAGE_TUKEY = 7
    PAGE_EXPORT = 8

    # Signals
    analysis_completed = pyqtSignal(Path)
    analysis_cancelled = pyqtSignal()

    def __init__(
        self,
        ontology_manager: OntologyManager,
        qudt_manager: Optional[QUDTManager] = None,
        main_window=None,
        parent=None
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
                self.logger.info("QUDT manager initialized")
            except Exception as e:
                self.logger.warning(f"Failed to initialize QUDT manager: {e}")
                self.qudt_manager = None
        else:
            self.qudt_manager = qudt_manager

        # Shared analysis state
        self.state = SHPBAnalysisState()

        # Setup wizard
        self._setup_wizard()
        self._create_pages()
        self._connect_signals()

        self.logger.info("SHPB Analysis Wizard initialized")

    def _setup_wizard(self) -> None:
        """Configure wizard appearance and behavior."""
        self.setWindowTitle("SHPB Analysis Wizard")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)

        # Set minimum size for comfortable viewing
        self.setMinimumSize(900, 700)
        self.resize(1000, 750)

        # Configure buttons
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage, True)
        self.setOption(QWizard.WizardOption.HaveHelpButton, False)
        self.setOption(QWizard.WizardOption.HaveCustomButton1, False)

        # Set button text
        self.setButtonText(QWizard.WizardButton.NextButton, "Next >")
        self.setButtonText(QWizard.WizardButton.BackButton, "< Back")
        self.setButtonText(QWizard.WizardButton.FinishButton, "Export Test")
        self.setButtonText(QWizard.WizardButton.CancelButton, "Cancel")

    def _create_pages(self) -> None:
        """Create and register wizard pages."""
        # Page 1: Specimen Selection
        self.specimen_page = SpecimenSelectionPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_SPECIMEN, self.specimen_page)

        # Page 2: Raw Data Loading
        self.raw_data_page = RawDataPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_RAW_DATA, self.raw_data_page)

        # Page 3: Equipment Configuration
        self.equipment_page = EquipmentPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_EQUIPMENT, self.equipment_page)

        # Page 4: Pulse Detection
        self.detection_page = PulseDetectionPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_DETECTION, self.detection_page)

        # Page 5: Segmentation
        self.segmentation_page = SegmentationPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_SEGMENTATION, self.segmentation_page)

        # Page 6: Alignment
        self.alignment_page = AlignmentPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_ALIGNMENT, self.alignment_page)

        # Page 7: Results
        self.results_page = ResultsPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_RESULTS, self.results_page)

        # Page 8: Tukey Window
        self.tukey_page = TukeyWindowPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_TUKEY, self.tukey_page)

        # Page 9: Export
        self.export_page = ExportPage(
            self.state, self.ontology_manager, self.qudt_manager, self
        )
        self.setPage(self.PAGE_EXPORT, self.export_page)

        self.logger.info(f"Created {self.pageIds().__len__()} wizard pages")

    def _connect_signals(self) -> None:
        """Connect wizard signals."""
        self.finished.connect(self._on_wizard_finished)
        self.currentIdChanged.connect(self._on_page_changed)

    def _on_wizard_finished(self, result: int) -> None:
        """Handle wizard completion or cancellation.

        Args:
            result: QDialog.Accepted or QDialog.Rejected
        """
        if result == QWizard.DialogCode.Accepted:
            if self.state.exported_file_path:
                self.logger.info(f"Analysis completed: {self.state.exported_file_path}")
                self.analysis_completed.emit(Path(self.state.exported_file_path))
            else:
                self.logger.warning("Wizard accepted but no file was exported")
            # Defer restart to avoid competing with wizard completion logic
            QTimer.singleShot(0, self._restart_for_new_analysis)
        else:
            self.logger.info("Analysis cancelled by user")
            self.analysis_cancelled.emit()

    def _on_page_changed(self, page_id: int) -> None:
        """Handle page navigation.

        ``currentIdChanged`` fires for BOTH next() and back().
        ``initializePage`` only fires on next()/restart(), so pages
        that need to react to back-navigation listen here.

        Args:
            page_id: ID of the new current page
        """
        page_names = {
            self.PAGE_SPECIMEN: "Specimen Selection",
            self.PAGE_RAW_DATA: "Raw Data",
            self.PAGE_EQUIPMENT: "Equipment",
            self.PAGE_DETECTION: "Pulse Detection",
            self.PAGE_SEGMENTATION: "Segmentation",
            self.PAGE_ALIGNMENT: "Alignment",
            self.PAGE_RESULTS: "Results",
            self.PAGE_TUKEY: "Tukey Window",
            self.PAGE_EXPORT: "Export",
        }
        self.logger.info(f"Navigated to page: {page_names.get(page_id, page_id)}")

        # Notify specimen page so it can reset _loaded_from_previous
        # when the user navigates back to it.
        if page_id == self.PAGE_SPECIMEN:
            self.specimen_page._reset_for_reentry()

    def reset_analysis(self) -> None:
        """Reset wizard to initial state for new analysis."""
        # Confirm reset if analysis is in progress
        if self.state.has_raw_data():
            reply = QMessageBox.question(
                self, "Reset Analysis",
                "This will clear all analysis data. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._restart_for_new_analysis()

    def _restart_for_new_analysis(self) -> None:
        """Reset state and restart wizard without confirmation (used after export)."""
        self.state = SHPBAnalysisState()

        for page_id in self.pageIds():
            page = self.page(page_id)
            if hasattr(page, 'state'):
                page.state = self.state

        self.restart()
        # QDialog.accept() hides the widget; re-show it so it stays embedded
        self.show()
        self.logger.info("Analysis reset to initial state")

    def get_current_user(self) -> Optional[str]:
        """Get currently selected user from main window.

        Returns:
            User URI or None
        """
        if self.main_window and hasattr(self.main_window, 'get_current_user'):
            return self.main_window.get_current_user()
        return None

    def log_message(self, message: str, level: str = "info") -> None:
        """Log message to main window terminal if available.

        Args:
            message: Message to log
            level: Log level ('info', 'warning', 'error')
        """
        if self.main_window and hasattr(self.main_window, 'log_message'):
            self.main_window.log_message(message, level)
        else:
            if level == "error":
                self.logger.error(message)
            elif level == "warning":
                self.logger.warning(message)
            else:
                self.logger.info(message)
