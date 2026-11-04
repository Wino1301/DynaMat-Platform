"""
:class:`QWizard` container that drives the SHPB analysis workflow.

Role
----
Owns one :class:`SHPBAnalysisState` instance and a fixed sequence of
nine pages; each page reads / writes state. A forward transition is
gated twice: by the current page's own ``validatePage``, then by the
next page's declared ``REQUIRES`` slots (see
:meth:`SHPBAnalysisWizard.validateCurrentPage`). Connects the wizard lifecycle
signals (``finished``, ``currentIdChanged``) to file-export emission
and main-window logging. Both wizard outcomes — export (Accepted) and
cancel (Rejected) — tear down and rebuild every page with a fresh
state so the next visit starts blank; the instance is cached by the
main window and would otherwise resume mid-flight.

The page sequence is fixed regardless of pathway. Pathway differences
live in the state: an elastic run has no specimen, so
:meth:`SHPBAnalysisState.missing` does not report ``dyn:performedOn`` for
it and the same ``REQUIRES`` declarations serve both pathways.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shpb.state.analysis_state` —
  shared state class
- :mod:`dynamat.gui.widgets.analysis.shpb.pages` — page classes
- :mod:`dynamat.ontology.input_contract` — Phase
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
    8. Export to RDF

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
    PAGE_SEGMENTATION, PAGE_ALIGNMENT, PAGE_RESULTS,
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
    PAGE_EXPORT = 7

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

        # No fixed minimum / initial size: the wizard is embedded in the
        # main window's content area, which already caps itself to the
        # screen.  A hard minimum here is in *logical* px, so at a UI scale
        # of 1.5 on a 1920x1080 display (1280x720 logical) it alone
        # outgrew the screen once the main window's chrome sat on top of
        # it, and the Back / Next row was pushed off the bottom edge.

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

        # Page 8: Export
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
            # Cancel must land back on a blank specimen page, exactly
            # like the post-export path — the wizard instance is cached
            # by the main window, so without this the next visit
            # resumed mid-flight with every form still filled (same
            # fix as the calibration wizard, 2026-08-03).
            QTimer.singleShot(0, self._restart_for_new_analysis)

    def validateCurrentPage(self) -> bool:
        """
        Gate a forward transition on the next page's declared slots.

        Runs the current page's own ``validatePage`` first (the Qt
        default), which is also where a page commits its form data to the
        state. Only then is the next page's ``REQUIRES`` tested, so a page
        is judged against everything the pages before it provided.

        Returns
        -------
        bool
            ``False`` keeps the user on the current page. When the block
            comes from a missing slot, the current page's status line names
            the ontology properties that are absent.

        Notes
        -----
        A block here means an earlier page advanced without providing what
        it declares in ``PROVIDES``, or a declaration is wrong. Either is a
        defect worth surfacing before the export page's SHACL validation
        reports it with far less context.
        """
        if not super().validateCurrentPage():
            return False
        next_page = self.page(self.nextId())
        if next_page is None:  # finishing: nothing left to enter
            return True
        can_enter, missing = next_page.can_enter(self.state)
        if can_enter:
            return True
        self.logger.warning(
            "Blocked entry to %s: missing %s",
            type(next_page).__name__, ", ".join(missing),
        )
        current = self.currentPage()
        if current is not None:
            current.set_status(
                f"Cannot continue: {next_page.title()} needs "
                f"{', '.join(missing)}, which no earlier step has provided.",
                is_error=True,
            )
        return False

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
        """Reset state, rebuild every page, and restart at specimen selection.

        Swapping the :class:`SHPBAnalysisState` instance and re-
        propagating it is not enough for a clean slate: the page
        *widgets* survive and keep their contents (combos, line edits,
        plots, the equipment form), so a new analysis started after an
        export or cancel inherited the previous test's fields.  Tearing
        the pages down and re-creating them is the only reset that
        guarantees blank forms; the rebuild is cheap because every page
        defers its UI construction to its first ``initializePage``.
        Mirrors ``CalibrationWizard._restart_for_new_calibration``.
        """
        self.state = SHPBAnalysisState()
        self._teardown_pages()
        self._create_pages()
        self.restart()
        # QDialog.accept()/reject() hides the widget; re-show it so it
        # stays embedded
        self.show()
        self.logger.info("Analysis reset: pages rebuilt with fresh state")

    def _teardown_pages(self) -> None:
        """Stop page workers, then remove + destroy every wizard page.

        Wizard signals are blocked during removal so the
        ``currentIdChanged`` churn from ``removePage`` never reaches
        the specimen-reentry hook mid-teardown; ``restart()`` re-emits
        it once the fresh pages are in place.  ``stop_background_work``
        is the same duck-typed hook the calibration wizard's teardown
        honors; no SHPB page owns a QThread today, but any future page
        that does must implement it — deleting a page whose thread is
        still running aborts the process.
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
