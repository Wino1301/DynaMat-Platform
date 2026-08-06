"""Bounds derivation wizard — 4-page flow from filters to a written card.

Role
----
QWizard container for one derivation: Setup (DQV filters + window
settings) → Dataset Exploration (stress-strain preview + manual
exclusion) → Unbounded Fit (free LM + bootstrap + corridor authoring) →
Export (validate-then-write).  Follows the calibration wizard's
container idiom — shared state object handed to every page, embedded as
a widget inside the hosting stack rather than exec'd as a dialog.

One wizard instance = one derivation.  The host
(:class:`~.BoundsDerivationWidget`) constructs a fresh instance per
"New Derivation…" and disposes of it on either terminal signal, so no
restart choreography is needed here (unlike the cached calibration
wizard).

Related Modules
---------------
- :mod:`.state` — the shared :class:`BoundsState`.
- :mod:`.pages` — the four pages.
- :mod:`..strength_model_calibration.calibration_wizard` — the container
  precedent (wizard style, button text, finished-signal handling).

Public API
----------
- :class:`BoundsDerivationWizard`
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QMessageBox, QWizard

from .pages import (
    BoundsExplorationPage, BoundsExportPage, BoundsSetupPage,
    UnboundedFitPage,
)
from .state import BoundsState

logger = logging.getLogger(__name__)


class BoundsDerivationWizard(QWizard):
    """One bounds derivation, filters to written folder.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Shared with every page.
    material_uri, material_name : str
        Seed selection from the landing table — the setup page's
        material combo pre-selects it (still editable there).
    qudt_manager : QUDTManager or None, optional
        Forwarded to the pages' plot factories; constructed lazily
        when ``None``.
    main_window : MainWindow or None, optional
        Lets pages resolve the current user for provenance
        (``BaseWizardPage.get_main_window`` reads the ``main_window``
        attribute).

    Signals
    -------
    derivation_completed : pyqtSignal[Path]
        Emitted with the written derivation folder on Finish.
    derivation_cancelled : pyqtSignal
        Emitted on Cancel / Esc (after the discard confirmation when a
        fit result would be lost).
    """

    derivation_completed = pyqtSignal(Path)
    derivation_cancelled = pyqtSignal()

    def __init__(
        self,
        ontology_manager,
        material_uri: str,
        material_name: str,
        qudt_manager=None,
        main_window=None,
        parent=None,
    ):
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.main_window = main_window

        if qudt_manager is None:
            try:
                from .....ontology.qudt import QUDTManager
                qudt_manager = QUDTManager()
            except Exception as e:
                logger.warning("QUDT manager unavailable: %s", e)
        self.qudt_manager = qudt_manager

        self.state = BoundsState()
        self.state.material_uri = material_uri
        self.state.material_name = material_name

        self.setWindowTitle("Bounds Derivation")
        self.setWizardStyle(QWizard.WizardStyle.ModernStyle)
        self.setMinimumSize(1000, 700)
        self.setOption(QWizard.WizardOption.NoBackButtonOnStartPage, True)
        self.setOption(QWizard.WizardOption.HaveHelpButton, False)
        self.setButtonText(QWizard.WizardButton.NextButton, "Next >")
        self.setButtonText(QWizard.WizardButton.BackButton, "< Back")
        self.setButtonText(QWizard.WizardButton.FinishButton, "Done")

        args = (self.state, ontology_manager, qudt_manager)
        self.addPage(BoundsSetupPage(*args))
        self.addPage(BoundsExplorationPage(*args))
        self.addPage(UnboundedFitPage(*args))
        self.addPage(BoundsExportPage(*args))

        self.finished.connect(self._on_finished)

    def _on_finished(self, result: int) -> None:
        """Translate the dialog result into the activity signals."""
        if (result == QWizard.DialogCode.Accepted
                and self.state.written_folder is not None):
            logger.info(
                "Bounds derivation completed: %s", self.state.written_folder,
            )
            self.derivation_completed.emit(Path(self.state.written_folder))
        else:
            logger.info("Bounds derivation cancelled")
            self.derivation_cancelled.emit()

    def reject(self) -> None:
        """Confirm before Cancel discards an unwritten fit result.

        A completed fit + bootstrap is minutes of compute whose only
        home is this wizard's state; mirror the calibration wizard's
        unexported-run guard.  With no fit (or a written folder) the
        cancel passes straight through.
        """
        if self.state.has_fit() and self.state.written_folder is None:
            reply = QMessageBox.question(
                self,
                "Discard Derivation?",
                "The unbounded fit has run but no derivation folder was "
                "written.  Cancel and discard the result?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        super().reject()
