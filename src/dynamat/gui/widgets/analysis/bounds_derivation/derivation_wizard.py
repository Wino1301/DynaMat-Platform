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
    revise_card : BoundsCardSummary or None, optional
        A card selected in the landing table's Revise action.  Cards
        are immutable, so revising means seeding this wizard from the
        card's derivation record — filters, window settings, manual
        exclusions, reference rate / T*, bootstrap settings, and the
        card itself as the predecessor whose corridor shows in the
        Prior column — and exporting a superseding successor.
    selection : TestSelection or None, optional
        A calibration wizard's tests (batches, exclusions, trust-card
        filters, window settings, model family), applied after
        *revise_card*'s record so the derivation runs on the tests being
        calibrated (2026-12-27).  From the calibration wizard's prompt
        before training, through ``MainWindow.open_bounds_derivation``.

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
        revise_card=None,
        selection=None,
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
        if revise_card is not None:
            self._seed_from_card(revise_card)
        if selection is not None:
            # The calibration wizard's tests replace the card's own: the
            # point is a card derived on the tests being calibrated.
            selection.apply_to(self.state)

        self.setWindowTitle("Bounds Derivation")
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

        args = (self.state, ontology_manager, qudt_manager)
        self.addPage(BoundsSetupPage(*args))
        self.addPage(BoundsExplorationPage(*args))
        self.addPage(UnboundedFitPage(*args))
        self.addPage(BoundsExportPage(*args))

        self.finished.connect(self._on_finished)

    def _seed_from_card(self, card) -> None:
        """Seed state from the derivation record of the card being revised.

        Reads the card summary plus its folder's
        ``*_derivation_card.json`` — the numeric record the writer left
        beside the TTLs — and pre-populates everything the pages
        restore from state: filters + window (setup page), manual
        exclusions (exploration page), reference rate / T* / bootstrap
        settings (fit page), and the card itself as predecessor (Prior
        column + export supersede).  A missing or unreadable JSON
        degrades to seeding from the card TTL alone; the wizard stays
        usable.
        """
        import json

        s = self.state
        s.revise_source = card
        s.model_family = card.model_family
        s.predecessor_uri = card.card_uri
        s.predecessor_folder = Path(card.folder)
        s.predecessor_digest = card.value_digest or None
        if card.edot_ref is not None:
            s.bounds_edot_ref = float(card.edot_ref)
        if card.surface_tstar_ref is not None:
            s.bounds_tstar_ref = float(card.surface_tstar_ref)

        record: dict = {}
        try:
            json_files = sorted(
                Path(card.folder).glob("*_derivation_card.json"))
            if json_files:
                record = json.loads(
                    json_files[0].read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning(
                "Revise: derivation JSON unreadable in %s: %s",
                card.folder, e,
            )

        if record.get("sigma_multiplier"):
            s.sigma_multiplier = float(record["sigma_multiplier"])
        if record.get("n_bootstrap"):
            s.n_bootstrap = int(record["n_bootstrap"])
        if record.get("bootstrap_seed") is not None:
            s.bootstrap_seed = int(record["bootstrap_seed"])

        _DYN = "https://dynamat.utep.edu/ontology#"
        window = record.get("window_settings") or {}
        cfg = {}
        for key, prop in (
            ("stress_drop_fraction", "hasStressDropFraction"),
            ("min_stress_threshold", "hasMinStressThreshold"),
            ("min_strain_threshold", "hasMinStrainThreshold"),
            ("equilibrium_gated_start", "hasEquilibriumGatedStart"),
        ):
            if window.get(key) is not None:
                cfg[f"{_DYN}{prop}"] = window[key]
        if cfg:
            s.calibration_config_form_data = cfg
        batches = list(window.get("batch_uris") or [])
        if window.get("batch_uri"):
            batches.append(window["batch_uri"])
        if batches:
            s.batch_uris = batches

        excluded = [
            row["test_uri"]
            for row in (record.get("test_manifest") or [])
            if row.get("excluded_by_user") and row.get("test_uri")
        ]
        if excluded:
            s.excluded_test_uris = excluded
        logger.info(
            "Revise: wizard seeded from %s (%d hand-exclusions, "
            "window keys %s)",
            card.card_uri, len(excluded), sorted(cfg) or "none",
        )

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
