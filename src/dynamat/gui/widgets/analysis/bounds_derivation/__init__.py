"""Bounds derivation activity — versioned parameter-bounds cards from the GUI.

Role
----
GUI face of :mod:`dynamat.models.calibration.bounds`: a landing card
table plus the derivation wizard (setup → exploration → unbounded fit →
export).  Its own main-window activity, reached through the ribbon's
Calibration submenu (Material Bounds entry) beside the
model-calibration wizard — see
:meth:`dynamat.gui.main_window.MainWindow._show_bounds_derivation_activity`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.bounds` — the engine + writer this is
  the GUI face of
- :mod:`dynamat.ontology.query.bounds_card_index` — the discovery layer
  the landing table renders
- :mod:`..strength_model_calibration` — the sibling calibration wizard,
  whose setup / exploration pages this activity reuses

Public API
----------
- :class:`BoundsDerivationWidget`
"""

from __future__ import annotations

import logging

from PyQt6.QtWidgets import QStackedWidget, QVBoxLayout, QWidget

from .landing_page import BoundsLandingPage

logger = logging.getLogger(__name__)


class BoundsDerivationWidget(QWidget):
    """Landing table + derivation-wizard stack.

    The landing page is index 0; each "New Derivation…" constructs a
    fresh :class:`~.derivation_wizard.BoundsDerivationWizard` at index 1
    and disposes of it on either terminal signal — one wizard instance
    per derivation, unlike the cached calibration wizard (whose restart
    choreography a derivation doesn't need).
    """

    def __init__(self, ontology_manager, main_window=None, parent=None):
        super().__init__(parent)
        self._om = ontology_manager
        self._main_window = main_window
        self._wizard = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        layout.addWidget(self._stack)

        self._landing = BoundsLandingPage(
            ontology_manager, main_window=main_window, parent=self,
        )
        self._landing.new_derivation_requested.connect(self._on_new)
        self._landing.revise_requested.connect(self._on_revise)
        self._stack.addWidget(self._landing)
        self._landing.refresh()

    def _on_new(self, material_uri: str, material_name: str) -> None:
        """Enter a fresh derivation wizard seeded with the material."""
        self._open_wizard(material_uri, material_name)

    def _on_revise(self, card) -> None:
        """Enter a derivation wizard seeded from an existing card.

        Cards are immutable: the wizard replays the card's recorded
        setup (filters, window, exclusions, references) and its export
        writes a successor — see
        :meth:`~.derivation_wizard.BoundsDerivationWizard._seed_from_card`.
        """
        material_name = self._landing._material_combo.currentText() or (
            card.target_material_uri.rsplit("#", 1)[-1])
        self._open_wizard(
            card.target_material_uri, material_name, revise_card=card,
        )

    def derive_on(self, selection, card=None) -> None:
        """Enter a derivation wizard on a calibration wizard's tests.

        Parameters
        ----------
        selection : TestSelection
            Material, model family, batches, exclusions, trust-card
            filters and window settings, as the calibration wizard holds
            them.
        card : BoundsCardSummary, optional
            The card this derivation revises: its reference rate and T*
            slice are kept and the new card supersedes it.

        Notes
        -----
        A derivation already open is shown as it is, not replaced (it may
        hold unsaved work); the user finishes or cancels it first.
        """
        if self._wizard is not None:
            logger.info("A derivation is open; not starting one on the "
                        "calibration wizard's tests")
        self._open_wizard(
            selection.material_uri, selection.material_name,
            revise_card=card, selection=selection)

    def _open_wizard(self, material_uri: str, material_name: str,
                     revise_card=None, selection=None) -> None:
        from .derivation_wizard import BoundsDerivationWizard

        if self._wizard is not None:
            # Defensive: a stray second signal while a wizard is open
            # just re-shows the open one.
            self._stack.setCurrentWidget(self._wizard)
            return

        wizard = BoundsDerivationWizard(
            self._om,
            material_uri,
            material_name,
            main_window=self._main_window,
            revise_card=revise_card,
            selection=selection,
            parent=self,
        )
        wizard.derivation_completed.connect(self._on_wizard_done)
        wizard.derivation_cancelled.connect(self._on_wizard_done)
        self._wizard = wizard
        self._stack.addWidget(wizard)
        self._stack.setCurrentWidget(wizard)

    def _on_wizard_done(self, *_args) -> None:
        """Tear down the wizard and return to a refreshed landing table."""
        wizard = self._wizard
        self._wizard = None
        if wizard is not None:
            self._stack.removeWidget(wizard)
            wizard.deleteLater()
        self._stack.setCurrentWidget(self._landing)
        self._landing.refresh()

    def refresh(self) -> None:
        """Re-scan the bounds tree and repopulate the landing table."""
        self._landing.refresh()


__all__ = ["BoundsDerivationWidget"]
