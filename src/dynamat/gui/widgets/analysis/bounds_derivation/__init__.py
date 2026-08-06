"""Bounds derivation activity — versioned parameter-bounds cards from the GUI.

Role
----
GUI face of :mod:`dynamat.models.calibration.bounds`: a landing card
table plus the derivation wizard (setup → exploration → unbounded fit →
export).  Hosted by :class:`~..calibration_hub.CalibrationHubWidget`
beside the model-calibration wizard.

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

        self._landing = BoundsLandingPage(ontology_manager, parent=self)
        self._landing.new_derivation_requested.connect(self._on_new)
        self._stack.addWidget(self._landing)
        self._landing.refresh()

    def _on_new(self, material_uri: str, material_name: str) -> None:
        """Enter a fresh derivation wizard seeded with the material."""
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
        self._landing.refresh()


__all__ = ["BoundsDerivationWidget"]
