"""Bounds derivation activity — versioned parameter-bounds cards from the GUI.

Role
----
GUI face of :mod:`dynamat.models.calibration.bounds`: a landing card
table plus the derivation pages (setup → exploration → unbounded fit →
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
    """Landing table + derivation-page stack.

    The landing page is index 0; the derivation pages (task-5 work)
    stack after it and are entered via the landing page's
    ``new_derivation_requested`` signal.
    """

    def __init__(self, ontology_manager, parent=None):
        super().__init__(parent)
        self._om = ontology_manager
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        layout.addWidget(self._stack)

        self._landing = BoundsLandingPage(ontology_manager, parent=self)
        self._landing.new_derivation_requested.connect(self._on_new)
        self._stack.addWidget(self._landing)
        self._landing.refresh()

    def _on_new(self, material_uri: str, material_name: str) -> None:
        """Enter the derivation pages (landed with the page set)."""
        logger.info(
            "New bounds derivation requested for %s — derivation pages "
            "pending (task 5)", material_name,
        )

    def refresh(self) -> None:
        self._landing.refresh()


__all__ = ["BoundsDerivationWidget"]
