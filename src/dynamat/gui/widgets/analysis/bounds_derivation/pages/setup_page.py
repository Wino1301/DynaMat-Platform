"""Bounds derivation setup page — DQV filters without the bounds preview.

Role
----
Page 1 of the bounds-derivation wizard.  Direct reuse of the
calibration wizard's :class:`DQVSetupPage` — material selector,
manufacturing-method / batch filters, DQV assessment + metric gates, and
the ``dyn:CalibrationConfig`` window-settings form all behave
identically (they populate the same state fields the shared
data-loader worker consumes).  The one structural difference: the
Parameter Bounds preview group is omitted, because this workflow
*authors* the bounds card rather than consuming one.

Ontology Terms
--------------
- ``dyn:CalibrationConfig`` — the window-settings form this page
  populates, shared verbatim with the calibration wizard's setup page

Related Modules
---------------
- :mod:`...strength_model_calibration.pages.dqv_setup_page` — the
  reused base; see it for the filter/gate/config behaviour.
- :mod:`..derivation_wizard` — hosts this page.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QVBoxLayout

from ...strength_model_calibration.pages.dqv_setup_page import DQVSetupPage


class BoundsSetupPage(DQVSetupPage):
    """DQV setup reuse, minus the bounds-preview group.

    See Also
    --------
    dynamat.gui.widgets.analysis.strength_model_calibration.pages.dqv_setup_page.DQVSetupPage
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)
        self.setTitle("Derivation Setup")
        self.setSubTitle(
            "Pick the material and dataset filters the bounds card will "
            "be derived from, and set the data-window parameters."
        )

    def _build_bounds_group(self, parent_layout: QVBoxLayout) -> None:
        """No bounds preview — this activity derives the card."""

    def _update_bounds_display(self, material_uri: str) -> None:
        """No-op: the page carries no bounds table (see class docstring)."""
        self._bounds_material_uri = material_uri
