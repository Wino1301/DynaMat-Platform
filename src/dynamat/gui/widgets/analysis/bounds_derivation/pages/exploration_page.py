"""Bounds dataset exploration page — stress-strain preview + manual exclusion.

Page 2 of the bounds-derivation wizard.  Direct reuse of the
calibration wizard's :class:`DatasetExplorationPage` — Load Data,
manifest table with Include checkboxes, row-highlight — trimmed to the
single Stress-Strain (rate) preview tab: the adiabatic-heating and
loading-window views serve training diagnostics the derivation does not
need (per the agreed page flow — "only the stress-strain (rate) plot").

Related Modules
---------------
- :mod:`...strength_model_calibration.pages.dataset_exploration_page` —
  the reused base; see it for load / exclusion / highlight behaviour.
- :mod:`..derivation_wizard` — hosts this page.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QTabWidget

from ...strength_model_calibration.pages.dataset_exploration_page import (
    DatasetExplorationPage,
)


class BoundsExplorationPage(DatasetExplorationPage):
    """Dataset exploration reuse, trimmed to the stress-strain tab.

    See Also
    --------
    dynamat.gui.widgets.analysis.strength_model_calibration.pages.dataset_exploration_page.DatasetExplorationPage
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)
        self.setSubTitle(
            "Load the tests under the filters from the previous page and "
            "hand-exclude any the corridor evidence should not include."
        )

    def _setup_ui(self) -> None:
        super()._setup_ui()
        # Drop the two training-diagnostic tabs, keeping only
        # Stress-Strain (tab 0).  ``_render_plots`` reads the plot dict
        # with ``.get`` per tab, so popping the entries cleanly disables
        # those render paths.
        for key in ("adiabatic", "loading_windows"):
            self._plots.pop(key, None)
            self._legends.pop(key, None)
        tabs = self.findChild(QTabWidget)
        if tabs is not None:
            while tabs.count() > 1:
                widget = tabs.widget(tabs.count() - 1)
                tabs.removeTab(tabs.count() - 1)
                if widget is not None:
                    widget.deleteLater()
