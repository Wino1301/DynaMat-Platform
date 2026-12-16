"""Bounds dataset exploration page — full preview + manual exclusion.

Role
----
Page 2 of the bounds-derivation wizard.  Direct reuse of the
calibration wizard's :class:`DatasetExplorationPage` — Load Data,
manifest table with Include checkboxes, row-highlight, and all three
preview tabs (Stress-Strain, Adiabatic Heating, Loading Windows) with
their "Color by" choice.  The adiabatic and loading-window views earn their place
here too: the T* envelope recorded on the card comes from the same
in-window data they visualise, and the loading windows show exactly
which points the unbounded fit will weight.

Related Modules
---------------
- :mod:`...strength_model_calibration.pages.dataset_exploration_page` —
  the reused base; see it for load / exclusion / highlight behaviour.
- :mod:`..derivation_wizard` — hosts this page.
"""

from __future__ import annotations

from ...strength_model_calibration.pages.dataset_exploration_page import (
    DatasetExplorationPage,
)


class BoundsExplorationPage(DatasetExplorationPage):
    """Dataset exploration reuse — only the subtitle differs.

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
