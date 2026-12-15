"""
SHPB-specific page base — thin subclass of :class:`BaseWizardPage`.

Role
----
Adds two SHPB-specific helpers on top of the domain-agnostic
:class:`BaseWizardPage`: a voltage y-axis label setter (resolves the
``unit:V`` symbol via the plot widget's resolver) and a pulse-label
grid factory used by every page that displays per-pulse-type results.
All generic wizard infrastructure (layout helpers, plot factory, form
save/restore, SHACL validation chain, dialog conveniences) is
inherited.

Ontology Terms
--------------
- ``dyn:hasMaterial`` — the specimen's material, for the warning before
  an export-controlled plot is exported

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.base_wizard_page` — supplies
  :class:`BaseWizardPage`
- :mod:`dynamat.gui.widgets.analysis.shpb.state.analysis_state` —
  the state type pages read / write
"""

from typing import Optional, TYPE_CHECKING

from PyQt6.QtWidgets import QGroupBox, QGridLayout, QLabel

from ....base.base_wizard_page import BaseWizardPage
from ..constants import DYN_NS

if TYPE_CHECKING:
    from ..state.analysis_state import SHPBAnalysisState
    from dynamat.ontology import OntologyManager
    from dynamat.ontology.qudt import QUDTManager


class BaseSHPBPage(BaseWizardPage):
    """
    SHPB-specific page base with pulse-related conveniences.

    Adds two helpers on top of :class:`BaseWizardPage`:
    :meth:`_voltage_ylabel` (set y-axis label to "Voltage (V)" using
    the plot widget's QUDT-aware resolver) and
    :meth:`_create_pulse_labels` (build a 3×2 grid of
    ``{pulse_type → QLabel}`` widgets used by every page that shows
    per-pulse-type results).

    All generic wizard infrastructure (layout helpers, plot factory,
    form save/restore, SHACL validation chain, dialog conveniences)
    is inherited unchanged from :class:`BaseWizardPage`.

    See Also
    --------
    BaseWizardPage : Parent class providing the generic helpers.
    """

    def __init__(
        self,
        state: "SHPBAnalysisState",
        ontology_manager: "OntologyManager",
        qudt_manager: Optional["QUDTManager"] = None,
        parent=None
    ):
        super().__init__(state, ontology_manager, qudt_manager, parent)

    def _plotted_materials(self) -> list[str | None]:
        """The specimen's material; none on an elastic test."""
        return [(self.state.specimen_data or {}).get(f"{DYN_NS}hasMaterial")]

    @staticmethod
    def _voltage_ylabel(plot_widget) -> None:
        """Set y-axis label to 'Voltage (symbol)' using the resolver."""
        if not plot_widget:
            return
        unit_symbol = plot_widget.resolver.resolve_unit_symbol('unit:V')
        plot_widget.set_ylabel(
            f"Voltage ({unit_symbol})" if unit_symbol else "Voltage"
        )

    def _create_pulse_labels(self, title="Results",
                             default_text="Not detected"):
        """Create group box with per-pulse-type result labels.

        Returns:
            Tuple of (group_box, labels_dict) where labels_dict maps
            'incident'/'transmitted'/'reflected' to QLabel widgets.
        """
        group = self._create_group_box(title)
        grid = QGridLayout(group)
        labels = {}
        for row, pulse_type in enumerate(
            ['incident', 'transmitted', 'reflected']
        ):
            grid.addWidget(QLabel(f"{pulse_type.capitalize()}:"), row, 0)
            label = QLabel(default_text)
            label.setStyleSheet("color: gray;")
            labels[pulse_type] = label
            grid.addWidget(label, row, 1)
        return group, labels
