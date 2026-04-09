"""Base class for SHPB Analysis Wizard pages.

Thin subclass of BaseWizardPage adding SHPB-specific helpers
(pulse labels and voltage axis formatting).

All generic wizard functionality (layout, forms, SHACL validation,
progress, dialogs) lives in BaseWizardPage.
"""

from typing import Optional, TYPE_CHECKING

from PyQt6.QtWidgets import QGroupBox, QGridLayout, QLabel

from ...base.base_wizard_page import BaseWizardPage

if TYPE_CHECKING:
    from ..state.analysis_state import SHPBAnalysisState
    from ....ontology import OntologyManager
    from ....ontology.qudt import QUDTManager


class BaseSHPBPage(BaseWizardPage):
    """SHPB-specific base page with pulse-related helpers.

    Inherits all generic wizard page functionality from BaseWizardPage.
    Adds:
    - _voltage_ylabel(): Set y-axis label using QUDT unit resolution
    - _create_pulse_labels(): Create incident/transmitted/reflected label grid
    """

    def __init__(
        self,
        state: "SHPBAnalysisState",
        ontology_manager: "OntologyManager",
        qudt_manager: Optional["QUDTManager"] = None,
        parent=None
    ):
        super().__init__(state, ontology_manager, qudt_manager, parent)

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
