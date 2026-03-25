"""
DynaMat Platform - Entity Selector Module
Reusable components for selecting ontology entity instances

This module provides a composable entity selection system that can be
used both as an embedded widget and as a modal dialog.

Components:
    EntitySelectorConfig: Configuration dataclass for the widget
    SelectionMode: Enum for single/multiple selection
    FilterPanel: Composable filter dropdown panel
    DetailsPanel: Composable details display panel
    EntitySelectorWidget: Core embeddable widget
    EntitySelectorDialog: Modal dialog wrapper

Example - Embedded Widget (ontology-driven):
    from dynamat.gui.widgets.base.entity_selector import (
        EntitySelectorConfig, EntitySelectorWidget
    )

    # Properties, labels, and roles are read from gui:hasSelectorRole
    # annotations in the ontology — no hardcoded property lists needed.
    config = EntitySelectorConfig.from_ontology(
        class_uri="https://dynamat.utep.edu/ontology#Specimen",
        ontology_manager=om,
        show_details_panel=True,
    )

    selector = EntitySelectorWidget(config, query_builder=qb, ontology_manager=om)
    selector.entity_selected.connect(self._on_entity_selected)
    layout.addWidget(selector)

Example - Modal Dialog (ontology-driven):
    from dynamat.gui.widgets.base.entity_selector import (
        EntitySelectorConfig, EntitySelectorDialog
    )

    config = EntitySelectorConfig.from_ontology(
        class_uri="https://dynamat.utep.edu/ontology#Specimen",
        ontology_manager=om,
    )

    data = EntitySelectorDialog.select_entity(
        config=config,
        query_builder=qb,
        title="Load Specimen",
        parent=self
    )
    if data:
        self.load_specimen(data)
"""

from .entity_selector_config import EntitySelectorConfig, SelectionMode
from .filter_panel import FilterPanel
from .details_panel import DetailsPanel
from .entity_selector_widget import EntitySelectorWidget
from .entity_selector_dialog import EntitySelectorDialog

__all__ = [
    'EntitySelectorConfig',
    'SelectionMode',
    'FilterPanel',
    'DetailsPanel',
    'EntitySelectorWidget',
    'EntitySelectorDialog',
]
