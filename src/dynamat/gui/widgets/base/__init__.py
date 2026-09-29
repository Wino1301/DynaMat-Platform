"""
GUI base primitives — universal widgets every form, wizard, and dialog composes against.

Role
----
Houses the platform's reusable widget primitives:

* :class:`MeasurementWidget` — shared base of the measurement
  widgets below (unit, data I/O, range, read-only surface)
* :class:`QuantityValueWidget` — value+unit input that produces
  ``qudt:QuantityValue`` BNodes (and its provenance-row cousin
  :class:`ProvenancedQuantityValueWidget`)
* :class:`BoundsQuantityValueWidget` — lower/upper corridor input
  that produces ``dyn:BoundsQuantityValue`` BNodes
  (``qudt:lowerBound`` / ``qudt:upperBound``)
* :class:`EntitySelectorWidget` / :class:`EntitySelectorDialog` —
  searchable picker for ontology individuals (driven by
  ``gui:hasSelectorRole`` annotations)
* :class:`PropertyDisplayWidget` — read-only display of an
  individual's properties (driven by ``gui:hasDisplayName``)
* :class:`RawDataLoaderWidget` — CSV/Excel import with column-to-
  ``dyn:DataSeries`` mapping (driven by ``dyn:hasRawSeries``)
* :class:`BaseWizardPage` — domain-agnostic wizard-page base used by
  both SHPB and strength-model calibration pages

Plotting widgets are a sibling subpackage at
:mod:`dynamat.gui.widgets.plotting` (promoted out of ``base/`` in
Phase 3 of the widgets refactor); import them from there directly.

These primitives are pure presentation. Ontology I/O is delegated to
:class:`~dynamat.ontology.OntologyManager`; RDF serialisation lives in
:mod:`~dynamat.gui.parsers`.

Related Modules
---------------
- :mod:`dynamat.ontology` — domain queries that drive every selector
  and display widget here
- :mod:`dynamat.gui.widgets.plotting` — sibling plotting subpackage
- :mod:`dynamat.gui.builders` — the form builder consumes these
  primitives to assemble class-driven forms
- :mod:`dynamat.gui.widgets.analysis.shared` — Phase 0 wizard
  foundation that the next-generation analysis pathways consume
  alongside :class:`BaseWizardPage`
"""

from .base_wizard_page import BaseWizardPage
from .measurement_widget import MeasurementWidget
from .quantity_value_widget import QuantityValueWidget
from .bounds_quantity_value_widget import BoundsQuantityValueWidget
from .provenanced_quantity_value_widget import (
    ProvenancedQuantityValueWidget,
    SOURCE_CATEGORIES,
)
from .property_display import PropertyDisplayConfig, PropertyDisplayWidget
from .raw_data_loader import RawDataLoaderConfig, RawDataLoaderWidget

# Entity selector components
from .entity_selector import (
    DetailsPanel,
    EntitySelectorConfig,
    EntitySelectorDialog,
    EntitySelectorWidget,
    FilterPanel,
    SelectionMode,
)

__all__ = [
    "BaseWizardPage",
    "MeasurementWidget",
    "QuantityValueWidget",
    "BoundsQuantityValueWidget",
    "ProvenancedQuantityValueWidget",
    "SOURCE_CATEGORIES",
    "PropertyDisplayConfig",
    "PropertyDisplayWidget",
    "RawDataLoaderConfig",
    "RawDataLoaderWidget",
    # Entity selector
    "EntitySelectorConfig",
    "SelectionMode",
    "FilterPanel",
    "DetailsPanel",
    "EntitySelectorWidget",
    "EntitySelectorDialog",
]
