"""
Reusable entity-selector primitives — embedded widget + modal dialog.

Role
----
Composable picker for ontology individuals: a sortable table fed by
SPARQL filtering, optional details panel, and filter dropdowns
populated from the ontology. Driven by ``gui:hasSelectorRole``
annotations on properties — change the TTL annotations and the
selector reflows without code changes.

Two consumption patterns:

* **Embedded** (:class:`EntitySelectorWidget`) — drop into a wizard
  page, form, or panel
* **Modal** (:class:`EntitySelectorDialog`) — quick "load existing"
  prompt; static :meth:`EntitySelectorDialog.select_entity` handles
  the open / accept / cancel cycle in one call

Ontology Terms
--------------
- ``gui:hasSelectorRole`` — drives the column / detail / filter split
- ``gui:hasDisplayName`` — supplies human-readable column and field
  labels
- Whatever class URI the caller passes (e.g. ``dyn:Specimen``,
  ``dyn:IncidentBar``) — the table's target class

Related Modules
---------------
- :mod:`dynamat.ontology.query.instance_query` — supplies the
  :class:`InstanceQueryBuilder` consumed for filtering
- :mod:`dynamat.gui.widgets.base.property_display` — sibling
  read-only display widget often paired with the selector
"""

from .details_panel import DetailsPanel
from .entity_selector_config import EntitySelectorConfig, SelectionMode
from .entity_selector_dialog import EntitySelectorDialog
from .entity_selector_widget import EntitySelectorWidget
from .filter_panel import FilterPanel

__all__ = [
    "EntitySelectorConfig",
    "SelectionMode",
    "FilterPanel",
    "DetailsPanel",
    "EntitySelectorWidget",
    "EntitySelectorDialog",
]
