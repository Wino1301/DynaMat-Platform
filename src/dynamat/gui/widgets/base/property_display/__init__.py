"""
Read-only ontology property display primitives.

Role
----
Provides :class:`PropertyDisplayWidget` for showing a chosen subset of
properties from an ontology individual. Built around
``gui:hasDisplayName`` / ``gui:hasDisplayOrder`` annotations so the
shown list is editable from TTL without code changes. Supports
``follow_links`` for transitive lookups (e.g. show a bar's material
properties by following ``dyn:hasMaterial``).

Ontology Terms
--------------
- ``gui:hasDisplayName`` — drives label resolution
- ``gui:hasDisplayOrder`` — drives row order
- ``dyn:hasMaterial`` — common follow-link target (bar → material
  properties)

Related Modules
---------------
- :mod:`dynamat.ontology.query.domain_queries` — supplies
  :meth:`get_individual_properties_with_labels`, the engine behind
  ontology-driven display
- :mod:`dynamat.gui.widgets.base.entity_selector` — sibling selector
  widget often paired with the property display
"""

from .property_display_config import PropertyDisplayConfig
from .property_display_widget import PropertyDisplayWidget

__all__ = [
    "PropertyDisplayConfig",
    "PropertyDisplayWidget",
]
