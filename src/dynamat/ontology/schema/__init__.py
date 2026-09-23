"""
Schema module — ontology-to-GUI form metadata.

Role
----
Hosts the dataclasses that describe ontology classes and properties
(:class:`UnitInfo`, :class:`PropertyMetadata`, :class:`ClassMetadata` —
in :mod:`~dynamat.ontology.schema.metadata`) and the builder that
produces them by querying the ontology graph
(:class:`~dynamat.ontology.schema.gui_schema_builder.GUISchemaBuilder`).
Separating the data model from the builder lets GUI consumers import
the metadata types without pulling the SPARQL / QUDT / cache stack
transitively.

Related Modules
---------------
- :mod:`dynamat.ontology` — re-exports the dataclasses and the builder
  at package top level for the shortest public import path
- :mod:`dynamat.gui.core.widget_factory` — consumes
  :class:`PropertyMetadata` to pick widgets
- :mod:`dynamat.gui.builders` — consumes :class:`ClassMetadata` to
  build forms
"""

from .metadata import ClassMetadata, PropertyMetadata, UnitInfo
from .gui_schema_builder import (
    DisplayPropertyEntry,
    GUISchemaBuilder,
    MissingGroupOrderError,
    SchemaBuilderStatistics,
    SchemaBuilderSummary,
    SelectorRoleEntry,
)

__all__ = [
    "ClassMetadata",
    "PropertyMetadata",
    "UnitInfo",
    "GUISchemaBuilder",
    "MissingGroupOrderError",
    "SelectorRoleEntry",
    "DisplayPropertyEntry",
    "SchemaBuilderStatistics",
    "SchemaBuilderSummary",
]
