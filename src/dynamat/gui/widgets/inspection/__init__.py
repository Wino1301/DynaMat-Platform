"""
TTL Inspect tab — explore saved instance metadata as a navigable RDF graph.

Role
----
Sibling to the numeric Visualize tab.  Where Visualize plots ``raw/`` and
``processed/`` data columns, the Inspect tab renders the saved ``*.ttl``
metadata (specimen + test files) as a subject-grouped tree: blank-node
QuantityValue measurements flatten inline, URI objects resolve against the
in-memory ontology (label + type) and are click-to-navigate, with backlinks,
a raw-Turtle toggle, copy, and filtering layered on top.

Public API
----------
The ``TtlInspectorWidget`` activity widget is *not* re-exported here — it
would pull PyQt6 at package import; import it from
:mod:`~dynamat.gui.widgets.inspection.ttl_inspector_widget` directly.  The
Qt-free data layer is what this package exports:

- discovery / load / index (``ttl_source``):
  :func:`~dynamat.gui.widgets.inspection.ttl_source.discover_ttls`,
  :func:`~dynamat.gui.widgets.inspection.ttl_source.load_graph`,
  :func:`~dynamat.gui.widgets.inspection.ttl_source.build_subject_index`
- graph → tree model (``ttl_model``):
  :func:`~dynamat.gui.widgets.inspection.ttl_model.build_subject_tree`,
  :func:`~dynamat.gui.widgets.inspection.ttl_model.build_activity_tree`,
  :func:`~dynamat.gui.widgets.inspection.ttl_model.build_backlinks`, and the
  node dataclasses (``ObjectRef`` / ``PropertyNode`` / ``SubjectNode`` /
  ``EntityNode`` / ``EntitySection``).

Related Modules
---------------
- :mod:`dynamat.gui.widgets.visualization` — the numeric twin of this
  activity; Visualize plots the data columns, Inspect renders the TTL
- :mod:`dynamat.config` — the data roots the subject index is built over
"""
from __future__ import annotations

from .ttl_model import (
    EntityNode,
    EntitySection,
    ObjectRef,
    PropertyNode,
    SubjectNode,
    build_activity_tree,
    build_backlinks,
    build_subject_tree,
)
from .ttl_source import (
    SpecimenTtls,
    build_subject_index,
    discover_ttls,
    load_graph,
)

__all__ = [
    "ObjectRef",
    "PropertyNode",
    "SubjectNode",
    "EntityNode",
    "EntitySection",
    "SpecimenTtls",
    "build_subject_tree",
    "build_activity_tree",
    "build_backlinks",
    "build_subject_index",
    "discover_ttls",
    "load_graph",
]
