"""
TTL Inspect tab — explore saved instance metadata as a navigable RDF graph.

Sibling to the numeric Visualize tab.  Where Visualize plots ``raw/`` and
``processed/`` data columns, the Inspect tab renders the saved ``*.ttl``
metadata (specimen + test files) as a subject-grouped tree: blank-node
QuantityValue measurements flatten inline, URI objects resolve against the
in-memory ontology (label + type) and are click-to-navigate, with backlinks,
a raw-Turtle toggle, copy, and filtering layered on top.

Public API
----------
- :class:`~dynamat.gui.widgets.inspection.ttl_inspector_widget.TtlInspectorWidget`
  — the activity widget (added in Phase 2).
- :func:`~dynamat.gui.widgets.inspection.ttl_source.discover_ttls`,
  :func:`~dynamat.gui.widgets.inspection.ttl_source.load_graph`
- :func:`~dynamat.gui.widgets.inspection.ttl_model.build_subject_tree`,
  :func:`~dynamat.gui.widgets.inspection.ttl_model.build_backlinks`
"""
from __future__ import annotations

from .ttl_model import (
    ObjectRef,
    PropertyNode,
    SubjectNode,
    build_backlinks,
    build_subject_tree,
)
from .ttl_source import SpecimenTtls, discover_ttls, load_graph

__all__ = [
    "ObjectRef",
    "PropertyNode",
    "SubjectNode",
    "SpecimenTtls",
    "build_backlinks",
    "build_subject_tree",
    "discover_ttls",
    "load_graph",
]
