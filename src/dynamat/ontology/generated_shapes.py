"""Generate SHACL shapes from T-Box annotations: the canonical storage unit.

Role
----
``dyn:hasUnit`` on a measurement property is the property's canonical
**storage unit**: every ``qudt:QuantityValue`` stored on the property
uses it, whatever unit the form displayed while it was typed (display
units are presentation only; ``rdf_core.create_quantity_value``
normalises on write).  The property's ``qudt:hasQuantityKind`` is
likewise the kind every stored value declares.  This module turns those
two T-Box annotations into plain SHACL node shapes, one per annotated
property, so the save gate enforces them with the rest of the shapes
and any SHACL tool can apply them to an exported graph.

The shapes are generated, not written: the T-Box is the only copy of
which unit a property stores, so a new measurement property is covered
the moment it is annotated.  :class:`InputContract` merges them into
its shapes graph once per contract (see
:meth:`InputContract._get_shapes_graph`); they are never added to the
ontology graph itself, where form-building code reads shapes.

Ontology Terms
--------------
- ``dyn:hasUnit`` — storage unit annotation (``"unit:MilliM"`` literal
  or IRI), expanded to the full QUDT unit IRI
- ``qudt:hasQuantityKind`` — the property's quantity kind
- ``qudt:QuantityValue`` / ``qudt:unit`` — the stored node and the
  predicate each shape constrains
- ``sh:targetObjectsOf`` / ``sh:or`` / ``sh:not`` / ``sh:class`` /
  ``sh:in`` — the SHACL Core terms the shapes use
- ``sh:Violation`` — severity of every generated shape

Related Modules
---------------
- :mod:`dynamat.ontology.input_contract` — merges the shapes into the
  save gate's shapes graph
- :mod:`dynamat.gui.parsers.rdf_core` — ``create_quantity_value``, the
  writer that normalises to the storage unit (and refuses to store a
  value it cannot normalise)
- :mod:`dynamat.ontology.core.namespace_manager` — ``unit:`` /
  ``qkdv:`` expansion

Notes
-----
Each shape targets the objects of its property and accepts a node that
is not a ``qudt:QuantityValue`` (a literal on a spinbox property, a
``dyn:BoundsQuantityValue`` corridor) through ``sh:or``; a
``qudt:QuantityValue`` must carry exactly the annotated ``qudt:unit``
and ``qudt:hasQuantityKind`` (``sh:in`` with one member; presence and
cardinality are ``dyn:QuantityValueShape``'s job).  ``sh:class`` runs
under ``inference='none'`` against the node's own ``rdf:type``, which
every writer asserts.

Public API
----------
- :func:`build_unit_conformance_shapes`
- :func:`storage_unit_annotations`
- :data:`GENERATED_SHAPES_NS`
"""

from __future__ import annotations

import logging

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS

from dynamat.ontology.core.namespace_manager import NamespaceManager

logger = logging.getLogger(__name__)

SH = Namespace("http://www.w3.org/ns/shacl#")
_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_QUDT = Namespace("http://qudt.org/schema/qudt/")

# rdf:type values that make an annotated subject a property definition.
_PROPERTY_TYPES = (OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property)

#: Namespace of generated shapes, kept apart from ``dyn:`` so no
#: generated term is mistaken for an ontology term.
GENERATED_SHAPES_NS = Namespace("https://dynamat.utep.edu/ontology/generated#")


def storage_unit_annotations(
    ontology_graph: Graph,
) -> dict[URIRef, tuple[URIRef | None, URIRef | None]]:
    """
    Collect each measurement property's storage unit and quantity kind.

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Graph holding the property definitions.

    Returns
    -------
    dict of URIRef to tuple of (URIRef or None, URIRef or None)
        Property -> ``(dyn:hasUnit, qudt:hasQuantityKind)`` as full
        IRIs, for every property with at least one of the two.  An
        annotation that does not expand to an IRI is dropped with a
        warning.
    """
    annotated = set(ontology_graph.subjects(_DYN.hasUnit, None)) | set(
        ontology_graph.subjects(_QUDT.hasQuantityKind, None)
    )
    # Only declared properties: data series and other individuals carry
    # qudt:hasQuantityKind too, and are not storage-unit annotations.
    properties = {
        s for s in annotated
        if isinstance(s, URIRef)
        and any((s, RDF.type, t) in ontology_graph for t in _PROPERTY_TYPES)
    }
    result: dict[URIRef, tuple[URIRef | None, URIRef | None]] = {}
    for prop in sorted(properties):
        unit = _expand(ontology_graph, ontology_graph.value(prop, _DYN.hasUnit), prop)
        kind = _expand(ontology_graph, ontology_graph.value(prop, _QUDT.hasQuantityKind), prop)
        if unit is not None or kind is not None:
            result[prop] = (unit, kind)
    return result


def build_unit_conformance_shapes(ontology_graph: Graph) -> Graph:
    """
    Build one SHACL node shape per property annotated with a storage unit.

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Graph holding the property definitions (``dyn:hasUnit`` /
        ``qudt:hasQuantityKind`` annotations).

    Returns
    -------
    rdflib.Graph
        The generated shapes (empty when no property is annotated).
        Shape IRIs are ``GENERATED_SHAPES_NS["unit_<local name>"]``.

    Examples
    --------
    For ``dyn:hasOriginalDiameter`` (``dyn:hasUnit "unit:MilliM"``,
    ``qudt:hasQuantityKind qkdv:Length``)::

        gen:unit_hasOriginalDiameter a sh:NodeShape ;
            sh:targetObjectsOf dyn:hasOriginalDiameter ;
            sh:severity sh:Violation ;
            sh:message "..." ;
            sh:or ( [ sh:not [ sh:class qudt:QuantityValue ] ]
                    [ sh:property [ sh:path qudt:unit ; sh:in ( unit:MilliM ) ] ,
                                  [ sh:path qudt:hasQuantityKind ; sh:in ( qkdv:Length ) ] ] ) .
    """
    shapes = Graph()
    shapes.bind("sh", SH)
    shapes.bind("gen", GENERATED_SHAPES_NS)
    for prop, (unit, kind) in storage_unit_annotations(ontology_graph).items():
        local = NamespaceManager.extract_local_name(str(prop))
        shape = GENERATED_SHAPES_NS[f"unit_{local}"]
        shapes.add((shape, RDF.type, SH.NodeShape))
        shapes.add((shape, SH.targetObjectsOf, prop))
        shapes.add((shape, SH.severity, SH.Violation))
        shapes.add((shape, RDFS.comment, Literal(
            f"Generated from the dyn:hasUnit / qudt:hasQuantityKind annotations of "
            f"dyn:{local}; do not edit, annotate the property instead."
        )))
        shapes.add((shape, SH.message, Literal(_message(local, unit, kind))))

        not_qv, not_inner = BNode(), BNode()
        shapes.add((not_qv, SH["not"], not_inner))
        shapes.add((not_inner, SH["class"], _QUDT.QuantityValue))

        conforming = BNode()
        for path, expected in ((_QUDT.unit, unit), (_QUDT.hasQuantityKind, kind)):
            if expected is None:
                continue
            constraint, members = BNode(), BNode()
            shapes.add((conforming, SH.property, constraint))
            shapes.add((constraint, SH.path, path))
            Collection(shapes, members, [expected])
            shapes.add((constraint, SH["in"], members))

        alternatives = BNode()
        Collection(shapes, alternatives, [not_qv, conforming])
        shapes.add((shape, SH["or"], alternatives))
    return shapes


def _expand(graph: Graph, value: object, prop: URIRef) -> URIRef | None:
    """Expand a ``"unit:X"`` / ``"dyn:X"`` literal or IRI to a full IRI."""
    if value is None:
        return None
    if isinstance(value, URIRef):
        return value
    text = NamespaceManager.normalize_qudt_uri(str(value))
    if "://" in text:
        return URIRef(text)
    try:
        return URIRef(graph.namespace_manager.expand_curie(text))
    except ValueError:
        logger.warning("Cannot expand %r on %s to an IRI; no unit shape generated for it",
                       str(value), prop)
        return None


def _message(local: str, unit: URIRef | None, kind: URIRef | None) -> str:
    """Result message naming what the property stores."""
    parts = []
    if unit is not None:
        parts.append(f"in its storage unit {_curie(unit)} (dyn:hasUnit)")
    if kind is not None:
        parts.append(f"with quantity kind {_curie(kind)}")
    return (
        f"A qudt:QuantityValue on dyn:{local} must be stored {' and '.join(parts)}. "
        f"Display units are presentation only; convert the value before saving."
    )


def _curie(iri: URIRef) -> str:
    """Prefixed display form of a QUDT / dyn IRI."""
    text = str(iri)
    for base, prefix in (
        ("http://qudt.org/vocab/unit/", "unit:"),
        ("http://qudt.org/vocab/quantitykind/", "qkdv:"),
        (str(_DYN), "dyn:"),
    ):
        if text.startswith(base):
            return prefix + text[len(base):]
    return text
