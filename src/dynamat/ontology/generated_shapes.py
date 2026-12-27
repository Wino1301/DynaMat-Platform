"""Generate SHACL shapes from T-Box annotations: storage unit and value roles.

Role
----
``dyn:hasUnit`` on a measurement property is the property's canonical
**storage unit**: every ``qudt:QuantityValue`` stored on the property
uses it, whatever unit the form displayed while it was typed (display
units are presentation only; ``rdf_core.create_quantity_value``
normalises on write), and so does every ``dyn:BoundsQuantityValue``
corridor (``rdf_core.create_bounds_quantity_value``).  The property's
``qudt:hasQuantityKind`` is likewise the kind every stored value
declares.  This module turns those
two T-Box annotations into plain SHACL node shapes, one per annotated
property, so the save gate enforces them with the rest of the shapes
and any SHACL tool can apply them to an exported graph.

The value-role annotations get the same treatment
(:func:`build_value_role_shapes`): ``dyn:hasValueRole`` and
``dyn:hasValueRoleOrder`` say which roles (``dyn:SpecifiedValue`` /
``dyn:MeasuredValue`` / ``dyn:DeterminedValue``) a property's values can
play, and the generated shapes refuse any other.

The shapes are generated, not written: the T-Box is the only copy of
which unit a property stores and which roles it holds, so a new
measurement property is covered the moment it is annotated.  :class:`InputContract` merges them into
its shapes graph once per contract (see
:meth:`InputContract._get_shapes_graph`); they are never added to the
ontology graph itself, where form-building code reads shapes.

Ontology Terms
--------------
- ``dyn:hasUnit`` — storage unit annotation (``"unit:MilliM"`` literal
  or IRI), expanded to the full QUDT unit IRI
- ``qudt:hasQuantityKind`` — the property's quantity kind
- ``qudt:QuantityValue`` / ``dyn:BoundsQuantityValue`` / ``qudt:unit``
  — the stored nodes (a point value, a corridor) and the predicate each
  shape constrains
- ``sh:targetObjectsOf`` / ``sh:or`` / ``sh:not`` / ``sh:class`` /
  ``sh:in`` — the SHACL Core terms the shapes use
- ``dyn:hasValueRole`` / ``dyn:hasValueRoleOrder`` — a property's entry
  role and the roles it holds
- ``dyn:SpecifiedValue`` / ``dyn:MeasuredValue`` / ``dyn:DeterminedValue``
  — the role classes the role shapes test with ``sh:class``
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
- :mod:`dynamat.ontology.value_roles` — the role vocabulary and
  :func:`~dynamat.ontology.value_roles.role_order`

Notes
-----
Each shape targets the objects of its property and, through ``sh:or``,
accepts three kinds of node: one that is neither a ``qudt:QuantityValue``
nor a ``dyn:BoundsQuantityValue`` (a literal on a spinbox property); a
``qudt:QuantityValue`` with exactly the annotated ``qudt:unit`` and
``qudt:hasQuantityKind`` (``sh:in`` with one member; their presence and
cardinality are ``dyn:QuantityValueShape``'s job); and a
``dyn:BoundsQuantityValue`` that carries them too (``sh:minCount 1``
here, since ``dyn:BoundsQuantityValueShape`` leaves both optional for an
unannotated corridor).  A dimensionless corridor therefore states
``unit:UNITLESS``, as a dimensionless point value does: until 2026-12-25
a corridor was let through whatever it stated, and the bounds cards
stored theirs with no unit, A and B included, which every reader takes
to be MPa.  ``sh:class`` runs under ``inference='none'`` against the
node's own ``rdf:type``, which every writer asserts.

Public API
----------
- :func:`build_unit_conformance_shapes`
- :func:`build_value_role_shapes`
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

# The stored value nodes a unit shape checks: a point value and a corridor.
_VALUE_CLASSES = (_QUDT.QuantityValue, _DYN.BoundsQuantityValue)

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
            sh:or ( [ sh:not [ sh:or ( [ sh:class qudt:QuantityValue ]
                                       [ sh:class dyn:BoundsQuantityValue ] ) ] ]
                    [ sh:class qudt:QuantityValue ;
                      sh:property [ sh:path qudt:unit ; sh:in ( unit:MilliM ) ] ,
                                  [ sh:path qudt:hasQuantityKind ; sh:in ( qkdv:Length ) ] ]
                    [ sh:class dyn:BoundsQuantityValue ;
                      sh:property [ sh:path qudt:unit ; sh:in ( unit:MilliM ) ; sh:minCount 1 ] ,
                                  [ sh:path qudt:hasQuantityKind ; sh:in ( qkdv:Length ) ;
                                    sh:minCount 1 ] ] ) .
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

        neither, either, typed = BNode(), BNode(), BNode()
        shapes.add((neither, SH["not"], either))
        Collection(shapes, typed, [_of_class(shapes, cls) for cls in _VALUE_CLASSES])
        shapes.add((either, SH["or"], typed))

        alternatives = BNode()
        Collection(shapes, alternatives, [
            neither,
            # A point value's unit and kind are required by dyn:QuantityValueShape.
            _stated_in(shapes, _QUDT.QuantityValue, unit, kind, required=False),
            _stated_in(shapes, _DYN.BoundsQuantityValue, unit, kind, required=True),
        ])
        shapes.add((shape, SH["or"], alternatives))
    return shapes


def _of_class(shapes: Graph, cls: URIRef) -> BNode:
    """An anonymous shape: the node is typed *cls*."""
    node = BNode()
    shapes.add((node, SH["class"], cls))
    return node


def _stated_in(
    shapes: Graph, cls: URIRef, unit: URIRef | None, kind: URIRef | None, *, required: bool,
) -> BNode:
    """An anonymous shape: a *cls* node stated in *unit* and *kind*, which it must carry if *required*."""
    node = _of_class(shapes, cls)
    for path, expected in ((_QUDT.unit, unit), (_QUDT.hasQuantityKind, kind)):
        if expected is None:
            continue
        constraint, members = BNode(), BNode()
        shapes.add((node, SH.property, constraint))
        shapes.add((constraint, SH.path, path))
        Collection(shapes, members, [expected])
        shapes.add((constraint, SH["in"], members))
        if required:
            shapes.add((constraint, SH.minCount, Literal(1)))
    return node


def build_value_role_shapes(ontology_graph: Graph) -> Graph:
    """
    Build the role shape of every property annotated with a value role.

    ``gen:role_<local name>`` targets the property's objects and refuses
    a value typed with a role the property does not hold
    (``dyn:hasValueRoleOrder``, else the single ``dyn:hasValueRole``).
    A property that holds all three roles gets none.  An untyped value
    (written before roles) passes.

    How many values a property holds is not a role matter and is left to
    the property's own definition: ``owl:FunctionalProperty`` (one in
    all), ``dyn:OperatorValueShape`` (one per source for an SHPB
    analysis choice), the consensus runner (one Consensus rise time per
    bar system, so one shaper can hold several determined values).

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Graph holding the property definitions.

    Returns
    -------
    rdflib.Graph
        The generated shapes (empty when no property is annotated).

    Examples
    --------
    For ``dyn:hasPulsePoints`` (roles Specified then Determined)::

        gen:role_hasPulsePoints a sh:NodeShape ;
            sh:targetObjectsOf dyn:hasPulsePoints ;
            sh:not [ sh:class dyn:MeasuredValue ] .
    """
    from dynamat.ontology.value_roles import ROLE_CLASSES, ROLES, role_order

    shapes = Graph()
    shapes.bind("sh", SH)
    shapes.bind("gen", GENERATED_SHAPES_NS)
    annotated = sorted(p for p in set(ontology_graph.subjects(_DYN.hasValueRole, None))
                       if isinstance(p, URIRef))
    for prop in annotated:
        local = NamespaceManager.extract_local_name(str(prop))
        allowed = role_order(ontology_graph, prop)
        if not allowed:
            logger.warning("dyn:%s has a dyn:hasValueRole that is not a role class; "
                           "no role shape generated for it", local)
            continue
        refused = [r for r in ROLES if r not in allowed]
        if refused:
            shape = GENERATED_SHAPES_NS[f"role_{local}"]
            shapes.add((shape, RDF.type, SH.NodeShape))
            shapes.add((shape, SH.targetObjectsOf, prop))
            shapes.add((shape, SH.severity, SH.Violation))
            shapes.add((shape, RDFS.comment, Literal(
                f"Generated from the dyn:hasValueRole / dyn:hasValueRoleOrder annotations "
                f"of dyn:{local}; do not edit, annotate the property instead.")))
            shapes.add((shape, SH.message, Literal(
                f"A value on dyn:{local} plays one of its roles ({', '.join(allowed)}); "
                f"it is typed {' or '.join(refused)}.")))
            inner = BNode()
            shapes.add((shape, SH["not"], inner))
            if len(refused) == 1:
                shapes.add((inner, SH["class"], ROLE_CLASSES[refused[0]]))
            else:
                members = []
                for role in refused:
                    member = BNode()
                    shapes.add((member, SH["class"], ROLE_CLASSES[role]))
                    members.append(member)
                alternatives = BNode()
                Collection(shapes, alternatives, members)
                shapes.add((inner, SH["or"], alternatives))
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
        f"A value or corridor on dyn:{local} must be stored {' and '.join(parts)}. "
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
