"""
Shared RDF plumbing for converting GUI/Python values into TTL triples.

Role
----
Single source of truth for the low-level mechanics of turning form data
into RDF.  Every writer in :mod:`dynamat.gui.parsers`
(:class:`InstanceWriter`, :class:`IndividualWriter`) delegates URI
resolution, scalar value coercion, ``qudt:QuantityValue`` blank
nodes, DQV/Bounds BNodes, graph serialisation, and SHACL validation
graph construction to the helpers defined here.  Centralising the
plumbing keeps the two workflow layers thin and guarantees that
specimen, test, and catalog TTLs speak the same dialect.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — blank-node pattern for every measurement;
  built by :func:`create_quantity_value`.
- ``dyn:BoundsQuantityValue`` — class of the lower/upper corridor
  blank node (a sibling of ``qudt:QuantityValue``, not a subclass);
  built by :func:`create_bounds_quantity_value`.
- ``qudt:numericValue``, ``qudt:unit``, ``qudt:hasQuantityKind``,
  ``qudt:standardUncertainty``, ``qudt:lowerBound``, ``qudt:upperBound``
  — predicates on the QV / Bounds BNodes.
- ``dyn:hasUnit`` — property annotation used to normalise a user-entered
  measurement to the canonical storage unit.
- ``dqv:QualityMeasurement``, ``dqv:Metric``, ``dqv:isMeasurementOf``,
  ``dqv:value``, ``dqv:computedOn`` — DQV pattern built by
  :func:`create_quality_measurement`.
- ``dqv:QualityCertificate``, ``oa:hasTarget``, ``oa:hasBody``,
  ``oa:motivatedBy`` — annotation pattern built by
  :func:`create_quality_certificate`.
- ``dc:source``, ``prov:wasGeneratedBy`` — provenance predicates
  optionally attached to QV blank nodes.  ``dc:`` here is DCMI Terms
  (``http://purl.org/dc/terms/``), not DC Elements 1.1.

Related Modules
---------------
- :mod:`dynamat.gui.parsers.instance_writer` — consumes
  :func:`add_value_to_graph`, :func:`save_graph`,
  :func:`validate_graph`, and all BNode builders.
- :mod:`dynamat.ontology.input_contract` — the SHACL engine behind
  :func:`validate_graph` (:func:`get_cached_contract`,
  :func:`augment_with_external_types`).
- :mod:`dynamat.gui.parsers.individual_writer` — same consumers plus
  :func:`remove_bnode_tree` for append-mode edits.
- :mod:`dynamat.ontology.core.namespace_manager` — supplies the
  :class:`NamespaceManager` passed through every helper for prefix
  resolution.
- :mod:`dynamat.ontology.qudt.qudt_converter` — backs the cached
  :func:`_get_qv_converter` used to normalise QV values to each
  property's ``dyn:hasUnit``.
- :mod:`dynamat.ontology.types` — source of :class:`QuantityValueDict`,
  the input shape accepted by :func:`create_quantity_value`.
- :mod:`dynamat.ontology.query.instance_query_builder` — reader
  counterpart that produces the same :class:`QuantityValueDict` shape
  these writers consume.
- :mod:`dynamat.ontology.turtle_text` — finds the statement and object
  spans :func:`add_triple` / :func:`remove_triple` edit in place.

Notes
-----
- The ``_FALLBACK_NS`` dict exists only for callers that hand a
  ``None`` namespace manager (standalone scripts, unit tests).
  Production paths always pass the platform-wide ``NamespaceManager``.
- ``_qv_converter`` is a process-wide lazy singleton — the first
  :func:`create_quantity_value` call with a unit mismatch pays the
  load cost of :class:`QUDTManager`, subsequent calls hit the cache.
- :func:`save_graph` post-processes the rdflib Turtle output with a
  regex to annotate bare decimal literals with ``^^xsd:double``.  This
  is a workaround for rdflib emitting ``xsd:decimal`` by default — the
  downstream SHACL shapes and numeric-column loaders expect
  ``xsd:double``.  Inputs built via :class:`Literal` with an explicit
  datatype bypass this path.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Collection
from datetime import date, datetime
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import OWL, RDF, RDFS, XSD
from rdflib.plugins.serializers.turtle import TurtleSerializer

from ...ontology import turtle_text, value_roles
from ...ontology.core.precision import round_significant
from ...ontology.types import QuantityValueDict

if TYPE_CHECKING:
    from ...ontology.core.namespace_manager import NamespaceManager

logger = logging.getLogger(__name__)

# Cached QUDTConverter for QuantityValue normalisation at write time.
# Lazily built on first normalisation call; see module Notes.
_qv_converter = None


def _get_qv_converter():
    """Return a cached :class:`QUDTConverter` for QV unit normalisation."""
    global _qv_converter
    if _qv_converter is None:
        from dynamat.ontology.qudt import QUDTConverter, QUDTManager
        qm = QUDTManager()
        qm.load()
        _qv_converter = QUDTConverter(qm)
    return _qv_converter


# ──────────────────── Fallback Namespaces ─────────────────────
# Used when no NamespaceManager is available (tests, standalone scripts).
_FALLBACK_NS: dict[str, Namespace] = {
    'dyn': Namespace("https://dynamat.utep.edu/ontology#"),
    'gui': Namespace("https://dynamat.utep.edu/ontology/gui#"),
    'qudt': Namespace("http://qudt.org/schema/qudt/"),
    'unit': Namespace("http://qudt.org/vocab/unit/"),
    'qkdv': Namespace("http://qudt.org/vocab/quantitykind/"),
    'prov': Namespace("http://www.w3.org/ns/prov#"),
    # DCMI Terms — matches the platform `dc` binding (NamespaceManager
    # binds dc -> http://purl.org/dc/terms/) and the @prefix dc: line at
    # the top of every catalog TTL.  DC Elements 1.1 ('dce') is retained
    # below for any legacy caller, but the platform's own provenance
    # triples (dc:source on QV BNodes) live under DC Terms.
    'dc': Namespace("http://purl.org/dc/terms/"),
    'dce': Namespace("http://purl.org/dc/elements/1.1/"),
    'dqv': Namespace("http://www.w3.org/ns/dqv#"),
    'oa': Namespace("http://www.w3.org/ns/oa#"),
    'skos': Namespace("http://www.w3.org/2004/02/skos/core#"),
}


def _ns(prefix: str, ns_manager: NamespaceManager | None = None) -> Namespace:
    """Return a :class:`Namespace` for *prefix*, preferring *ns_manager*."""
    if ns_manager is not None:
        try:
            return ns_manager.get_namespace(prefix)
        except KeyError:
            pass
    return _FALLBACK_NS.get(prefix, Namespace("https://dynamat.utep.edu/ontology#"))


def _known_prefixes(ns_manager: NamespaceManager | None) -> set[str]:
    """Return the set of registered prefix strings."""
    if ns_manager is not None:
        return set(ns_manager.namespaces.keys())
    return set(_FALLBACK_NS.keys())


def _looks_like_prefixed_uri(value: str, ns_manager: NamespaceManager | None) -> bool:
    """Return ``True`` iff *value* is a full URL or a ``prefix:local`` form."""
    if value.startswith(("http://", "https://")):
        return True
    if ":" not in value:
        return False
    prefix = value.split(":", 1)[0]
    return prefix in _known_prefixes(ns_manager)


# ──────────────────── Namespace Setup ─────────────────────────

def setup_namespaces(graph: Graph, ns_manager: NamespaceManager | None = None) -> None:
    """
    Bind every registered prefix onto *graph*.

    Delegates to :meth:`NamespaceManager.setup_graph_namespaces` when
    a manager is supplied; otherwise binds the fallback prefix set.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to bind prefixes onto.
    ns_manager : NamespaceManager, optional
        Platform-wide namespace registry.  Pass ``None`` only in
        standalone scripts or tests.
    """
    if ns_manager is not None:
        ns_manager.setup_graph_namespaces(graph)
        return
    for prefix, ns in _FALLBACK_NS.items():
        graph.bind(prefix, ns)
    graph.bind("rdf", RDF)
    graph.bind("rdfs", RDFS)
    graph.bind("owl", OWL)
    graph.bind("xsd", XSD)


# ──────────────────── URI Resolution ──────────────────────────

def resolve_uri(uri_string: str, ns_manager: NamespaceManager | None = None) -> URIRef:
    """
    Resolve a prefixed or full URI string to a :class:`URIRef`.

    Full ``http(s)://`` URIs pass through unchanged.  Prefixed forms
    (``'dyn:Specimen'``, ``'unit:MilliM'``) expand via the supplied
    manager or the fallback registry.  Bare local names default to the
    ``dyn:`` namespace.

    Parameters
    ----------
    uri_string : str
        Full URI, ``prefix:local`` form, or bare local name.
    ns_manager : NamespaceManager, optional
        Platform-wide namespace registry.

    Returns
    -------
    rdflib.URIRef
        Resolved URI reference.
    """
    if ns_manager is not None:
        return ns_manager.resolve_prefixed_uri(uri_string)

    if uri_string.startswith("http"):
        return URIRef(uri_string)
    if ":" in uri_string:
        prefix, local = uri_string.split(":", 1)
        ns = _FALLBACK_NS.get(prefix)
        if ns is not None:
            return URIRef(ns[local])
        return URIRef(uri_string)
    return URIRef(_FALLBACK_NS['dyn'][uri_string])


def _unit_key(unit: str, ns_manager: NamespaceManager | None) -> str:
    """Full-URI form of a unit (``'unit:MilliM'`` and its IRI compare equal)."""
    return str(resolve_uri(str(unit), ns_manager))


def create_instance_uri(
    instance_id: str, ns_manager: NamespaceManager | None = None,
) -> URIRef:
    """
    Build a :class:`URIRef` for an instance from its identifier.

    Spaces and hyphens are replaced with underscores so the local name
    is a valid Turtle identifier.

    Parameters
    ----------
    instance_id : str
        Human identifier (e.g. ``'DYNML-A356-0001'``).
    ns_manager : NamespaceManager, optional
        Namespace registry; used to resolve the ``dyn:`` prefix.

    Returns
    -------
    rdflib.URIRef
        URI rooted in the ``dyn:`` namespace.
    """
    clean_id = instance_id.replace(" ", "_").replace("-", "_")
    dyn = _ns('dyn', ns_manager)
    return URIRef(dyn[clean_id])


# ──────────────────── Value Conversion ────────────────────────

def convert_to_rdf_value(
    value: Any, ns_manager: NamespaceManager | None = None,
) -> URIRef | Literal:
    """
    Convert a Python/form scalar to an RDF :class:`URIRef` or :class:`Literal`.

    Dispatches on Python type: strings that look like URIs become
    URIRefs, ISO date / datetime strings become typed literals, and
    other primitives map to their XSD equivalent.  Measurement dicts
    (``{'value': …, 'unit': …}``) are **not** handled here — use
    :func:`create_quantity_value` or :func:`add_value_to_graph`.

    Parameters
    ----------
    value : Any
        Python literal or already-typed :class:`Literal`.
    ns_manager : NamespaceManager, optional
        Used to recognise registered prefixes when *value* is a string.

    Returns
    -------
    rdflib.URIRef or rdflib.Literal
        Typed RDF node; unknown types fall back to an untyped string
        literal with a warning.
    """
    # Already-typed Literal — pass through.
    if isinstance(value, Literal):
        return value

    if isinstance(value, str):
        if _looks_like_prefixed_uri(value, ns_manager):
            return resolve_uri(value, ns_manager)
        # ISO datetime string (YYYY-MM-DDTHH:MM:SS…)
        if 'T' in value and len(value) > 10:
            try:
                datetime.fromisoformat(value)
                return Literal(value, datatype=XSD.dateTime)
            except (ValueError, AttributeError):
                pass
        # ISO date (YYYY-MM-DD)
        if len(value) == 10 and value.count('-') == 2:
            try:
                datetime.strptime(value, "%Y-%m-%d")
                return Literal(value, datatype=XSD.date)
            except ValueError:
                return Literal(value, datatype=XSD.string)
        return Literal(value, datatype=XSD.string)

    # bool must precede int — bool is a subclass of int in Python.
    if isinstance(value, bool):
        return Literal(value, datatype=XSD.boolean)
    if isinstance(value, int):
        return Literal(value, datatype=XSD.integer)
    if isinstance(value, float):
        return Literal(value, datatype=XSD.double)
    if isinstance(value, datetime):
        return Literal(value.isoformat(), datatype=XSD.dateTime)
    if isinstance(value, date):
        return Literal(value.isoformat(), datatype=XSD.date)

    logger.warning(f"Unknown value type {type(value)}, converting to string")
    return Literal(str(value))


# ──────────────────── Dict Type Checks ────────────────────────

def is_bounds_dict(value: Any) -> bool:
    """Return ``True`` iff *value* is a bounds dict with ``'lower_bound'``."""
    return isinstance(value, dict) and 'lower_bound' in value


def is_measurement_dict(value: Any) -> bool:
    """Return ``True`` iff *value* is a QuantityValueWidget measurement dict."""
    return (isinstance(value, dict) and 'value' in value
            and value.get('pattern') != 'quality_measurement')


def is_quality_measurement_dict(value: Any) -> bool:
    """Return ``True`` iff *value* is a DQV QualityMeasurement dict."""
    return isinstance(value, dict) and value.get('pattern') == 'quality_measurement'


def is_quality_annotation_dict(value: Any) -> bool:
    """Return ``True`` iff *value* is a DQV QualityAnnotation dict."""
    return isinstance(value, dict) and value.get('pattern') == 'quality_annotation'


# ──────────────────── Ontology Lookups ────────────────────────

def _lookup_property_annotation(
    property_uri: str,
    predicate: URIRef,
    ontology_graph: Graph | None,
    ns_manager: NamespaceManager | None,
) -> str | None:
    """Return the first object of ``(property_uri, predicate, ?)`` as a string."""
    if ontology_graph is None:
        return None
    try:
        prop_ref = resolve_uri(property_uri, ns_manager)
        for _, _, obj in ontology_graph.triples((prop_ref, predicate, None)):
            return str(obj)
    except Exception as exc:
        logger.debug(
            f"Annotation lookup failed for {property_uri} / {predicate}: {exc}"
        )
    return None


def _write_role(
    value_dict: QuantityValueDict | dict[str, Any],
    property_uri: str | None,
    ontology_graph: Graph | None,
    ns_manager: NamespaceManager | None,
    *,
    corridor: bool = False,
) -> str | None:
    """The role a new value node is typed with (see :func:`value_roles.write_role`)."""
    prop_ref = None
    if property_uri and ontology_graph is not None:
        try:
            prop_ref = resolve_uri(property_uri, ns_manager)
        except Exception as exc:
            logger.debug(f"Role lookup: cannot resolve {property_uri}: {exc}")
    return value_roles.write_role(value_dict, ontology_graph, prop_ref, corridor=corridor)


def get_quantity_kind_for_property(
    property_uri: str,
    ontology_graph: Graph,
    ns_manager: NamespaceManager | None = None,
) -> str | None:
    """
    Look up ``qudt:hasQuantityKind`` for a property from the ontology.

    Parameters
    ----------
    property_uri : str
        Property URI (e.g. ``'dyn:hasOriginalLength'``).
    ontology_graph : rdflib.Graph
        Loaded ontology graph to search.
    ns_manager : NamespaceManager, optional
        Namespace registry for resolving *property_uri*.

    Returns
    -------
    str or None
        Full URI of the quantity kind, or ``None`` if the property has
        no ``qudt:hasQuantityKind`` annotation.
    """
    qudt = _ns('qudt', ns_manager)
    return _lookup_property_annotation(
        property_uri, qudt.hasQuantityKind, ontology_graph, ns_manager,
    )


def get_default_unit_for_property(
    property_uri: str,
    ontology_graph: Graph,
    ns_manager: NamespaceManager | None = None,
) -> str | None:
    """
    Look up ``dyn:hasUnit`` for a property from the ontology.

    The property's ``dyn:hasUnit`` annotation is the canonical **storage
    unit** — every QV written for this property is normalised to this
    unit regardless of which unit the user selected in the dropdown.

    Parameters
    ----------
    property_uri : str
        Property URI (e.g. ``'dyn:hasOriginalLength'``).
    ontology_graph : rdflib.Graph
        Loaded ontology graph to search.
    ns_manager : NamespaceManager, optional
        Namespace registry for resolving *property_uri*.

    Returns
    -------
    str or None
        Full URI of the default unit (e.g. ``'http://qudt.org/vocab/unit/MilliM'``),
        or ``None`` if no annotation.
    """
    dyn = _ns('dyn', ns_manager)
    return _lookup_property_annotation(
        property_uri, dyn.hasUnit, ontology_graph, ns_manager,
    )


def _storage_unit_conversion(
    unit: str | None,
    property_uri: str | None,
    ontology_graph: Graph | None,
    ns_manager: NamespaceManager | None,
) -> tuple[str | None, Callable[[float], float] | None]:
    """
    The property's storage unit, and how a number stated in *unit* becomes one in it.

    Shared by the point-value and corridor writers so both normalise the
    same way.

    Parameters
    ----------
    unit : str or None
        The unit the number is stated in (``None``: in the storage unit).
    property_uri : str or None
        The property whose ``dyn:hasUnit`` is the storage unit.
    ontology_graph : rdflib.Graph or None
        Ontology graph for the lookup; without it nothing is converted.
    ns_manager : NamespaceManager, optional
        Namespace registry for URI resolution.

    Returns
    -------
    tuple of (str or None, callable or None)
        The storage unit (``None`` when the property has none or there
        is no ontology), and a converter for a number in *unit*, or
        ``None`` when nothing needs converting.

    Raises
    ------
    ValueError
        If *unit* cannot be converted to the storage unit.  QUDT will
        multiply across kinds (with a warning); a mass must never be
        stored as a length, so the SI bases must agree.
    """
    if not property_uri or ontology_graph is None:
        return None, None
    storage_unit = get_default_unit_for_property(property_uri, ontology_graph, ns_manager)
    if (not storage_unit or not unit
            or _unit_key(storage_unit, ns_manager) == _unit_key(unit, ns_manager)):
        return storage_unit, None
    converter = _get_qv_converter()
    try:
        if converter.resolve_si_unit_for(unit) != converter.resolve_si_unit_for(storage_unit):
            raise ValueError("the units measure different quantity kinds")
        converter.convert(0.0, unit, storage_unit)
    except Exception as exc:
        raise ValueError(
            f"Cannot store {property_uri} in its storage unit "
            f"{storage_unit} (dyn:hasUnit): converting from {unit} failed: {exc}"
        ) from exc
    return storage_unit, lambda number: converter.convert(number, unit, storage_unit)


# ──────────────────── BNode Creators ──────────────────────────

def create_quantity_value(
    graph: Graph,
    value_dict: QuantityValueDict | dict[str, Any],
    property_uri: str | None = None,
    ontology_graph: Graph | None = None,
    ns_manager: NamespaceManager | None = None,
) -> BNode:
    """
    Create a ``qudt:QuantityValue`` blank node from a measurement dict.

    When *property_uri* and *ontology_graph* are both supplied, the
    numeric value and uncertainty are **normalised** to the property's
    ``dyn:hasUnit`` annotation before writing.  ``dyn:hasUnit`` is the
    property's canonical storage unit: every QV stored for it uses that
    unit regardless of the unit the form displayed (display units are
    presentation only), and the save gate's generated unit shapes
    (:mod:`dynamat.ontology.generated_shapes`) reject any other.  A
    value that cannot be converted is refused, never written in its
    display unit.  The uncertainty is rescaled by the conversion's
    scale only (an interval-scale offset such as ``DEG_C`` to ``K``
    does not apply to a difference), then stored rounded to 6
    significant figures
    (:func:`~dynamat.ontology.core.precision.round_significant`, the
    platform's one precision rule, decided 2026-10-12), so every writer
    (form, CLI, analysis wizards) stores the same uncertainty.  The
    numeric value itself is not rounded.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to add the BNode triples to.
    value_dict : QuantityValueDict or dict
        Must contain ``'value'`` and ``'unit'``; may contain
        ``'quantity_kind'``, ``'uncertainty'``, ``'role'``, ``'source'``,
        ``'activity'``.
    property_uri : str, optional
        Property the QV is attached to — enables unit normalisation and
        quantity-kind fallback.
    ontology_graph : rdflib.Graph, optional
        Ontology graph used for the ``dyn:hasUnit`` / quantity-kind
        lookups.
    ns_manager : NamespaceManager, optional
        Namespace registry for URI resolution.

    Returns
    -------
    rdflib.BNode
        The created blank node, already linked into *graph*.

    Raises
    ------
    ValueError
        If ``'unit'`` is missing — a QV without a unit is not a
        conforming ``qudt:QuantityValue`` — or if the value cannot be
        converted from its unit to the property's ``dyn:hasUnit``
        (unknown unit, different quantity kind).
    TypeError
        If ``'value'`` cannot be coerced to ``float``.

    Notes
    -----
    The node is also typed with its value role (``dyn:SpecifiedValue`` /
    ``dyn:MeasuredValue`` / ``dyn:DeterminedValue``), decided by
    :func:`dynamat.ontology.value_roles.write_role`: ``"Determined"``
    for a ``'source'`` of ``"Computed"`` or ``"Consensus"``; else the
    dict's ``'role'`` when set (an unknown word raises ``ValueError``
    either way); else the property's ``dyn:hasLiteratureValueRole`` for
    a ``'source'`` of ``"Literature"``, or its ``dyn:hasValueRole``
    (both need *property_uri* and *ontology_graph*).  Nothing to decide from (no
    role, no such source, no ontology) writes no role type.
    """
    stored_value = value_dict['value']
    stored_unit = value_dict.get('unit')
    quantity_kind = value_dict.get('quantity_kind')

    # Fallback: look up quantity_kind from ontology.
    if not quantity_kind and property_uri and ontology_graph is not None:
        quantity_kind = get_quantity_kind_for_property(
            property_uri, ontology_graph, ns_manager)

    numeric_value = float(stored_value)
    if not stored_unit:
        raise ValueError(
            f"QuantityValue for {property_uri} has no unit — "
            "cannot write a conforming qudt:QuantityValue blank node"
        )

    # Normalise to the property's storage unit (dyn:hasUnit).  The
    # annotation is the canonical storage unit, so a value that cannot be
    # converted to it is refused rather than written in its display unit
    # (the save gate's generated unit shapes would reject it anyway).
    default_unit, convert = _storage_unit_conversion(
        stored_unit, property_uri, ontology_graph, ns_manager)
    if convert is not None:
        numeric_value = convert(numeric_value)
        uncertainty = value_dict.get('uncertainty')
        if uncertainty is not None and float(uncertainty) > 0:
            # An uncertainty is a difference, so only the scale of the
            # conversion applies (an interval-scale offset such as
            # DEG_C -> K cancels out).
            value_dict = dict(value_dict)  # don't mutate caller's dict
            value_dict['uncertainty'] = float(uncertainty) * abs(convert(1.0) - convert(0.0))
        logger.debug(
            f"Normalised QV for {property_uri}: "
            f"{value_dict['value']} {value_dict.get('unit')} "
            f"→ {numeric_value} {default_unit}"
        )
    if default_unit:
        stored_unit = default_unit

    qudt = _ns('qudt', ns_manager)
    # DCMI Terms (http://purl.org/dc/terms/) — the platform's `dc` binding
    # and the prefix declared at the top of every catalog TTL file.  Was
    # historically resolved to `dce` (DC Elements 1.1) here, which is a
    # different namespace; the readers looked under DC Terms (via the
    # @prefix dc: directive in the source TTL) and silently dropped the
    # provenance triples.  See architecture_individual_manager_v2.md.
    dc = _ns('dc', ns_manager)
    prov = _ns('prov', ns_manager)

    role = _write_role(value_dict, property_uri, ontology_graph, ns_manager)

    bnode = BNode()
    graph.add((bnode, RDF.type, qudt.QuantityValue))
    if role:
        graph.add((bnode, RDF.type, value_roles.role_class(role)))
    graph.add((bnode, qudt.numericValue,
               Literal(numeric_value, datatype=XSD.double)))
    graph.add((bnode, qudt.unit, resolve_uri(stored_unit, ns_manager)))

    if quantity_kind:
        graph.add((bnode, qudt.hasQuantityKind,
                   resolve_uri(quantity_kind, ns_manager)))

    uncertainty = value_dict.get('uncertainty')
    if uncertainty is not None:
        # Rounded after the storage-unit rescale above (precision rule).
        graph.add((bnode, qudt.standardUncertainty,
                   Literal(round_significant(float(uncertainty)), datatype=XSD.double)))

    source = value_dict.get('source')
    if source:
        graph.add((bnode, dc.source,
                   Literal(str(source), datatype=XSD.string)))

    activity = value_dict.get('activity')
    if activity:
        graph.add((bnode, prov.wasGeneratedBy,
                   resolve_uri(activity, ns_manager)))

    # Catalog-class provenance fields written by the
    # ProvenancedQuantityValueWidget on Material / StrainGauge / future
    # PhaseDescriptor.  All three are optional; absent keys emit nothing.
    citation = value_dict.get('citation')
    if citation:
        graph.add((bnode, dc.bibliographicCitation,
                   Literal(str(citation), datatype=XSD.string)))

    contributor = value_dict.get('contributor')
    if contributor:
        # Stored as a URI reference (a dyn:User_X individual) when
        # routed through the active-user stamp, but tolerate string
        # values from older callers / migrations.
        graph.add((bnode, dc.contributor,
                   resolve_uri(str(contributor), ns_manager)))

    created = value_dict.get('created')
    if created:
        if isinstance(created, (date, datetime)):
            created_lit = Literal(created.isoformat(), datatype=XSD.date)
        else:
            created_lit = Literal(str(created), datatype=XSD.date)
        graph.add((bnode, dc.created, created_lit))

    return bnode


def create_bounds_quantity_value(
    graph: Graph,
    value_dict: dict[str, Any],
    property_uri: str | None = None,
    ontology_graph: Graph | None = None,
    ns_manager: NamespaceManager | None = None,
) -> BNode:
    """
    Create a ``dyn:BoundsQuantityValue`` BNode with ``qudt:lowerBound`` / ``qudt:upperBound``.

    The node is typed ``dyn:BoundsQuantityValue`` and never
    ``qudt:QuantityValue``: the corridor has no ``qudt:numericValue``,
    so the point-value ``dyn:QuantityValueShape`` must not target it.
    ``dyn:BoundsQuantityValueShape`` validates it instead.

    Like a point value (:func:`create_quantity_value`), the corridor is
    stored in the property's ``dyn:hasUnit``: both bounds are converted
    from ``'unit'`` when it differs, a unit that cannot be converted is
    refused, and a corridor given no unit is taken to be in the storage
    unit already (a dimensionless one, from a widget with no unit
    choice, so it states ``unit:UNITLESS``).  Until 2026-12-25 the unit
    was written only when given, unconverted.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to add the BNode triples to.
    value_dict : dict
        Must contain ``'lower_bound'`` and ``'upper_bound'``; may
        contain ``'unit'``, ``'quantity_kind'`` and ``'role'``.  The
        corridor's role follows
        :func:`dynamat.ontology.value_roles.write_role` with
        ``corridor=True``: ``'role'`` when set, else ``"Specified"``
        where the property allows it (a search box, a tolerance band),
        else the property's entry role (a derivation range is
        ``"Determined"``).
    property_uri : str, optional
        Property URI for the storage-unit and quantity-kind fallback.
    ontology_graph : rdflib.Graph, optional
        Ontology graph used for the storage-unit and quantity-kind
        lookups.
    ns_manager : NamespaceManager, optional
        Namespace registry for URI resolution.

    Returns
    -------
    rdflib.BNode
        The created blank node.

    Raises
    ------
    ValueError
        If ``lower_bound >= upper_bound``, or ``'unit'`` cannot be
        converted to the property's storage unit.
    """
    lower = float(value_dict['lower_bound'])
    upper = float(value_dict['upper_bound'])
    role = _write_role(value_dict, property_uri, ontology_graph, ns_manager, corridor=True)
    unit = value_dict.get('unit')
    storage_unit, convert = _storage_unit_conversion(
        unit, property_uri, ontology_graph, ns_manager)
    if convert is not None:
        lower, upper = convert(lower), convert(upper)
    unit = storage_unit or unit

    if lower >= upper:
        raise ValueError(
            f"Bounds for {property_uri}: lower_bound ({lower}) must be "
            f"strictly less than upper_bound ({upper})"
        )

    quantity_kind = value_dict.get('quantity_kind')

    if not quantity_kind and property_uri and ontology_graph is not None:
        quantity_kind = get_quantity_kind_for_property(
            property_uri, ontology_graph, ns_manager)

    qudt = _ns('qudt', ns_manager)
    dyn = _ns('dyn', ns_manager)

    bnode = BNode()
    graph.add((bnode, RDF.type, dyn.BoundsQuantityValue))
    if role:
        graph.add((bnode, RDF.type, value_roles.role_class(role)))
    graph.add((bnode, qudt.lowerBound, Literal(lower, datatype=XSD.double)))
    graph.add((bnode, qudt.upperBound, Literal(upper, datatype=XSD.double)))

    if unit:
        graph.add((bnode, qudt.unit, resolve_uri(unit, ns_manager)))
    if quantity_kind:
        graph.add((bnode, qudt.hasQuantityKind,
                   resolve_uri(quantity_kind, ns_manager)))

    return bnode


def create_quality_measurement(
    graph: Graph,
    value_dict: dict[str, Any],
    ns_manager: NamespaceManager | None = None,
) -> BNode:
    """
    Create a ``dqv:QualityMeasurement`` BNode from a metric dict.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to add the BNode triples to.
    value_dict : dict
        Must contain ``'metric'`` (URI) and ``'value'`` (numeric); may
        contain ``'computed_on'``, ``'unit'``, ``'uncertainty'``
        (stored rounded to 6 significant figures, as in
        :func:`create_quantity_value`), ``'window'``.
    ns_manager : NamespaceManager, optional
        Namespace registry.

    Returns
    -------
    rdflib.BNode
        The created blank node.
    """
    dqv = _ns('dqv', ns_manager)
    qudt = _ns('qudt', ns_manager)
    dyn = _ns('dyn', ns_manager)

    bnode = BNode()
    graph.add((bnode, RDF.type, dqv.QualityMeasurement))

    metric_ref = resolve_uri(value_dict['metric'], ns_manager)
    graph.add((bnode, dqv.isMeasurementOf, metric_ref))
    graph.add((metric_ref, RDF.type, dqv.Metric))
    graph.add((bnode, dqv.value,
               Literal(float(value_dict['value']), datatype=XSD.double)))

    if value_dict.get('computed_on'):
        graph.add((bnode, dqv.computedOn,
                   resolve_uri(value_dict['computed_on'], ns_manager)))
    if value_dict.get('unit'):
        graph.add((bnode, qudt.unit,
                   resolve_uri(value_dict['unit'], ns_manager)))
    if value_dict.get('uncertainty') is not None:
        graph.add((bnode, qudt.standardUncertainty,
                   Literal(round_significant(float(value_dict['uncertainty'])),
                           datatype=XSD.double)))
    if value_dict.get('window'):
        graph.add((bnode, dyn.windowSpec,
                   Literal(value_dict['window'], datatype=XSD.string)))
    return bnode


def create_quality_certificate(
    graph: Graph,
    value_dict: dict[str, Any],
    ns_manager: NamespaceManager | None = None,
) -> BNode:
    """
    Create a ``dqv:QualityCertificate`` BNode from a fitness annotation.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to add the BNode triples to.
    value_dict : dict
        Must contain ``'target'`` (URI) and ``'body'`` (URI); may
        contain ``'motivation'`` (defaults to
        ``'dqv:qualityAssessment'``).
    ns_manager : NamespaceManager, optional
        Namespace registry.

    Returns
    -------
    rdflib.BNode
        The created blank node.
    """
    dqv = _ns('dqv', ns_manager)
    oa = _ns('oa', ns_manager)

    bnode = BNode()
    graph.add((bnode, RDF.type, dqv.QualityCertificate))
    graph.add((bnode, oa.hasTarget,
               resolve_uri(value_dict['target'], ns_manager)))
    graph.add((bnode, oa.hasBody,
               resolve_uri(value_dict['body'], ns_manager)))
    motivation = value_dict.get('motivation', 'dqv:qualityAssessment')
    graph.add((bnode, oa.motivatedBy,
               resolve_uri(motivation, ns_manager)))
    return bnode


# ──────────────────── BNode Removal ───────────────────────────

def rewrite_uri_fragments_in_ttl(
    ttl_path: Path,
    namespace: str,
    fragment_map: dict[str, str],
) -> None:
    """Rewrite URI fragments inside a single TTL file in place.

    Parses ``ttl_path`` with rdflib, walks every triple, and rebuilds
    the graph with subjects / predicates / objects whose URI local
    names start with any key in ``fragment_map`` substituted to use
    the matching replacement prefix.  URIs outside ``namespace`` pass
    through unchanged.  Re-serialises to the same path preserving
    the original prefix bindings (so ``dyn:Foo`` stays prefixed
    rather than expanding to its full form).

    Why a graph rewrite instead of a text-level ``str.replace``: the
    TTL serializer may have abbreviated full URIs to prefixed forms
    in some triples and used full URIs in others (e.g. inside SHACL
    blank nodes that bypass prefix expansion); both shapes resolve
    to the same :class:`rdflib.URIRef` after parse, so a graph-level
    rewrite catches both uniformly.

    Parameters
    ----------
    ttl_path : Path
        TTL file to mutate in place.
    namespace : str
        Full namespace URI to scope the rewrite (e.g.
        ``str(NamespaceManager.DYN)`` →
        ``"https://dynamat.utep.edu/ontology#"``).  Only URIs that
        start with this string are candidates for rewriting; PROV /
        QUDT / RDFS / other-namespace URIs pass through.
    fragment_map : dict[str, str]
        ``{old_prefix: new_prefix}`` substitutions on the local name
        only.  A URI ``<namespace><old_prefix><tail>`` becomes
        ``<namespace><new_prefix><tail>``.  First matching key wins;
        order across keys is undefined (the iteration order of
        ``dict.items()`` is insertion-order in CPython, but callers
        shouldn't depend on it — keep keys disjoint).

    Used by the calibration export pipeline to substitute placeholder
    URI fragments (e.g. ``"_seed_<N>_"`` →
    ``"JCPINN_<material>_<NNN>_"``) at finalize time.  The function
    is generic and can be reused by any platform flow that needs to
    rename or migrate URIs across a TTL — see
    ``gui/widgets/.../calibration_writer.py::_finalize_ensemble_export``
    for the primary call pattern.
    """
    g = Graph()
    g.parse(str(ttl_path), format="turtle")

    def _rewrite(node):
        if not isinstance(node, URIRef):
            return node
        s = str(node)
        if not s.startswith(namespace):
            return node
        local = s[len(namespace):]
        for old_prefix, new_prefix in fragment_map.items():
            if local.startswith(old_prefix):
                new_local = new_prefix + local[len(old_prefix):]
                return URIRef(namespace + new_local)
        return node

    new_graph = Graph()
    # Preserve namespace bindings so the serialised output keeps the
    # same prefix forms (``dyn:`` etc.) the original had.
    for prefix, ns in g.namespaces():
        new_graph.bind(prefix, ns, replace=True)
    for s, p, o in g:
        new_graph.add((_rewrite(s), _rewrite(p), _rewrite(o)))

    new_graph.serialize(destination=str(ttl_path), format="turtle")


def remove_bnode_tree(graph: Graph, bnode: BNode) -> None:
    """
    Remove *bnode* and any nested BNodes recursively from *graph*.

    Used by update / delete flows to avoid orphaning nested blank-node
    payloads (e.g. a ``qudt:QuantityValue`` whose ``qudt:unit`` points
    at another BNode, or future bounds-inside-QV patterns).

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to mutate in place.
    bnode : rdflib.BNode
        Subject BNode to strip.
    """
    for _, _, obj in list(graph.triples((bnode, None, None))):
        if isinstance(obj, BNode):
            remove_bnode_tree(graph, obj)
    graph.remove((bnode, None, None))


def _add_link_edits(
    text: str, s: URIRef, p: URIRef, o: URIRef,
) -> list[tuple[int, int, str]] | None:
    """
    Text edits adding ``s p o`` to the statement of *s*; ``None`` when the layout is not handled.

    The object joins *p*'s object list when a statement of *s* has one
    (:func:`turtle_text.append_object_edit`); otherwise a ``p o`` line
    goes into the first statement of *s* in rdflib's predicate order
    (:func:`turtle_text.predicate_edits`).  Not handled: a tokenizer
    failure, or no statement for *s*.
    """
    try:
        frames = turtle_text.statements(text)
    except ValueError as exc:
        logger.debug(f"add_triple: {exc}")
        return None
    spelling = turtle_text.Spelling(text)
    prefixes = dict(spelling.prefixes)
    nl = turtle_text.file_newline(text)
    own = [
        frame for frame in frames
        if frame.subject is not None
        and turtle_text.resolve(frame.subject, prefixes) == str(s)
    ]
    if not own:
        logger.debug(f"add_triple: no statement for {s}")
        return None
    listed = [
        (frame, i) for frame in own for i, token in enumerate(frame.predicates)
        if turtle_text.resolve(token.text, prefixes) == str(p) and frame.objects[i]
    ]
    if listed:
        frame, i = listed[0]
        edits = [turtle_text.append_object_edit(text, frame, i, spelling.iri(o), nl)]
    else:
        edits = turtle_text.predicate_edits(
            text, own[0], [(p, f"{spelling.iri(p)} {spelling.iri(o)}")], prefixes, nl,
        )
    return edits + turtle_text.prefix_edits(text, spelling, nl)


def _remove_link_edits(
    text: str, subjects: set, p: URIRef, o: URIRef,
) -> list[tuple[int, int, str]] | None:
    """
    Text edits cutting ``s p o`` for every *s* in *subjects*; ``None`` when the layout is not handled.

    Not handled: a tokenizer failure, a text occurrence count other than
    one per subject (a duplicate, or a subject written as a blank node),
    or a pair that is its statement's only predicate.
    """
    try:
        frames = turtle_text.statements(text)
    except ValueError as exc:
        logger.debug(f"remove_triple: {exc}")
        return None
    prefixes = turtle_text.prefix_map(text)
    wanted = {str(subject) for subject in subjects}
    edits: list[tuple[int, int, str]] = []
    for frame in frames:
        if frame.subject is None or turtle_text.resolve(frame.subject, prefixes) not in wanted:
            continue
        for i, token in enumerate(frame.predicates):
            if turtle_text.resolve(token.text, prefixes) != str(p):
                continue
            for n, (start, end) in enumerate(frame.objects[i]):
                if turtle_text.resolve(text[start:end], prefixes) != str(o):
                    continue
                edit = turtle_text.remove_object_edit(frame, i, n)
                if edit is None:
                    logger.debug(f"remove_triple: {p} is the only predicate of its statement")
                    return None
                edits.append(edit)
    if len(edits) != len(subjects):
        logger.debug(f"remove_triple: {len(edits)} text occurrences for {len(subjects)} triples")
        return None
    return edits


def _write_link_edit(
    ttl_path: Path,
    text: str,
    edits: list[tuple[int, int, str]] | None,
    expected: Graph,
    *,
    context: str,
) -> None:
    """
    Write *text* with *edits* applied, or re-serialize *expected* when that is not safe.

    The edited text is written only when it re-parses to a graph
    isomorphic to *expected*, the check
    :mod:`dynamat.ontology.consensus.consensus_runner` makes on its
    splice; otherwise, and when *edits* is ``None``, the whole file is
    re-serialized through :func:`save_graph`, with a warning.
    """
    if edits is not None:
        new_text = turtle_text.apply_edits(text, edits)
        after = Graph()
        try:
            after.parse(data=new_text, format="turtle")
        except Exception as exc:  # rdflib raises a variety of parser errors
            logger.debug(f"{context}: edited text does not parse: {exc}")
        else:
            if isomorphic(after, expected):
                ttl_path.write_bytes(new_text.encode("utf-8"))
                return
            logger.debug(f"{context}: edited graph is not the expected one")
    logger.warning(
        f"{context}: {ttl_path.name} could not be edited as text; "
        f"re-serializing the whole file"
    )
    save_graph(expected, ttl_path)


def add_triple(
    ttl_path: Path,
    subject_uri: str,
    predicate_uri: str,
    object_uri: str,
    ns_manager: NamespaceManager | None = None,
) -> bool:
    """
    Add a single ``(subject, predicate, object)`` URI triple to a TTL file, in place.

    Back-link writer for save flows: a saved model, simulation run or
    SHPB test is linked from its specimen (``dyn:hasModel``,
    ``dyn:hasSimulation``, ``dyn:hasSHPBCompressionTest``).  The link is
    written into the file's text, appended to the predicate's object
    list or as a new ``predicate object`` line in rdflib's predicate
    order, so every other byte (comments, statement order, number
    spellings, line endings) stays.  A layout that cannot be edited that
    way is re-serialized through :func:`save_graph`, with a warning (see
    :func:`_write_link_edit`).  All three terms are resolved through
    :func:`resolve_uri`, so prefixed or full forms both work.

    Parameters
    ----------
    ttl_path : pathlib.Path
        TTL file to edit.
    subject_uri, predicate_uri, object_uri : str
        Prefixed or full URIs identifying the triple to add.
    ns_manager : NamespaceManager, optional
        Namespace registry for URI resolution.

    Returns
    -------
    bool
        ``True`` if the triple was added (file rewritten), ``False`` if
        the file is missing or already holds the triple (no write
        performed).

    See Also
    --------
    remove_triple : the delete-flow counterpart.
    """
    ttl_path = Path(ttl_path)
    if not ttl_path.exists():
        logger.warning(f"add_triple: file not found {ttl_path}")
        return False

    s = resolve_uri(subject_uri, ns_manager)
    p = resolve_uri(predicate_uri, ns_manager)
    o = resolve_uri(object_uri, ns_manager)

    graph = Graph()
    setup_namespaces(graph, ns_manager)
    graph.parse(ttl_path, format="turtle")

    if (s, p, o) in graph:
        logger.debug(f"add_triple: ({s}, {p}, {o}) already in {ttl_path}")
        return False

    text = ttl_path.read_bytes().decode("utf-8")
    edits = _add_link_edits(text, s, p, o)
    graph.add((s, p, o))
    _write_link_edit(ttl_path, text, edits, graph, context="add_triple")
    logger.info(f"Added triple ({p} -> {o}) to {ttl_path}")
    return True


def remove_triple(
    ttl_path: Path,
    subject_uri: str | None,
    predicate_uri: str,
    object_uri: str,
    ns_manager: NamespaceManager | None = None,
) -> bool:
    """
    Remove a single ``(subject, predicate, object)`` URI triple from a TTL file, in place.

    Back-link cleanup for delete flows: when a test, model or simulation
    run is deleted, the owning specimen's ``dyn:hasSHPBCompressionTest``
    / ``dyn:hasModel`` / ``dyn:hasSimulation`` link must be stripped so
    the specimen record does not point at a gone URI.  The link is cut
    from the file's text (from its object list, or the whole
    ``predicate object`` line when it is the only object), so every
    other byte stays; a layout that cannot be edited that way is
    re-serialized through :func:`save_graph`, with a warning (see
    :func:`_write_link_edit`).  All three terms are resolved through
    :func:`resolve_uri`, so prefixed or full forms both work.

    Parameters
    ----------
    ttl_path : pathlib.Path
        TTL file to edit.
    subject_uri : str or None
        Prefixed or full subject URI; ``None`` removes
        ``predicate object`` from every subject that has it.
    predicate_uri, object_uri : str
        Prefixed or full URIs identifying the triple to remove.
    ns_manager : NamespaceManager, optional
        Namespace registry for URI resolution.

    Returns
    -------
    bool
        ``True`` if the triple was found and removed (file rewritten),
        ``False`` if the file is missing or the triple was absent
        (no write performed).

    See Also
    --------
    add_triple : the save-flow counterpart.
    """
    ttl_path = Path(ttl_path)
    if not ttl_path.exists():
        logger.warning(f"remove_triple: file not found {ttl_path}")
        return False

    p = resolve_uri(predicate_uri, ns_manager)
    o = resolve_uri(object_uri, ns_manager)

    graph = Graph()
    setup_namespaces(graph, ns_manager)
    graph.parse(ttl_path, format="turtle")

    if subject_uri is None:
        subjects = set(graph.subjects(p, o))
    else:
        s = resolve_uri(subject_uri, ns_manager)
        subjects = {s} if (s, p, o) in graph else set()
    if not subjects:
        logger.debug(f"remove_triple: ({subject_uri}, {p}, {o}) absent from {ttl_path}")
        return False

    text = ttl_path.read_bytes().decode("utf-8")
    edits = _remove_link_edits(text, subjects, p, o)
    for subject in subjects:
        graph.remove((subject, p, o))
    _write_link_edit(ttl_path, text, edits, graph, context="remove_triple")
    logger.info(f"Removed triple ({p} -> {o}) from {ttl_path}")
    return True


# ──────────────────── Filesystem Deletion ─────────────────────


def _resolved_data_roots() -> list[Path]:
    """Return the resolved syncable + restricted data roots for the delete guard.

    Uses ``USER_DATA_DIR`` — the syncable data tree, which honours a
    ``data_dir`` relocation in the machine-local ``paths.json`` — NOT
    ``USER_DATA_ROOT`` (the platformdirs base). When the data dir is moved
    off the default (e.g. to a Gitea-synced ``D:\\dynamat-data\\data``),
    specimens live under ``USER_DATA_DIR`` and not under ``USER_DATA_ROOT``,
    so guarding on the base refused every delete in the relocated tree.
    """
    from ...config import config

    roots: list[Path] = []
    for attr in ("USER_DATA_DIR", "RESTRICTED_DATA_DIR"):
        root = getattr(config, attr, None)
        if root is not None:
            roots.append(Path(root).resolve())
    return roots


def safe_delete_path(path: Path) -> bool:
    """
    Permanently delete *path* (file or directory tree), guarded to the data roots.

    The single chokepoint for every GUI delete action.  Resolves *path*
    and refuses — raising :class:`ValueError` — unless it sits under
    ``config.USER_DATA_DIR`` (the syncable tree, honouring a ``paths.json``
    ``data_dir`` relocation) or ``config.RESTRICTED_DATA_DIR``.  This
    guard is what makes a standing hard-delete feature safe: no caller
    can ``rmtree`` a path outside the user-data trees even through a
    bug, and nothing else in the codebase calls ``shutil.rmtree`` /
    ``unlink`` on user data directly.

    Parameters
    ----------
    path : pathlib.Path
        File or directory to remove.

    Returns
    -------
    bool
        ``True`` when something was removed; ``False`` when *path* did
        not exist (idempotent — deleting an already-gone artefact is not
        an error).

    Raises
    ------
    ValueError
        When *path* resolves outside every data root.  The deletion is
        not attempted.
    """
    import shutil

    path = Path(path).resolve()
    roots = _resolved_data_roots()
    if not any(path == root or root in path.parents for root in roots):
        logger.error(
            f"safe_delete_path refused {path}: outside data roots {roots}"
        )
        raise ValueError(
            f"Refusing to delete {path}: not under a DynaMat data root. "
            f"Deletes are confined to {roots}."
        )

    if not path.exists():
        logger.debug(f"safe_delete_path: {path} already absent")
        return False

    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    logger.info(f"Deleted {path}")
    return True


# ──────────────────── Graph Serialization ─────────────────────

# Scientific notation: (leading whitespace)(number in e-notation)(trailing punct).
_SCI_PATTERN = re.compile(r'(\s)(-?\d+\.?\d*[eE][+-]?\d+)(\s*[;,.\]])')
# Bare decimal: (ws)(decimal)(not already datatyped)(trailing punct).
_DECIMAL_PATTERN = re.compile(r'(\s)(-?\d+\.\d+)(?!\^\^)(?!")(\s*[;,.\]])')

# Turtle string literals (triple-quoted first so the single-quoted
# alternatives don't match a prefix of them).  Used to mask literal text
# out of the way before the decimal/scientific datatype-promotion passes
# run — those passes operate on raw serialized text and must never edit a
# number that lives *inside* a quoted string (e.g. a "[1.0, 1.5]" range in
# an rdfs:comment), which would split the literal and corrupt the file.
_STRING_LITERAL_PATTERN = re.compile(
    r'"""(?:[^"\\]|\\.|"(?!""))*"""'
    r"|'''(?:[^'\\]|\\.|'(?!''))*'''"
    r'|"(?:[^"\\\n]|\\.)*"'
    r"|'(?:[^'\\\n]|\\.)*'"
)


class _ExactTurtleSerializer(TurtleSerializer):
    """rdflib's Turtle, but the doubles in *exact* keep every digit."""

    def __init__(self, graph: Graph, exact: Collection[Literal]) -> None:
        super().__init__(graph)
        self._exact = frozenset(exact)

    def label(self, node, position):
        """Write an exact double in full; see :meth:`TurtleSerializer.label`."""
        if isinstance(node, Literal) and node in self._exact:
            return f'"{float(node)!r}"^^xsd:double'
        return super().label(node, position)


def save_graph(graph: Graph, output_path: Path, *, exact: Collection[Literal] = ()) -> None:
    """
    Serialise *graph* to Turtle with explicit ``xsd:double`` datatypes.

    rdflib writes a double with 7 significant digits (4923.970707188033
    becomes ``4923.971``).  The doubles in *exact* are written in full.

    rdflib's default Turtle serialiser emits bare decimal literals
    (e.g. ``10.5``) which downstream SHACL shapes and numeric-column
    loaders interpret as ``xsd:decimal``.  A regex post-processing pass
    promotes every bare decimal and scientific-notation literal to a
    typed ``^^xsd:double`` string.  Already-datatyped literals are left
    untouched.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to serialise.
    output_path : pathlib.Path
        Destination file.  Parent directory must already exist.
    exact : collection of rdflib.Literal, optional
        ``xsd:double`` literals of *graph* to keep every digit of: a value
        something is recomputed from later.

    Raises
    ------
    OSError
        If the file cannot be written.
    """
    try:
        buffer = BytesIO()
        _ExactTurtleSerializer(graph, exact).serialize(buffer, encoding='utf-8')
        ttl_content = buffer.getvalue().decode('utf-8')

        # Mask string-literal spans so the datatype-promotion regexes below
        # never edit a number inside quoted text.  The placeholder carries
        # no '.' and no surrounding whitespace+punct, so neither numeric
        # pattern can match it; spans are restored verbatim after promotion.
        _literals: list[str] = []

        def _mask(m: re.Match) -> str:
            _literals.append(m.group(0))
            return f"\x00{len(_literals) - 1}\x00"

        ttl_content = _STRING_LITERAL_PATTERN.sub(_mask, ttl_content)

        def _add_double_type(match: re.Match) -> str:
            before, number, after = match.groups()
            try:
                fv = float(number)
                if fv == 0:
                    dec = "0.0"
                elif 1e-4 <= abs(fv) < 1e6:
                    dec = f"{fv:.10f}".rstrip('0').rstrip('.')
                    if '.' not in dec:
                        dec += '.0'
                else:
                    dec = number
                return f'{before}"{dec}"^^xsd:double{after}'
            except ValueError:
                return f'{before}"{number}"^^xsd:double{after}'

        ttl_content = _SCI_PATTERN.sub(_add_double_type, ttl_content)

        def _add_decimal_type(match: re.Match) -> str:
            before, number, after = match.groups()
            # Skip if the surrounding context already datatypes this number.
            span = ttl_content[max(0, match.start() - 100):match.end() + 20]
            if '^^xsd:' in span:
                return match.group(0)
            return f'{before}"{number}"^^xsd:double{after}'

        ttl_content = _DECIMAL_PATTERN.sub(_add_decimal_type, ttl_content)

        # Restore the masked string literals verbatim.
        if _literals:
            ttl_content = re.sub(
                r"\x00(\d+)\x00",
                lambda m: _literals[int(m.group(1))],
                ttl_content,
            )

        output_path = Path(output_path)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(ttl_content)

        logger.info(f"Graph serialised to {output_path}")

    except Exception as exc:
        logger.error(f"Failed to save graph to {output_path}: {exc}")
        raise


# ──────────────────── Validation Support ──────────────────────

def validate_graph(
    data_graph: Graph,
    ontology_manager,
    *,
    skip_validation: bool = False,
    scope_to_data: bool = True,
):
    """
    Run the platform SHACL shapes over *data_graph*: the GUI form save gate.

    Shared validation helper behind every ``gui/parsers`` writer
    (:class:`InstanceWriter`, :class:`IndividualWriter`,
    :class:`GeometryDesignWriter`, the model-bundle and SimRun
    writers), so one code path enforces the platform's SHACL
    constraints at write time.

    The engine is :class:`~dynamat.ontology.input_contract.InputContract`,
    the same one the SHPB and calibration export gates and
    ``dynamat --validate`` use, on its pre-augmented fast path:

    1. :func:`~dynamat.ontology.input_contract.augment_with_external_types`
       adds ``rdf:type`` stubs for every catalog URI *data_graph*
       references, so ``sh:class`` on a reference resolves.
    2. :meth:`InputContract.validate_graph` with ``merge_ontology=False``
       adds the transitive ``rdfs:subClassOf`` closure of every typed
       node and runs pyshacl with ``inference='none'``. A shape whose
       ``sh:targetClass`` is an ancestor any number of levels up (e.g.
       ``dyn:EntityShape`` on ``dyn:Entity``) therefore reaches every
       descendant record, and ``rdfs:domain`` never multi-types a node.
    3. The same pass runs the gate's generated checks: the storage-unit
       shapes built from ``dyn:hasUnit`` / ``qudt:hasQuantityKind``
       (:mod:`dynamat.ontology.generated_shapes`) and the ``gui:`` form
       rules over the record (:mod:`dynamat.ontology.rule_conformance`).
       A record a form wrote conforms to its own rules; one written any
       other way is held to what the form would have written.
    4. The report is converted with
       :meth:`ValidationReport.to_validation_result`, so callers keep
       receiving a severity-bucketed :class:`ValidationResult`.

    The contract comes from
    :func:`~dynamat.ontology.input_contract.get_cached_contract`: one per
    ontology manager and reload, not one per save.

    Parameters
    ----------
    data_graph : rdflib.Graph
        Graph containing the instance triples to validate. Not
        mutated.
    ontology_manager : OntologyManager
        Loaded ontology; its ``graph`` is both the shapes graph and the
        source of catalog type stubs and the subclass hierarchy.
    skip_validation : bool, optional
        When ``True``, returns a conforming stub result without
        invoking pyshacl. Default ``False``.
    scope_to_data : bool, optional
        When ``True`` (default), keep only issues whose focus node is a
        subject the record owns, taken from *data_graph* as passed in,
        before the type stubs are added: a blank node or an IRI typed in
        *data_graph* (:func:`~dynamat.ontology.input_contract.record_subjects`,
        the rule of the SHPB export gate and ``dynamat --validate`` too).
        Catalog individuals the record references never become in-scope,
        not even one the record states a value on (a test's
        ``dyn:hasEchoSpeed`` on its transmission bar, 2026-12-10), so
        their pre-existing data-quality issues, which this save does not
        own and cannot fix, are not reported. Set ``False`` for audit-style flows that want every
        issue pyshacl reports, including those on the type stubs
        themselves (which carry no properties and so trip ``sh:minCount``).

    Returns
    -------
    ValidationResult
        Outcome with severity-bucketed ``violations`` / ``warnings`` /
        ``infos``. ``conforms`` is ``False`` only when an in-scope
        ``sh:Violation`` remains; warnings and infos never block.

    Notes
    -----
    Two ``SHACLValidator`` behaviours are preserved: without
    ``pyshacl`` installed the gate returns a conforming stub with an
    explanatory ``raw_report`` (installs without the dependency do not
    block saving), and an exception inside the SHACL pass becomes a
    single blocking "Validation system error" violation.

    The ontology validation modules are imported inside the function,
    as the former ``SHACLValidator`` import was; the module-level
    project imports stay limited to :mod:`dynamat.ontology.types`.
    Tests that patch the engine therefore patch
    :mod:`dynamat.ontology.input_contract` /
    :mod:`dynamat.ontology.validation`, not this module.
    """
    from ...ontology.input_contract import (  # function-local, see Notes
        augment_with_external_types,
        get_cached_contract,
        record_subjects,
    )
    from ...ontology.validation import (  # function-local, see Notes
        PYSHACL_AVAILABLE,
        ValidationIssue,
        ValidationResult,
        ValidationSeverity,
    )

    if skip_validation:
        logger.debug("SHACL validation skipped")
        return ValidationResult(conforms=True, raw_report="Validation skipped")

    if not PYSHACL_AVAILABLE:
        logger.error("pyshacl not available - skipping validation")
        return ValidationResult(
            conforms=True,
            raw_report="SHACL validation skipped - pyshacl not installed",
        )

    contract = get_cached_contract(ontology_manager)
    # Scope to the subjects the record owns, captured BEFORE the type
    # stubs are added so referenced catalog URIs stay out of scope.
    # BNode subjects (QuantityValue / DQV / bounds payloads) are
    # included so intra-record violations survive.
    scope_subjects = record_subjects(data_graph)
    augmented = augment_with_external_types(data_graph, contract.ontology_graph)

    logger.info("Running SHACL validation on instance graph...")
    try:
        report = contract.validate_graph(
            augmented,
            merge_ontology=False,
            scope_to_data=scope_to_data,
            scope_subjects=scope_subjects,
        )
    except Exception as exc:
        logger.error("SHACL validation failed: %s", exc, exc_info=True)
        return ValidationResult(
            conforms=False,
            violations=[ValidationIssue(
                severity=ValidationSeverity.VIOLATION,
                message=f"Validation system error: {exc}",
            )],
            raw_report=str(exc),
        )

    result = report.to_validation_result()
    if result.conforms:
        logger.info("SHACL validation passed")
    else:
        logger.warning("SHACL validation found issues: %s", result.get_summary())

    return result


# ──────────────────── Unified Value Dispatch ──────────────────

def add_value_to_graph(
    graph: Graph,
    instance_ref: URIRef,
    property_uri: str,
    value: Any,
    ontology_graph: Graph | None = None,
    ns_manager: NamespaceManager | None = None,
) -> None:
    """
    Dispatch a single property value to *graph*.

    Handles the full shape spectrum produced by the GUI layer: lists,
    bounds dicts, measurement dicts, DQV quality measurement /
    annotation dicts, and scalars.  This is the unified entry point
    used by both :class:`InstanceWriter` and :class:`IndividualWriter`.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph to add triples to.
    instance_ref : rdflib.URIRef
        Subject — the instance the property is attached to.
    property_uri : str
        Predicate URI (prefixed or full form).
    value : Any
        Value payload in any shape accepted by the GUI layer.
    ontology_graph : rdflib.Graph, optional
        Passed through to QV normalisation and quantity-kind lookup.
    ns_manager : NamespaceManager, optional
        Namespace registry for URI resolution.

    Notes
    -----
    Malformed measurement / bounds dicts (missing required keys, value
    not coercible to float) are logged at WARNING level and dropped
    from the graph.  A later SHACL pass will flag the missing property
    if it is required by a shape.  The drop-plus-warning policy keeps
    partial form submissions survivable while leaving a loud trace for
    debugging.
    """
    if value is None or value == "":
        return

    property_ref = resolve_uri(property_uri, ns_manager)

    if isinstance(value, list):
        for item in value:
            if item is None or item == "":
                continue
            if is_quality_measurement_dict(item):
                bnode = create_quality_measurement(graph, item, ns_manager)
                graph.add((instance_ref, property_ref, bnode))
            elif is_quality_annotation_dict(item):
                bnode = create_quality_certificate(graph, item, ns_manager)
                graph.add((instance_ref, property_ref, bnode))
            elif is_measurement_dict(item):
                try:
                    bnode = create_quantity_value(
                        graph, item, property_uri, ontology_graph, ns_manager)
                    graph.add((instance_ref, property_ref, bnode))
                except (ValueError, TypeError) as exc:
                    logger.warning(
                        f"Dropping incomplete QuantityValue in list "
                        f"for {property_uri}: {exc}"
                    )
            else:
                rdf_value = convert_to_rdf_value(item, ns_manager)
                graph.add((instance_ref, property_ref, rdf_value))
        logger.debug(f"Added {len(value)} values for {property_uri}")

    elif is_bounds_dict(value):
        try:
            bnode = create_bounds_quantity_value(
                graph, value, property_uri, ontology_graph, ns_manager)
            graph.add((instance_ref, property_ref, bnode))
        except (ValueError, TypeError) as exc:
            logger.warning(
                f"Dropping invalid bounds QV for {property_uri}: {exc}"
            )

    elif is_measurement_dict(value):
        try:
            bnode = create_quantity_value(
                graph, value, property_uri, ontology_graph, ns_manager)
            graph.add((instance_ref, property_ref, bnode))
        except (ValueError, TypeError) as exc:
            logger.warning(
                f"Dropping incomplete QuantityValue for {property_uri}: {exc}"
            )

    else:
        rdf_value = convert_to_rdf_value(value, ns_manager)
        graph.add((instance_ref, property_ref, rdf_value))
