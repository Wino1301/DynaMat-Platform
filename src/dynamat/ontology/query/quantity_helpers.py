"""
Graph readers for ``qudt:QuantityValue`` / bounds BNodes, their purge, plus tolerant scalar extractors.

Role
----
Three jobs, all in the ontology layer so no reader (or ontology-layer
writer) has to import ``dynamat.gui``:

1. **The single BNode reader.**  :func:`extract_quantity_value_dict`
   reads a point ``qudt:QuantityValue`` BNode, :func:`extract_bounds_dict`
   reads a ``dyn:BoundsQuantityValue`` corridor (``qudt:lowerBound`` /
   ``qudt:upperBound``), and
   :func:`extract_measurement_dict` dispatches between them.  Every
   reader in the platform delegates here:
   :class:`~dynamat.ontology.query.instance_query_builder.InstanceQueryBuilder`
   (specimen index + full load),
   :meth:`~dynamat.ontology.manager.OntologyManager.get_individual_property_values`
   (population rules),
   :func:`~dynamat.ontology.query.batch_inheritance.merge_batch_inherited`,
   :meth:`~dynamat.gui.parsers.individual_writer.IndividualWriter.read_individual_data`
   (catalog load-existing) and
   :class:`~dynamat.mechanical.shpb.io.ttl_loader.TestTTLLoader`
   (SHPB re-analysis).  The readers are the inverse of
   :func:`dynamat.gui.parsers.rdf_core.create_quantity_value` /
   :func:`~dynamat.gui.parsers.rdf_core.create_bounds_quantity_value`.
   When a property holds several values, :func:`preferred_measurement`
   takes one by :func:`measurement_rank` (role in the property's read
   order, then ``dc:source``, then value).
2. **Tolerant scalar extractors.**  :func:`extract_numeric_value` and
   :func:`extract_uncertainty_value` take whatever a read path returned
   (a measurement dict, a bare float, a numeric string, an rdflib
   literal, ``None``) and return a plain float or ``None``.
3. **The one BNode purge.**  :func:`remove_bnode_tree` drops a blank
   node and every blank node nested under it.  The record writers call
   it as ``rdf_core.remove_bnode_tree`` (:mod:`dynamat.gui.parsers.rdf_core`
   imports it from here); the consensus runner, which cannot import
   ``dynamat.gui``, calls it directly.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — point-value BNode read by
  :func:`extract_quantity_value_dict`; its dict shape is
  :class:`dynamat.ontology.types.QuantityValueDict`.
- ``qudt:numericValue``, ``qudt:unit``, ``qudt:hasQuantityKind``,
  ``qudt:standardUncertainty`` — point-value payload predicates.
- ``dyn:BoundsQuantityValue`` — class of the corridor BNode, the
  primary discriminator in :func:`is_bounds_bnode` (a sibling of
  ``qudt:QuantityValue``, not a subclass).
- ``qudt:lowerBound`` / ``qudt:upperBound`` — corridor payload read by
  :func:`extract_bounds_dict` (validated by
  ``dyn:BoundsQuantityValueShape``); ``qudt:lowerBound`` alone
  identifies an untyped legacy corridor.
- ``dc:source``, ``prov:wasGeneratedBy``, ``dc:bibliographicCitation``,
  ``dc:contributor``, ``dc:created`` — optional provenance on a point
  value (``dc:`` is DCMI Terms, ``http://purl.org/dc/terms/``).
- ``dyn:SpecifiedValue`` / ``dyn:MeasuredValue`` / ``dyn:DeterminedValue``
  — the value role behind the ``role`` key; ``dyn:hasValueRoleOrder``
  orders a property's values in :func:`preferred_measurement`.

Related Modules
---------------
- :mod:`dynamat.ontology.types` — canonical home of
  :class:`QuantityValueDict`, the one shape every reader returns.
- :mod:`dynamat.ontology.query.instance_query_builder`,
  :mod:`dynamat.ontology.query.batch_inheritance`,
  :mod:`dynamat.ontology.manager`,
  :mod:`dynamat.gui.parsers.individual_writer`,
  :mod:`dynamat.mechanical.shpb.io.ttl_loader` — the readers that
  delegate here.
- :mod:`dynamat.gui.parsers.rdf_core` — writes the BNodes these
  functions read back, and re-exports :func:`remove_bnode_tree` to the
  writers.
- :mod:`dynamat.ontology.consensus.consensus_runner` — replaces a
  consensus value with :func:`remove_bnode_tree`.
- :mod:`dynamat.ontology.value_roles` — the role vocabulary and the
  legacy-value fallback (:func:`~dynamat.ontology.value_roles.stored_role`).
- :mod:`dynamat.mechanical.shpb.io.rdf_helpers` — legacy SHPB-side
  wrapper; callers there delegate to :func:`extract_numeric_value`.

Notes
-----
- **First-object semantics.**  ``qudt:numericValue`` takes the first
  *literal* object (a non-literal object is skipped).  Every other
  predicate takes the first object only: a non-literal first
  ``qudt:standardUncertainty`` (or ``dc:bibliographicCitation``) leaves
  the key absent rather than falling through to a later literal.  The
  writer emits at most one object per predicate, so the rule only
  matters for hand-edited TTL.
- **Corridor detection is type-first.**  :func:`is_bounds_bnode`
  accepts a node typed ``dyn:BoundsQuantityValue``; an untyped node
  with ``qudt:lowerBound`` (written before the class existed, e.g. an
  archived data tree or an external file) is still accepted through a
  fallback that logs it at DEBUG.  A node typed ``qudt:QuantityValue``
  is never a corridor.
- The ``pattern`` tags live here (:data:`QUANTITY_VALUE_PATTERN`,
  :data:`BOUNDS_PATTERN`).  The GUI widgets still spell them as
  literals on their ``DATA_PATTERN`` class attributes; see the parking
  lot in ``src/dynamat/gui/widgets/base/README.md``.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.config import config

from ..types import QuantityValueDict
from ..value_roles import entry_role as _entry_role
from ..value_roles import role_of_node, role_order, role_rank, stored_role

logger = logging.getLogger(__name__)

# Fixed namespaces for BNode decoding; independent of NamespaceManager so
# the readers work on any graph (an index graph, a parsed single file).
# _DC is DCMI Terms, matching the platform's ``dc`` prefix -- NOT rdflib's
# ``DC`` import, which resolves to the legacy DC Elements 1.1 namespace.
_QUDT = Namespace("http://qudt.org/schema/qudt/")
_PROV = Namespace("http://www.w3.org/ns/prov#")
_DC = Namespace("http://purl.org/dc/terms/")
_DYN = Namespace("https://dynamat.utep.edu/ontology#")

# ``pattern`` tag on a point-value dict (``qudt:QuantityValue`` BNode).
QUANTITY_VALUE_PATTERN = "quantity_value"
# ``pattern`` tag on a corridor dict (``dyn:BoundsQuantityValue`` BNode).
BOUNDS_PATTERN = "bounds"

# The order a property's values are read in when it holds several, by
# ``dc:source``; unsourced values and other sources follow.  With
# ``config.PREFER_CONSENSUS_VALUES`` off, "Consensus" moves behind them all.
SOURCE_PRECEDENCE: tuple[str, ...] = ("Consensus", "User", "Experimental", "Literature")


def source_rank(source: Any) -> int:
    """
    Rank of a ``dc:source`` among a property's values; the lowest is read.

    The one precedence rule for a catalog property holding several
    provenanced values (a Literature value beside the Consensus one
    :class:`~dynamat.ontology.consensus.ConsensusRunner` writes), shared
    by :func:`preferred_measurement` and
    :class:`~dynamat.ontology.query.shpb_domain_queries.SHPBDomainQueries`.

    Parameters
    ----------
    source : Any
        The value's ``dc:source`` (a literal, a string) or ``None``.

    Returns
    -------
    int
        Index in :data:`SOURCE_PRECEDENCE` (``"Consensus"`` last when
        ``config.PREFER_CONSENSUS_VALUES`` is off); unsourced and
        unlisted sources rank after every listed one.
    """
    order = (SOURCE_PRECEDENCE if config.PREFER_CONSENSUS_VALUES
             else (*SOURCE_PRECEDENCE[1:], SOURCE_PRECEDENCE[0]))
    name = str(source) if source is not None else None
    return order.index(name) if name in order else len(order)


def measurement_rank(
    role: str | None,
    source: Any,
    value: Any,
    order: tuple[str, ...],
) -> tuple[int, int, int, str]:
    """
    Sort key of one of a property's values; the lowest is the one read.

    The one precedence rule for a property holding several values,
    shared by :func:`preferred_measurement` and
    :class:`~dynamat.ontology.query.shpb_domain_queries.SHPBDomainQueries`
    so every reader describes the same node:

    1. a ``"Consensus"`` value goes last while
       ``config.PREFER_CONSENSUS_VALUES`` is off;
    2. the value's role, in the property's read order
       (``dyn:hasValueRoleOrder``: the striker velocity the incident
       pulse gives before the laser gate's);
    3. its ``dc:source`` (:func:`source_rank`), among values of one role;
    4. its numeric value as text, so the pick is deterministic.

    Parameters
    ----------
    role : str or None
        The value's role, legacy values included
        (:func:`~dynamat.ontology.value_roles.stored_role`).
    source : Any
        The value's ``dc:source`` or ``None``.
    value : Any
        The value's ``qudt:numericValue`` (any form; compared as text).
    order : tuple of str
        The property's :func:`~dynamat.ontology.value_roles.role_order`;
        empty ranks every role alike.

    Returns
    -------
    tuple
        ``(consensus demoted, role rank, source rank, value text)``.
    """
    demoted = int(not config.PREFER_CONSENSUS_VALUES and source is not None
                  and str(source) == SOURCE_PRECEDENCE[0])
    return (demoted, role_rank(role, order) if order else 0, source_rank(source), str(value))


def extract_numeric_value(value: Any) -> float | None:
    """
    Coerce a ``QuantityValue`` dict, rdflib value, or scalar to ``float`` (or ``None``).

    Handles every shape the ontology read path can produce:

    - a ``QuantityValue`` dict with a ``'value'`` key
    - an ``rdflib`` value exposing ``toPython()`` (``Literal`` /
      ``URIRef``) — unwrapped first, then coerced
    - :class:`decimal.Decimal` — cast directly
    - bare ``int`` / ``float`` — cast to ``float``
    - a numeric string — parsed via ``float``
    - anything else — returns ``None``

    Parameters
    ----------
    value : Any
        QV dict, rdflib value, scalar, numeric string, or ``None``.

    Returns
    -------
    float or None
        Extracted float, or ``None`` when the input is not numeric.

    Examples
    --------
    >>> extract_numeric_value({'value': 6.35, 'unit': 'http://qudt.org/vocab/unit/MilliM'})
    6.35
    >>> extract_numeric_value(6.35)
    6.35
    >>> from decimal import Decimal
    >>> extract_numeric_value(Decimal("6.35"))
    6.35
    >>> extract_numeric_value("not a number") is None
    True
    """
    if value is None:
        return None

    # QV dict: read the 'value' key
    if isinstance(value, dict):
        v = value.get('value')
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    # rdflib Literal / URIRef / BNode — unwrap to native Python first.
    # str already has a bogus toPython lookup (it doesn't), and dict was
    # handled above, so only true rdflib types fall through here.
    if hasattr(value, 'toPython'):
        try:
            value = value.toPython()
        except Exception:
            return None

    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def extract_uncertainty_value(value: Any) -> float | None:
    """
    Return the positive standard uncertainty value.

    Accepts the two shapes a caller might hand in:

    - a ``QuantityValue`` dict — reads the ``'uncertainty'`` key.
    - a scalar (``int`` / ``float`` / numeric string / rdflib
      ``Literal``) — used directly as the uncertainty value.

    In both cases the result is filtered to strictly positive — zero,
    negative, missing, and non-numeric inputs all return ``None``: a
    stored zero means nobody stated one, not a perfect measurement.

    Parameters
    ----------
    value : Any
        Either a ``QuantityValue`` dict
        (``{'value': 6.35, 'uncertainty': 0.01, ...}``) or a scalar
        already extracted from one (e.g. via SPARQL
        ``?qv qudt:standardUncertainty ?unc``).

    Returns
    -------
    float or None
        The extracted uncertainty (strictly positive) or ``None``.

    Examples
    --------
    >>> extract_uncertainty_value({'value': 6.35, 'uncertainty': 0.01})
    0.01
    >>> extract_uncertainty_value(0.05)
    0.05
    >>> extract_uncertainty_value({'value': 6.35}) is None
    True
    >>> extract_uncertainty_value(0.0) is None
    True
    >>> extract_uncertainty_value(-0.01) is None
    True
    """
    if isinstance(value, dict):
        unc = value.get('uncertainty')
        if unc is None:
            return None
        candidate: Any = unc
    else:
        candidate = value

    f = extract_numeric_value(candidate)
    if f is None or f <= 0:
        return None
    return f



# ============================================================================
# BNode readers
# ============================================================================

def remove_bnode_tree(graph: Graph, bnode: BNode) -> None:
    """
    Remove *bnode* and any nested BNodes recursively from *graph*.

    Used by update / delete flows to avoid orphaning nested blank-node
    payloads (e.g. a ``qudt:QuantityValue`` whose ``qudt:unit`` points
    at another BNode, or a consensus value's ``prov:wasGeneratedBy``
    run).  The edge from the parent to *bnode* is the caller's to
    remove.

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


def is_quantity_value_bnode(graph: Graph, node: Any) -> bool:
    """
    Return ``True`` when *node* is a blank node typed ``qudt:QuantityValue``.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding *node*'s triples.
    node : Any
        Candidate object of a property triple.

    Returns
    -------
    bool
        ``True`` only for a :class:`rdflib.BNode` carrying
        ``rdf:type qudt:QuantityValue``.  Detection is by type, not by
        the presence of ``qudt:unit``: the writer types every point
        value, and an untyped BNode is not claimed by this reader.
    """
    return isinstance(node, BNode) and (node, RDF.type, _QUDT.QuantityValue) in graph


def is_bounds_bnode(graph: Graph, node: Any) -> bool:
    """
    Return ``True`` when *node* is a bounds-corridor blank node.

    Type-first: a :class:`rdflib.BNode` typed ``dyn:BoundsQuantityValue``
    is a corridor whatever else it carries.  Otherwise an untyped legacy
    corridor -- a BNode with ``qudt:lowerBound`` and no
    ``rdf:type qudt:QuantityValue`` -- is accepted through a fallback
    and logged at DEBUG.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding *node*'s triples.
    node : Any
        Candidate object of a property triple.

    Returns
    -------
    bool
        ``True`` for a BNode typed ``dyn:BoundsQuantityValue``, or for
        an untyped BNode with at least one ``qudt:lowerBound`` triple.
        ``False`` for a non-BNode and for a BNode typed
        ``qudt:QuantityValue`` (a point value is never a corridor).

    Notes
    -----
    The fallback keeps corridors written before
    ``dyn:BoundsQuantityValue`` existed readable (archived data trees,
    external files), mirroring the ``sh:targetSubjectsOf
    qudt:lowerBound`` target ``dyn:BoundsQuantityValueShape`` keeps for
    the same reason.  Stored data was retyped by
    ``tools/migrations/migrate_type_bounds_nodes.py`` (2026-09-29); a
    debug log on this branch means a file that migration did not see.
    """
    if not isinstance(node, BNode):
        return False
    if (node, RDF.type, _DYN.BoundsQuantityValue) in graph:
        return True
    if (node, RDF.type, _QUDT.QuantityValue) in graph:
        return False
    if (node, _QUDT.lowerBound, None) in graph:
        logger.debug(
            "Reading %s as an untyped legacy corridor "
            "(qudt:lowerBound, no rdf:type dyn:BoundsQuantityValue)", node,
        )
        return True
    return False


def _first(graph: Graph, node: BNode, predicate: Any) -> Any:
    """Return the first object of ``(node, predicate, ?)``, or ``None``."""
    return next(graph.objects(node, predicate), None)


def extract_quantity_value_dict(
    graph: Graph,
    node: BNode,
    *,
    include_provenance: bool = True,
) -> QuantityValueDict:
    """
    Read a point ``qudt:QuantityValue`` BNode into a :class:`QuantityValueDict`.

    Inverse of :func:`dynamat.gui.parsers.rdf_core.create_quantity_value`.
    The keys are what :func:`rdf_core.add_value_to_graph` and
    :meth:`QuantityValueWidget.setData` consume, so a value read here
    round-trips load, edit, save without reshaping.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the BNode's triples.
    node : rdflib.BNode
        The point-value blank node (see :func:`is_quantity_value_bnode`).
        The type is not re-checked; callers dispatch first, or use
        :func:`extract_measurement_dict`.
    include_provenance : bool, optional
        Read the value role and the five provenance predicates
        (``dc:source``, ``prov:wasGeneratedBy``,
        ``dc:bibliographicCitation``, ``dc:contributor``,
        ``dc:created``).  Defaults to ``True``.
        :meth:`OntologyManager.get_individual_property_values` passes
        ``False``: a population rule copies the value into another
        subject's form, and the source individual's provenance (and
        role: the copy takes the target property's entry role on save)
        does not describe that copy.

    Returns
    -------
    QuantityValueDict
        ``pattern`` (:data:`QUANTITY_VALUE_PATTERN`) always; ``value``
        (float), ``unit``, ``quantity_kind``, ``uncertainty`` (float),
        ``role``, ``source``, ``activity``, ``citation``, ``contributor``
        and ``created`` each only when the BNode carries the triple
        (``role`` when it is typed with a role class; a value written
        before roles has none, and the writer derives it on save;
        ``activity`` when it is a named one, not the
        ``dyn:ConsensusActivity`` nested in a Consensus value).
        ``unit`` is the ``qudt:unit`` object as stored (a full URI), not
        normalised.  ``created`` is the literal's Python value (a
        :class:`datetime.date` for ``xsd:date``), or the string form of
        a non-literal object.  See the module Notes for which object
        wins when a predicate has several.

    Examples
    --------
    >>> from rdflib import BNode, Graph, Literal
    >>> g, b = Graph(), BNode()
    >>> _ = g.add((b, RDF.type, _QUDT.QuantityValue))
    >>> _ = g.add((b, _QUDT.numericValue, Literal(6.35)))
    >>> _ = g.add((b, _QUDT.standardUncertainty, Literal(0.01)))
    >>> extract_quantity_value_dict(g, b)
    {'pattern': 'quantity_value', 'value': 6.35, 'uncertainty': 0.01}
    """
    result: QuantityValueDict = {'pattern': QUANTITY_VALUE_PATTERN}
    for obj in graph.objects(node, _QUDT.numericValue):
        if isinstance(obj, Literal):
            result['value'] = float(obj.toPython())
            break
    unit = _first(graph, node, _QUDT.unit)
    if unit is not None:
        result['unit'] = str(unit)
    quantity_kind = _first(graph, node, _QUDT.hasQuantityKind)
    if quantity_kind is not None:
        result['quantity_kind'] = str(quantity_kind)
    uncertainty = _first(graph, node, _QUDT.standardUncertainty)
    if isinstance(uncertainty, Literal):
        result['uncertainty'] = float(uncertainty.toPython())
    if not include_provenance:
        return result

    role = role_of_node(graph, node)
    if role is not None:
        result['role'] = role
    source = _first(graph, node, _DC.source)
    if source is not None:
        result['source'] = str(source)
    # A blank activity (a Consensus value's run) has no name to hand on, and
    # writing its label back would point the value at nothing.
    activity = _first(graph, node, _PROV.wasGeneratedBy)
    if isinstance(activity, URIRef):
        result['activity'] = str(activity)
    citation = _first(graph, node, _DC.bibliographicCitation)
    if isinstance(citation, Literal):
        result['citation'] = str(citation)
    contributor = _first(graph, node, _DC.contributor)
    if contributor is not None:
        result['contributor'] = str(contributor)
    created = _first(graph, node, _DC.created)
    if created is not None:
        result['created'] = (
            created.toPython() if isinstance(created, Literal) else str(created)
        )
    return result


def extract_bounds_dict(
    graph: Graph,
    bnode: BNode,
    *,
    include_role: bool = True,
) -> QuantityValueDict:
    """
    Read a ``dyn:BoundsQuantityValue`` corridor BNode into a bounds dict.

    Inverse of :func:`dynamat.gui.parsers.rdf_core.create_bounds_quantity_value`.
    The keys are exactly what that writer's ``is_bounds_dict`` branch and
    :meth:`BoundsQuantityValueWidget.setData` consume, so a
    ``dyn:JCParameterBounds`` card round-trips load, edit, save and a
    population rule fills a corridor without reshaping.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the BNode's triples.
    bnode : rdflib.BNode
        The bounds blank node (see :func:`is_bounds_bnode`).  The type
        is not re-checked, so an untyped legacy corridor reads the same
        as a typed one.
    include_role : bool, optional
        Read the corridor's value role (``'role'``).  Defaults to
        ``True``; :func:`extract_measurement_dict` passes its
        ``include_provenance``, so a corridor copied into another
        subject's form takes that property's role on save.

    Returns
    -------
    QuantityValueDict
        ``pattern`` (:data:`BOUNDS_PATTERN`), ``lower_bound`` /
        ``upper_bound`` (float, each present when its first object is a
        literal), and, only when the BNode carries them, ``unit``,
        ``quantity_kind`` and ``role``.  A corridor written since
        2026-12-25 states its property's storage unit, a dimensionless
        one ``unit:UNITLESS``; an older one with no ``qudt:unit`` triple
        reads with no ``unit`` key, never an invented ``UNITLESS``.

    Examples
    --------
    >>> from rdflib import BNode, Graph, Literal
    >>> from rdflib.namespace import RDF
    >>> g, b = Graph(), BNode()
    >>> _ = g.add((b, RDF.type, _DYN.BoundsQuantityValue))
    >>> _ = g.add((b, _QUDT.lowerBound, Literal(0.01)))
    >>> _ = g.add((b, _QUDT.upperBound, Literal(1.0)))
    >>> extract_bounds_dict(g, b)
    {'pattern': 'bounds', 'lower_bound': 0.01, 'upper_bound': 1.0}
    """
    result: QuantityValueDict = {'pattern': BOUNDS_PATTERN}
    lower = _first(graph, bnode, _QUDT.lowerBound)
    if isinstance(lower, Literal):
        result['lower_bound'] = float(lower.toPython())
    upper = _first(graph, bnode, _QUDT.upperBound)
    if isinstance(upper, Literal):
        result['upper_bound'] = float(upper.toPython())
    unit = _first(graph, bnode, _QUDT.unit)
    if unit is not None:
        result['unit'] = str(unit)
    quantity_kind = _first(graph, bnode, _QUDT.hasQuantityKind)
    if quantity_kind is not None:
        result['quantity_kind'] = str(quantity_kind)
    if include_role:
        role = role_of_node(graph, bnode)
        if role is not None:
            result['role'] = role
    return result


def extract_measurement_dict(
    graph: Graph,
    node: Any,
    *,
    include_provenance: bool = True,
) -> QuantityValueDict | None:
    """
    Read *node* as a bounds corridor or a point value, whichever it is.

    The one dispatcher callers use so the bounds / point check is not
    repeated at every call site.  The bounds test runs first: a corridor
    BNode is identified by ``rdf:type dyn:BoundsQuantityValue`` (or, for
    an untyped legacy node, by ``qudt:lowerBound``), a point value by
    ``rdf:type qudt:QuantityValue``, and the writers never put both
    types on one node.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding *node*'s triples.
    node : Any
        Object of a property triple (any rdflib term).
    include_provenance : bool, optional
        Forwarded to :func:`extract_quantity_value_dict`; for a corridor,
        which carries no provenance, it decides whether the role is read
        (``include_role``).

    Returns
    -------
    QuantityValueDict or None
        The :func:`extract_bounds_dict` or
        :func:`extract_quantity_value_dict` result, or ``None`` when
        *node* is neither (a literal, a URI, another BNode shape).
    """
    if is_bounds_bnode(graph, node):
        return extract_bounds_dict(graph, node, include_role=include_provenance)
    if is_quantity_value_bnode(graph, node):
        return extract_quantity_value_dict(
            graph, node, include_provenance=include_provenance,
        )
    return None


def preferred_measurement(
    graph: Graph,
    objects: list[Any],
    prop: Any = None,
    ontology_graph: Graph | None = None,
) -> Any | None:
    """
    The point value a reader takes from a property holding several.

    A property may carry more than one ``qudt:QuantityValue`` (a
    Literature value beside the Consensus one; a striker velocity the
    incident pulse gives beside the laser gate's); the readers take one,
    by :func:`measurement_rank`: the role in the property's read order,
    then the ``dc:source``, then the numeric value so the pick is
    deterministic.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the objects' triples.
    objects : list of Any
        The objects of one (subject, property) pair.
    prop : rdflib.URIRef, optional
        The property.  Its ``dyn:hasValueRoleOrder`` orders the roles and
        its ``dyn:hasValueRole`` is the role of a value written before
        roles that its ``dc:source`` does not fix; without it, every role
        ranks alike.
    ontology_graph : rdflib.Graph, optional
        Graph holding the property's definition; *graph* when omitted
        (a catalog entry lives in the ontology graph, a test record in
        its own).

    Returns
    -------
    Any or None
        The chosen BNode, or ``None`` unless every object is a point
        ``qudt:QuantityValue`` (other multi-valued properties -- several
        object links, several literals -- keep their list shape).
    """
    if not objects or not all(is_quantity_value_bnode(graph, o) for o in objects):
        return None
    ontology_graph = graph if ontology_graph is None else ontology_graph
    order = role_order(ontology_graph, prop) if prop is not None else ()
    entry = _entry_role(ontology_graph, prop) if prop is not None else None
    return min(objects, key=lambda o: measurement_rank(
        stored_role(graph, o, entry), graph.value(o, _DC.source),
        graph.value(o, _QUDT.numericValue), order))
