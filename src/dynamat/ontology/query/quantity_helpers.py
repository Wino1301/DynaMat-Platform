"""
Tolerant extractors for ``qudt:QuantityValue`` dicts and scalars, plus the bounds reader.

Role
----
General-purpose adapters that take whatever the ontology read path
returned — a ``QuantityValue`` dict, a bare float, a string from an
:class:`rdflib.Literal.toPython()` call, or ``None`` — and return a
plain float (or ``None``) without the caller having to branch on type.
Consumers include SHPB signal-processing helpers that accept values
from both the instance query builder and user-side scalars.

Also holds the single graph reader for a bounds BNode
(:func:`extract_bounds_dict`), the inverse of
:func:`dynamat.gui.parsers.rdf_core.create_bounds_quantity_value`.  It
lives in the ontology layer so that both
:meth:`dynamat.ontology.manager.OntologyManager.get_individual_property_values`
(population rules) and the GUI-side
:meth:`dynamat.gui.parsers.individual_writer.IndividualWriter.read_individual_data`
(catalog load-existing) consume it; the ontology layer must not import
``dynamat.gui``.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — dict shape whose ``value`` and ``uncertainty``
  keys these functions read.  The source of truth for the shape lives
  in :class:`dynamat.ontology.types.QuantityValueDict`.
- ``qudt:standardUncertainty`` — the dict key ``uncertainty`` stores
  the payload of this predicate.
- ``qudt:lowerBound`` / ``qudt:upperBound`` — corridor BNode read by
  :func:`extract_bounds_dict` (validated by
  ``dyn:BoundsQuantityValueShape``)
- ``qudt:unit`` / ``qudt:hasQuantityKind`` — optional metadata on the
  bounds BNode

Related Modules
---------------
- :mod:`dynamat.ontology.types` — canonical home of
  :class:`QuantityValueDict`.
- :mod:`dynamat.ontology.query.instance_query_builder` — produces the
  ``QuantityValue`` dicts consumed here.
- :mod:`dynamat.mechanical.shpb.io.rdf_helpers` — legacy SHPB-side
  wrapper; callers there delegate to :func:`extract_numeric_value`.
- :mod:`dynamat.gui.parsers.rdf_core` — writes the bounds BNode that
  :func:`extract_bounds_dict` reads back.

Notes
-----
- :class:`~dynamat.ontology.query.instance_query_builder.InstanceQueryBuilder`
  still carries its own bounds reader (``_extract_bounds_quantity_value``)
  tagged ``'bounds_quantity_value'`` rather than ``'bounds'``.  Folding
  it onto :func:`extract_bounds_dict` changes the index path's pattern
  tag, so it is left for the queued pattern-string consolidation (see
  ``src/dynamat/gui/widgets/base/README.md``).
"""

from decimal import Decimal
from typing import Any, Optional

from rdflib import BNode, Graph, Literal, Namespace

# Fixed QUDT namespace for BNode decoding; independent of NamespaceManager
# for the same reason as instance_query_builder (usable on any graph).
_QUDT = Namespace("http://qudt.org/schema/qudt/")


def extract_numeric_value(value: Any) -> Optional[float]:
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


def extract_uncertainty_value(value: Any) -> Optional[float]:
    """
    Return the positive standard uncertainty value.

    Accepts the two shapes a caller might hand in:

    - a ``QuantityValue`` dict — reads the ``'uncertainty'`` key.
    - a scalar (``int`` / ``float`` / numeric string / rdflib
      ``Literal``) — used directly as the uncertainty value.

    In both cases the result is filtered to strictly positive — zero,
    negative, missing, and non-numeric inputs all return ``None``.
    Positive uncertainty is a precondition for weighted aggregation
    (see
    :func:`dynamat.ontology.consensus.aggregation.inverse_variance_weighted_mean`).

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


def is_bounds_bnode(graph: Graph, node: Any) -> bool:
    """
    Return ``True`` when *node* is a blank node carrying ``qudt:lowerBound``.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding *node*'s triples.
    node : Any
        Candidate object of a property triple.

    Returns
    -------
    bool
        ``True`` only for a :class:`rdflib.BNode` with at least one
        ``qudt:lowerBound`` triple — the discriminator that separates a
        bounds corridor from a point ``qudt:QuantityValue`` BNode.
    """
    return isinstance(node, BNode) and (node, _QUDT.lowerBound, None) in graph


def extract_bounds_dict(graph: Graph, bnode: BNode) -> dict[str, Any]:
    """
    Read a ``qudt:lowerBound`` / ``qudt:upperBound`` BNode into a bounds dict.

    Inverse of :func:`dynamat.gui.parsers.rdf_core.create_bounds_quantity_value`.
    The keys are exactly what that writer's ``is_bounds_dict`` branch and
    :meth:`BoundsQuantityValueWidget.setData` consume, so a
    ``dyn:JCParameterBounds`` card round-trips load → edit → save and a
    population rule fills a corridor without reshaping.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the BNode's triples.
    bnode : rdflib.BNode
        The bounds blank node (see :func:`is_bounds_bnode`).

    Returns
    -------
    dict
        ``pattern`` (``'bounds'``), ``lower_bound`` / ``upper_bound``
        (float, each present when its literal is), and, only when the
        BNode carries them, ``unit`` (with its duplicate
        ``reference_unit``) and ``quantity_kind``.  A dimensionless
        corridor has no ``qudt:unit`` triple (the writer omits it), so
        the ``unit`` key is absent rather than ``UNITLESS``.

    Examples
    --------
    >>> from rdflib import BNode, Graph, Literal
    >>> g, b = Graph(), BNode()
    >>> _ = g.add((b, _QUDT.lowerBound, Literal(0.01)))
    >>> _ = g.add((b, _QUDT.upperBound, Literal(1.0)))
    >>> extract_bounds_dict(g, b)
    {'pattern': 'bounds', 'lower_bound': 0.01, 'upper_bound': 1.0}
    """
    result: dict[str, Any] = {'pattern': 'bounds'}
    for obj in graph.objects(bnode, _QUDT.lowerBound):
        if isinstance(obj, Literal):
            result['lower_bound'] = float(obj.toPython())
        break
    for obj in graph.objects(bnode, _QUDT.upperBound):
        if isinstance(obj, Literal):
            result['upper_bound'] = float(obj.toPython())
        break
    for obj in graph.objects(bnode, _QUDT.unit):
        result['unit'] = str(obj)
        result['reference_unit'] = str(obj)
        break
    for obj in graph.objects(bnode, _QUDT.hasQuantityKind):
        result['quantity_kind'] = str(obj)
        break
    return result
