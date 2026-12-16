"""Value roles: whether a stored value is specified, measured or determined.

Role
----
Every stored measurement (a ``qudt:QuantityValue`` point value or a
``dyn:BoundsQuantityValue`` corridor) is also typed with the role it
plays, after the PMD Core Ontology's split of what was intended from
what was observed and what was worked out:

- ``dyn:SpecifiedValue`` -- a set point, target, tolerance, nominal
  rating, convention, design setting or operator choice;
- ``dyn:MeasuredValue`` -- an instrument or hand reading;
- ``dyn:DeterminedValue`` -- worked out from other data by a stated
  method.

The role lives on the value, not on the property: one property (the
quantity) can hold values of several roles, such as the striker velocity
read at the laser gate beside the one the incident pulse gives.  Three
T-Box annotations drive it: ``dyn:hasValueRole`` names the role of a
value entered for a property, ``dyn:hasValueRoleOrder`` lists the roles
the property can hold in the order readers take them, and
``dyn:hasLiteratureValueRole`` names the role of a value taken from a
document where that differs (a bar's nominal size).  This module
holds the vocabulary and the rules the writer
(:func:`dynamat.gui.parsers.rdf_core.create_quantity_value`), the readers
(:mod:`dynamat.ontology.query.quantity_helpers`) and the generated
shapes (:mod:`dynamat.ontology.generated_shapes`) share.  Qt-free.

Ontology Terms
--------------
- ``dyn:SpecifiedValue`` / ``dyn:MeasuredValue`` / ``dyn:DeterminedValue``
  -- the role classes (``rdf:type`` on the value node)
- ``dyn:hasValueRole`` -- a property's entry role
- ``dyn:hasValueRoleOrder`` -- a property's roles, in read order
- ``dyn:hasLiteratureValueRole`` -- the role of a value whose source is
  ``"Literature"``, where it is not the entry role
- ``dc:source`` -- the word that fixes a role (``"Computed"`` /
  ``"Consensus"``: determined) or picks the Literature role of a new value
- ``prov:wasGeneratedBy`` -- the record whose analysis determined a value
  (:func:`is_own_determination`)

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` -- the writer that types each value
- :mod:`dynamat.ontology.query.quantity_helpers` -- the reader and the
  pick among several values of one property
- :mod:`dynamat.ontology.generated_shapes` -- the role shapes generated
  from the annotations

Notes
-----
A value written before roles carries no role type.  Its role is then
read from its ``dc:source`` when that word fixes it (``"Computed"`` and
``"Consensus"`` are determined by definition) and otherwise taken to be
the property's entry role.  That fallback holds until the stored tree
is backfilled with role types
(``tools/migrations/backfill_value_roles.py``).  The backfill corrects
values whose source word misleads the fallback (a gauge distance worked
out from pulse lags, a measured calibration step entered as "User", a
spec-sheet value entered as "Literature"), so after it has run a value
can read differently than it did before.

The correspondences to PMDco, IAO and EMMO are ``skos`` mappings in
``ontology/alignment/value_roles_alignment.ttl``, a separate graph the
platform does not load.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rdflib import Graph, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF

_DYN = Namespace("https://dynamat.utep.edu/ontology#")
_DC = Namespace("http://purl.org/dc/terms/")
_PROV = Namespace("http://www.w3.org/ns/prov#")

#: Role words, the form a role takes in a value dict (``'role'`` key),
#: a CSV / JSON column and a widget.
SPECIFIED = "Specified"
MEASURED = "Measured"
DETERMINED = "Determined"
ROLES: tuple[str, ...] = (SPECIFIED, MEASURED, DETERMINED)

#: Role word -> role class.
ROLE_CLASSES: dict[str, URIRef] = {
    SPECIFIED: _DYN.SpecifiedValue,
    MEASURED: _DYN.MeasuredValue,
    DETERMINED: _DYN.DeterminedValue,
}
_ROLE_OF_CLASS: dict[URIRef, str] = {cls: role for role, cls in ROLE_CLASSES.items()}

#: ``dc:source`` words that fix a value's role by their own definition:
#: "Computed" is a value platform code worked out (finding H9) and
#: "Consensus" an aggregate over tests.  The other words ("User",
#: "Literature", "Experimental") say where a value came from, not what
#: it is.
SOURCE_ROLES: dict[str, str] = {"Computed": DETERMINED, "Consensus": DETERMINED}

#: ``dc:source`` word of a value taken from a document.
LITERATURE_SOURCE = "Literature"


def role_class(role: str) -> URIRef:
    """
    Return the class of a role word.

    Parameters
    ----------
    role : str
        ``"Specified"``, ``"Measured"`` or ``"Determined"``.

    Returns
    -------
    rdflib.URIRef
        ``dyn:SpecifiedValue``, ``dyn:MeasuredValue`` or
        ``dyn:DeterminedValue``.

    Raises
    ------
    ValueError
        If *role* is not one of :data:`ROLES`.
    """
    try:
        return ROLE_CLASSES[role]
    except KeyError:
        raise ValueError(f"Unknown value role {role!r}; expected one of {', '.join(ROLES)}") from None


def role_of_class(cls: Any) -> str | None:
    """
    Return the role word of a role class, or ``None`` for any other term.

    Parameters
    ----------
    cls : Any
        A class IRI (an rdflib term or its string), e.g. a SPARQL row's
        ``rdf:type`` binding.

    Returns
    -------
    str or None
        ``"Specified"``, ``"Measured"`` or ``"Determined"``; ``None``
        when *cls* is ``None`` or not a role class.
    """
    if cls is None:
        return None
    return _ROLE_OF_CLASS.get(URIRef(str(cls)))


def role_from(role: str | None, source: Any, entry: str | None) -> str | None:
    """
    Return the role of a stored value from what was read of it.

    Parameters
    ----------
    role : str or None
        The role of the node's role class (:func:`role_of_node`,
        :func:`role_of_class`), ``None`` for a value written before roles.
    source : Any
        The value's ``dc:source`` (a literal, a string) or ``None``.
    entry : str or None
        The entry role of the property the value is stored on.

    Returns
    -------
    str or None
        *role*; else the role *source* fixes (:data:`SOURCE_ROLES`);
        else *entry*.
    """
    if role is not None:
        return role
    if source is not None and str(source) in SOURCE_ROLES:
        return SOURCE_ROLES[str(source)]
    return entry


def role_of_node(graph: Graph, node: Any) -> str | None:
    """
    Return the role a stored value is typed with, or ``None``.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the value's triples.
    node : rdflib.term.Node
        The value node (point value or corridor).

    Returns
    -------
    str or None
        The role word of the node's role class, ``None`` when it has
        none (a value written before roles).
    """
    for cls in graph.objects(node, RDF.type):
        role = _ROLE_OF_CLASS.get(cls)
        if role is not None:
            return role
    return None


def entry_role(ontology_graph: Graph, prop: Any) -> str | None:
    """
    Return a property's entry role (``dyn:hasValueRole``), or ``None``.

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Graph holding the property definitions.
    prop : rdflib.URIRef or str
        The property, as a URI (full or ``dyn:`` prefixed).

    Returns
    -------
    str or None
        The role word, ``None`` when the property is not annotated.
    """
    return _ROLE_OF_CLASS.get(ontology_graph.value(_prop_ref(ontology_graph, prop), _DYN.hasValueRole))


def literature_role(ontology_graph: Graph, prop: Any) -> str | None:
    """
    Return the role of a property's ``"Literature"`` value, or ``None``.

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Graph holding the property definitions.
    prop : rdflib.URIRef or str
        The property, as a URI (full or ``dyn:`` prefixed).

    Returns
    -------
    str or None
        The ``dyn:hasLiteratureValueRole`` role word; ``None`` when the
        property has none, and a Literature value takes the entry role.
    """
    return _ROLE_OF_CLASS.get(
        ontology_graph.value(_prop_ref(ontology_graph, prop), _DYN.hasLiteratureValueRole))


def role_order(ontology_graph: Graph, prop: Any) -> tuple[str, ...]:
    """
    Return the roles a property can hold, in the order readers take them.

    Parameters
    ----------
    ontology_graph : rdflib.Graph
        Graph holding the property definitions.
    prop : rdflib.URIRef or str
        The property, as a URI (full or ``dyn:`` prefixed).

    Returns
    -------
    tuple of str
        The ``dyn:hasValueRoleOrder`` list; the entry role alone when the
        property has no list; empty when it has neither annotation.
    """
    ref = _prop_ref(ontology_graph, prop)
    head = ontology_graph.value(ref, _DYN.hasValueRoleOrder)
    if head is not None:
        return tuple(_ROLE_OF_CLASS[c] for c in Collection(ontology_graph, head) if c in _ROLE_OF_CLASS)
    entry = entry_role(ontology_graph, ref)
    return (entry,) if entry else ()


def is_own_determination(
    graph: Graph, subject: Any, node: Any, prop: Any, ontology_graph: Graph,
) -> bool:
    """
    Whether a value is a record's own result for something it also reads.

    A property whose entry role is Measured holds an instrument's reading
    (the striker velocity at the laser gate).  The record's analysis may
    state the same quantity from its data (the velocity the incident pulse
    gives): a ``dyn:DeterminedValue`` with ``prov:wasGeneratedBy`` the
    record itself.  A form field, a form rule and a check of the reading
    take the reading, so their loaders leave the result out; every other
    reader takes it first (``dyn:hasValueRoleOrder``).

    Parameters
    ----------
    graph : rdflib.Graph
        The record.
    subject : rdflib.URIRef or rdflib.BNode
        The record node.
    node : rdflib.term.Node
        One of its *prop* values.
    prop : rdflib.URIRef or str
        The property.
    ontology_graph : rdflib.Graph
        Graph holding the property definitions.
    """
    return (
        role_of_node(graph, node) == DETERMINED
        and (node, _PROV.wasGeneratedBy, subject) in graph
        and entry_role(ontology_graph, prop) == MEASURED
    )


def stored_role(graph: Graph, node: Any, entry: str | None) -> str | None:
    """
    Return the role of a stored value, reading values written before roles too.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding the value's triples.
    node : rdflib.term.Node
        The value node.
    entry : str or None
        The entry role of the property the value is stored on
        (:func:`entry_role`).

    Returns
    -------
    str or None
        The node's role class; else the role its ``dc:source`` fixes
        (:data:`SOURCE_ROLES`); else *entry*.
    """
    return role_from(role_of_node(graph, node), graph.value(node, _DC.source), entry)


def role_rank(role: str | None, order: tuple[str, ...]) -> int:
    """
    Rank of a role in a property's read order; the lowest is read first.

    Parameters
    ----------
    role : str or None
        The value's role.
    order : tuple of str
        The property's :func:`role_order`.

    Returns
    -------
    int
        Index in *order*; ``len(order)`` for a role not in it or ``None``.
    """
    return order.index(role) if role in order else len(order)


def write_role(
    value_dict: Mapping[str, Any],
    ontology_graph: Graph | None,
    prop: Any,
    *,
    corridor: bool = False,
) -> str | None:
    """
    Decide the role a writer types a new value with.

    Parameters
    ----------
    value_dict : Mapping
        The value being written.  Its ``'source'`` key decides first
        when it is a word that fixes the role (:data:`SOURCE_ROLES`: a
        ``"Computed"`` or ``"Consensus"`` value is Determined whatever
        else the dict says); its ``'role'`` key, when set, decides next;
        then a ``"Literature"`` source, on a property that names a role
        for it (:func:`literature_role`).
    ontology_graph : rdflib.Graph or None
        Graph holding the property definitions; ``None`` leaves only the
        value's own keys to decide.
    prop : rdflib.URIRef or str or None
        The property the value is stored on.
    corridor : bool, optional
        The value is a ``dyn:BoundsQuantityValue`` corridor.  A corridor
        is a specification (a search box, a tolerance band) whenever the
        property allows :data:`SPECIFIED`; a property whose corridors
        are worked out from data (a derivation range) has only
        :data:`DETERMINED`.

    Returns
    -------
    str or None
        The role word; ``None`` when nothing decides it (an unannotated
        property written without a role).

    Raises
    ------
    ValueError
        If ``value_dict['role']`` is not one of :data:`ROLES`.
    """
    explicit = value_dict.get('role')
    if explicit:
        role_class(explicit)  # validates
    source = value_dict.get('source')
    if source is not None and str(source) in SOURCE_ROLES:
        # A role carried over from before the engine (or the consensus
        # runner) filled the value describes the old value, not this one.
        return SOURCE_ROLES[str(source)]
    if explicit:
        return explicit
    if ontology_graph is None or prop is None:
        return None
    if corridor and SPECIFIED in role_order(ontology_graph, prop):
        return SPECIFIED
    if source is not None and str(source) == LITERATURE_SOURCE:
        return literature_role(ontology_graph, prop) or entry_role(ontology_graph, prop)
    return entry_role(ontology_graph, prop)


def _prop_ref(graph: Graph, prop: Any) -> URIRef:
    """A property given as a URIRef, a full URI or a prefixed name, as a URIRef."""
    if isinstance(prop, URIRef):
        return prop
    text = str(prop)
    if "://" in text:
        return URIRef(text)
    if text.startswith("dyn:"):
        return _DYN[text[4:]]
    try:
        return URIRef(graph.namespace_manager.expand_curie(text))
    except ValueError:
        return URIRef(text)


__all__ = [
    "DETERMINED", "LITERATURE_SOURCE", "MEASURED", "ROLES", "ROLE_CLASSES", "SOURCE_ROLES",
    "SPECIFIED", "entry_role", "is_own_determination", "literature_role", "role_class",
    "role_from", "role_of_class", "role_of_node", "role_order", "role_rank", "stored_role",
    "write_role",
]
