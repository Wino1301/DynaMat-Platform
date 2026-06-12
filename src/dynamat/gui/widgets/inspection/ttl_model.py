"""
Pure (Qt-free) graph -> tree model for the TTL Inspect tab.

Role
----
Turns a loaded RDF graph (one or more selected instance TTL files, merged)
into a flat list of :class:`SubjectNode` trees ready for a ``QTreeWidget`` to
render.  The transformation is deliberately UI-agnostic and fully testable:

- **Subject grouping** — every named (URIRef) subject becomes a top-level
  node; its triples are grouped by predicate, predicates sorted by local
  name.
- **Blank-node flattening** — a blank-node object (the QuantityValue
  measurement pattern, but any bnode) is expanded *inline* as child
  predicate rows, so ``dyn:hasOriginalLength`` reads as one expandable row
  carrying ``numericValue 10.0`` / ``unit unit:MilliM`` instead of a
  four-triple blob.  A visited set guards against bnode cycles.
- **Backdrop resolution** — URI objects are resolved against a *backdrop*
  graph (the in-memory ``OntologyManager.graph``: TBox + individuals) so a
  reference like ``dyn:hasMaterial dyn:A356`` carries the referent's
  ``rdfs:label`` and ``rdf:type`` even though ``dyn:A356`` is defined in
  ``class_individuals/``, not the specimen file.  This is what lets the
  widget present every URI object as a navigable, self-describing node.
- **Backlinks** — :func:`build_backlinks` builds an inverse index over the
  foreground graph so the widget can answer "what references this URI?".

Ontology Terms
--------------
Reads ``rdf:type`` and ``rdfs:label`` for the node headers and backdrop
resolution; otherwise predicate/object agnostic — it renders whatever
triples the files contain.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.inspection.ttl_source` — discovers + loads the
  foreground graph this module consumes
- :mod:`dynamat.ontology.core.namespace_manager` — supplies the prefix map
  used to shorten URIs for display
"""
from __future__ import annotations

from dataclasses import dataclass, field

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS
from rdflib.term import Node

from ....ontology.core.namespace_manager import NamespaceManager

# Object kinds carried on ObjectRef.kind — drives the widget's icon / colour
# and whether the node is click-to-navigate (only "uri").
_KIND_URI = "uri"
_KIND_LITERAL = "literal"
_KIND_BNODE = "bnode"


@dataclass(frozen=True)
class ObjectRef:
    """
    One object of a ``(subject, predicate)`` triple, prepared for display.

    Attributes
    ----------
    display : str
        Prefixed URI (``dyn:A356``), literal lexical value, or ``""`` for an
        inline-flattened blank node (its children carry the content).
    kind : str
        One of ``"uri"`` / ``"literal"`` / ``"bnode"``.
    uri : str or None
        Full URI string when ``kind == "uri"`` — the navigation target the
        widget jumps to.  ``None`` otherwise.
    label : str or None
        ``rdfs:label`` of the referent resolved from the backdrop / foreground
        (URI objects only).
    type_label : str or None
        Comma-joined ``rdf:type`` local name(s) of the referent (URI objects).
    datatype : str or None
        Local name of a typed literal's datatype (``double``, ``dateTime``);
        ``None`` for plain / untyped literals.
    children : tuple[PropertyNode, ...]
        Inline-flattened predicate rows for a blank-node object.
    """

    display: str
    kind: str
    uri: str | None = None
    label: str | None = None
    type_label: str | None = None
    datatype: str | None = None
    children: tuple[PropertyNode, ...] = ()


@dataclass(frozen=True)
class PropertyNode:
    """A predicate and its one-or-more objects under a subject."""

    predicate_uri: str
    predicate_display: str
    objects: tuple[ObjectRef, ...]


@dataclass(frozen=True)
class SubjectNode:
    """
    One top-level subject in the foreground graph.

    Attributes
    ----------
    subject_uri : str
        Full URI string (the navigation key); for an orphan blank-node
        subject this is its bnode id.
    subject_display : str
        Prefixed URI for the header, or ``"[ ]"`` for a blank node.
    type_label : str or None
        Comma-joined ``rdf:type`` local name(s) for the header suffix, e.g.
        ``"Specimen"``.
    is_bnode : bool
        Whether the subject is a blank node.
    properties : tuple[PropertyNode, ...]
        Predicate rows, sorted by predicate local name (``rdf:type`` first).
    """

    subject_uri: str
    subject_display: str
    type_label: str | None
    is_bnode: bool
    properties: tuple[PropertyNode, ...] = field(default_factory=tuple)


def _prefix_pairs(nsmgr: NamespaceManager) -> list[tuple[str, str]]:
    """Return ``(prefix, namespace_uri)`` pairs, longest-namespace-first."""
    pairs = [(p, str(ns)) for p, ns in nsmgr.get_all_namespaces().items()]
    pairs.sort(key=lambda pn: len(pn[1]), reverse=True)
    return pairs


def _to_prefixed(uri: URIRef | str, pairs: list[tuple[str, str]]) -> str:
    """Shorten a full URI to ``prefix:local`` against *pairs*; pass through on miss."""
    s = str(uri)
    for prefix, ns in pairs:
        if s.startswith(ns):
            return f"{prefix}:{s[len(ns):]}"
    return s


def _first_label(term: Node, *graphs: Graph) -> str | None:
    """First ``rdfs:label`` of *term* across *graphs* (in order)."""
    for g in graphs:
        for lbl in g.objects(term, RDFS.label):
            return str(lbl)
    return None


def _type_local_names(term: Node, pairs: list[tuple[str, str]], *graphs: Graph) -> str | None:
    """Comma-joined ``rdf:type`` local names of *term* across *graphs*."""
    names: list[str] = []
    seen: set[str] = set()
    for g in graphs:
        for typ in g.objects(term, RDF.type):
            local = NamespaceManager.extract_local_name(str(typ))
            if local not in seen:
                seen.add(local)
                names.append(local)
    return ", ".join(names) if names else None


def _literal_datatype(lit: Literal) -> str | None:
    """Local name of a typed literal's datatype, or ``None`` when untyped."""
    if lit.datatype is None:
        return None
    return NamespaceManager.extract_local_name(str(lit.datatype))


def _object_ref(
    obj: Node,
    foreground: Graph,
    backdrop: Graph,
    pairs: list[tuple[str, str]],
    visited: frozenset[BNode],
) -> ObjectRef:
    """Build the :class:`ObjectRef` for a single object node."""
    if isinstance(obj, URIRef):
        return ObjectRef(
            display=_to_prefixed(obj, pairs),
            kind=_KIND_URI,
            uri=str(obj),
            label=_first_label(obj, backdrop, foreground),
            type_label=_type_local_names(obj, pairs, foreground, backdrop),
        )
    if isinstance(obj, BNode):
        # Cycle guard: a bnode already on the current path renders as a bare
        # reference instead of recursing forever.
        if obj in visited:
            return ObjectRef(display="[ ... ]", kind=_KIND_BNODE)
        children = _properties_for(obj, foreground, backdrop, pairs, visited | {obj})
        return ObjectRef(display="", kind=_KIND_BNODE, children=children)
    # Literal
    return ObjectRef(
        display=str(obj),
        kind=_KIND_LITERAL,
        datatype=_literal_datatype(obj) if isinstance(obj, Literal) else None,
    )


def _properties_for(
    subject: Node,
    foreground: Graph,
    backdrop: Graph,
    pairs: list[tuple[str, str]],
    visited: frozenset[BNode],
) -> tuple[PropertyNode, ...]:
    """Group *subject*'s triples into predicate rows, sorted by local name."""
    by_pred: dict[URIRef, list[Node]] = {}
    for pred, obj in foreground.predicate_objects(subject):
        by_pred.setdefault(pred, []).append(obj)

    def _sort_key(pred: URIRef) -> tuple[int, str]:
        # rdf:type leads, then alphabetical by local name.
        local = NamespaceManager.extract_local_name(str(pred))
        return (0 if pred == RDF.type else 1, local.lower())

    props: list[PropertyNode] = []
    for pred in sorted(by_pred, key=_sort_key):
        objects = tuple(
            _object_ref(o, foreground, backdrop, pairs, visited) for o in by_pred[pred]
        )
        props.append(
            PropertyNode(
                predicate_uri=str(pred),
                predicate_display=_to_prefixed(pred, pairs),
                objects=objects,
            )
        )
    return tuple(props)


def build_subject_tree(
    foreground: Graph,
    backdrop: Graph,
    nsmgr: NamespaceManager,
) -> list[SubjectNode]:
    """
    Build the subject-grouped tree for *foreground*, resolved against *backdrop*.

    Top-level nodes are every distinct named (URIRef) subject plus any
    blank-node subject that is not itself the object of a triple (orphan
    bnodes); referenced blank nodes are flattened inline under the predicate
    that points at them, not surfaced at the top level.

    Parameters
    ----------
    foreground : rdflib.Graph
        The selected instance TTL file(s), merged.  Its triples are what gets
        rendered.
    backdrop : rdflib.Graph
        The in-memory ontology graph (TBox + individuals) used only to look up
        ``rdfs:label`` / ``rdf:type`` of URI objects defined outside the
        foreground.  Pass an empty graph for files-only resolution.
    nsmgr : NamespaceManager
        Supplies the prefix map for URI shortening.

    Returns
    -------
    list[SubjectNode]
        Sorted by subject display string (named subjects before bnodes).
    """
    pairs = _prefix_pairs(nsmgr)

    referenced_bnodes = {o for o in foreground.objects() if isinstance(o, BNode)}
    subjects = set(foreground.subjects())
    top_level = [
        s
        for s in subjects
        if isinstance(s, URIRef) or (isinstance(s, BNode) and s not in referenced_bnodes)
    ]

    nodes: list[SubjectNode] = []
    for subj in top_level:
        is_bnode = isinstance(subj, BNode)
        nodes.append(
            SubjectNode(
                subject_uri=str(subj),
                subject_display="[ ]" if is_bnode else _to_prefixed(subj, pairs),
                type_label=_type_local_names(subj, pairs, foreground, backdrop),
                is_bnode=is_bnode,
                properties=_properties_for(
                    subj, foreground, backdrop, pairs, frozenset({subj}) if is_bnode else frozenset()
                ),
            )
        )

    nodes.sort(key=lambda n: (n.is_bnode, n.subject_display.lower()))
    return nodes


def build_backlinks(foreground: Graph, nsmgr: NamespaceManager) -> dict[str, list[tuple[str, str]]]:
    """
    Inverse index ``object-URI -> [(subject_display, predicate_display), ...]``.

    Lets the widget answer "what references this URI?" for the selected
    subject.  Scope is the *foreground* graph only (the currently loaded
    files); a referent defined purely in the backdrop has no backlinks here.

    Parameters
    ----------
    foreground : rdflib.Graph
        The merged selected files.
    nsmgr : NamespaceManager
        Prefix map for display shortening.

    Returns
    -------
    dict[str, list[tuple[str, str]]]
        Keyed by full object-URI string; values are ``(subject, predicate)``
        display pairs, de-duplicated and sorted.
    """
    pairs = _prefix_pairs(nsmgr)
    index: dict[str, set[tuple[str, str]]] = {}
    for subj, pred, obj in foreground:
        if isinstance(obj, URIRef) and isinstance(subj, URIRef):
            index.setdefault(str(obj), set()).add(
                (_to_prefixed(subj, pairs), _to_prefixed(pred, pairs))
            )
    return {uri: sorted(refs) for uri, refs in index.items()}
