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

from dataclasses import dataclass, field, replace

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS
from rdflib.term import Node

from ....ontology.core.namespace_manager import NamespaceManager

# Object kinds carried on ObjectRef.kind — drives the widget's icon / colour
# and whether the node is click-to-navigate (only KIND_URI).  Public so the
# widget compares against these constants rather than re-hardcoding the strings.
KIND_URI = "uri"
KIND_LITERAL = "literal"
KIND_BNODE = "bnode"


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
            kind=KIND_URI,
            uri=str(obj),
            label=_first_label(obj, backdrop, foreground),
            type_label=_type_local_names(obj, pairs, foreground, backdrop),
        )
    if isinstance(obj, BNode):
        # Cycle guard: a bnode already on the current path renders as a bare
        # reference instead of recursing forever.
        if obj in visited:
            return ObjectRef(display="[ ... ]", kind=KIND_BNODE)
        children = _properties_for(obj, foreground, backdrop, pairs, visited | {obj})
        return ObjectRef(display="", kind=KIND_BNODE, children=children)
    # Literal
    return ObjectRef(
        display=str(obj),
        kind=KIND_LITERAL,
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


# ---------------------------------------------------------------------------
# Activity view: a specimen-rooted tree that follows the dyn:/prov: links so a
# specimen's mechanical tests, models and simulations read as collapsible
# activity branches rather than a flat list of sibling subjects.
# ---------------------------------------------------------------------------

# Section titles, in presentation order, for the nested activity branches.
SECTION_TESTS = "Mechanical Tests"
SECTION_MODELS = "Models"
SECTION_SIMULATIONS = "Simulations"
SECTION_GENERATED_BY = "Generated by"
SECTION_GENERATES = "Generates"
SECTION_ARTIFACTS = "Artifacts"
_SECTION_ORDER = (
    SECTION_TESTS,
    SECTION_MODELS,
    SECTION_SIMULATIONS,
    SECTION_GENERATED_BY,
    SECTION_GENERATES,
    SECTION_ARTIFACTS,
)

# Nicer section labels for well-known predicates.  Any *other* object property
# whose target is a subject in the loaded graph still nests — under a section
# titled by the predicate itself (e.g. ``dyn:hasDataSeries``) — so a specimen's
# whole sub-graph collapses beneath it rather than spilling out as a flat list
# of sibling subjects.  Objects that are *not* loaded subjects (cross-tree
# references: ``dyn:hasMaterial``, ``usedDesign``, ``prov:used`` -> a card)
# stay as inline navigable links on the owning entity.
_CURATED_TITLES = {
    "hasModel": SECTION_MODELS,
    "hasSimulation": SECTION_SIMULATIONS,
    "wasGeneratedBy": SECTION_GENERATED_BY,
    "generated": SECTION_GENERATES,
    "hasAnalysisFile": SECTION_ARTIFACTS,
}


@dataclass(frozen=True)
class EntitySection:
    """A titled group of nested entities under a parent (e.g. ``Simulations``)."""

    title: str
    members: tuple["EntityNode", ...]


@dataclass(frozen=True)
class EntityNode:
    """
    One entity in the activity tree: its own subject plus nested branches.

    Attributes
    ----------
    subject : SubjectNode
        The entity's header + its *own* properties — the activity-link
        predicates whose objects are expanded below have been removed; objects
        that could not be expanded (cross-tree refs, unloaded targets) survive
        as inline link rows.
    sections : tuple[EntitySection, ...]
        Nested activity branches (Tests / Models / Simulations / provenance),
        in :data:`_SECTION_ORDER`.
    """

    subject: SubjectNode
    sections: tuple[EntitySection, ...] = ()


def _section_title(prop: PropertyNode) -> str:
    """Section title a predicate's in-graph objects nest under.

    A curated label for the well-known activity/provenance predicates; the
    predicate's own prefixed form (``dyn:hasDataSeries``) for everything else.
    """
    local = NamespaceManager.extract_local_name(prop.predicate_uri)
    if local.startswith("has") and local.endswith("Test"):
        return SECTION_TESTS
    return _CURATED_TITLES.get(local, prop.predicate_display)


def _build_entity(
    uri: str,
    by_uri: dict[str, SubjectNode],
    consumed: set[str],
) -> EntityNode:
    """Build the :class:`EntityNode` for *uri*, nesting its in-graph referents.

    Every object property whose target is a loaded subject is nested as a
    section member; objects that are not loaded subjects (cross-tree refs,
    literals, bnodes) stay inline on the entity.  *consumed* tracks every URI
    already turned into an entity, so it both guards against provenance cycles
    and ensures each entity nests exactly once (the first owner wins; later
    references show it as an inline link).
    """
    consumed.add(uri)
    node = by_uri[uri]
    own: list[PropertyNode] = []
    sections: dict[str, list[EntityNode]] = {}

    for prop in node.properties:
        expandable: list[str] = []
        remainder: list[ObjectRef] = []
        for obj in prop.objects:
            if obj.kind == KIND_URI and obj.uri in by_uri and obj.uri not in consumed:
                expandable.append(obj.uri)
            else:
                remainder.append(obj)
        if expandable:
            title = _section_title(prop)
            for child_uri in expandable:
                if child_uri not in consumed:  # a sibling may have consumed it
                    sections.setdefault(title, []).append(
                        _build_entity(child_uri, by_uri, consumed)
                    )
        if remainder:
            own.append(replace(prop, objects=tuple(remainder)))

    trimmed = replace(node, properties=tuple(own))
    # Curated sections in their canonical order, then generic predicate
    # sections alphabetically.
    curated = [t for t in _SECTION_ORDER if t in sections]
    generic = sorted(t for t in sections if t not in _SECTION_ORDER)
    section_tuple = tuple(
        EntitySection(
            title=f"{title} ({len(sections[title])})",
            members=tuple(sections[title]),
        )
        for title in (*curated, *generic)
    )
    return EntityNode(subject=trimmed, sections=section_tuple)


def build_activity_tree(
    foreground: Graph,
    backdrop: Graph,
    nsmgr: NamespaceManager,
) -> list[EntityNode]:
    """
    Build a specimen-rooted activity tree from *foreground*.

    Each ``dyn:Specimen`` in the loaded graph becomes a root entity; its
    mechanical tests (``has*Test``), models (``hasModel``) and simulations
    (``hasSimulation``) nest as collapsible branches, and provenance links
    (``prov:wasGeneratedBy`` / ``prov:generated`` / ``dyn:hasAnalysisFile``)
    nest one level deeper so a simulation reads as ``SimRun -> SimResult ->
    artifacts``.  Cross-tree references (calibration cards, lattice designs,
    materials) stay as inline navigable links on the owning entity.

    When no specimen is present, every named subject becomes its own root, so
    the view degrades gracefully for a lone test / calibration file.

    Parameters
    ----------
    foreground : rdflib.Graph
        The selected instance TTL file(s), merged.
    backdrop : rdflib.Graph
        Ontology graph for ``rdfs:label`` / ``rdf:type`` resolution (see
        :func:`build_subject_tree`).
    nsmgr : NamespaceManager
        Prefix map + ``dyn:Specimen`` resolution.

    Returns
    -------
    list[EntityNode]
        Specimen roots first, then any subject not reachable from a specimen.
    """
    nodes = build_subject_tree(foreground, backdrop, nsmgr)
    by_uri = {n.subject_uri: n for n in nodes}

    # resolve_prefixed_uri always returns a URIRef (unknown prefixes fall
    # through opaquely), so no guard is needed for the core dyn: prefix.
    specimen_type = nsmgr.resolve_prefixed_uri("dyn:Specimen")
    specimen_uris = sorted(
        {str(s) for s in foreground.subjects(RDF.type, specimen_type)
         if isinstance(s, URIRef) and str(s) in by_uri}
    )

    consumed: set[str] = set()
    roots: list[EntityNode] = []
    for uri in specimen_uris:
        if uri not in consumed:
            roots.append(_build_entity(uri, by_uri, consumed))
    # Surface anything not reachable from a specimen as its own root, in the
    # display order build_subject_tree already sorted them by.
    for node in nodes:
        if node.subject_uri not in consumed:
            roots.append(_build_entity(node.subject_uri, by_uri, consumed))
    return roots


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
