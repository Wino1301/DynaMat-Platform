"""
Central orchestrator for the DynaMat ontology package.

Role
----
Wires every ontology sub-package together into one public entry point.
Loads TTL files via :class:`OntologyLoader`, registers prefixes with
:class:`NamespaceManager`, runs SPARQL via :class:`SPARQLExecutor`,
caches class metadata in :class:`MetadataCache`, produces form schemas
through :class:`GUISchemaBuilder`, and resolves units via
:class:`QUDTManager`. External callers import
``from dynamat.ontology import OntologyManager`` and use it as the
single public handle for the ontology layer; nothing outside this
module should construct the individual components by hand.

Ontology Terms
--------------
- ``owl:NamedIndividual`` — filter in :meth:`get_classes_with_individuals`
- ``gui:allowsUserCreation`` — marks classes that may be authored by
  users in the Individual Manager
- ``rdf:type`` / ``rdfs:label`` — used to discover classes and their
  human-readable names
- ``qudt:QuantityValue`` (``qudt:numericValue`` / ``qudt:unit`` /
  ``qudt:standardUncertainty`` / ``qudt:hasQuantityKind``) and
  ``qudt:lowerBound`` / ``qudt:upperBound`` — point-value and bounds
  blank nodes, read by :meth:`get_individual_property_values` through
  :func:`dynamat.ontology.query.quantity_helpers.extract_measurement_dict`

SPARQL Bindings
---------------
The one SPARQL-string-building method on :class:`OntologyManager`
(:meth:`get_classes_with_individuals`) routes caller-supplied values
through :mod:`dynamat.ontology.query.binding_helpers` and hands the
resulting dict to :meth:`SPARQLExecutor.execute_query` as the
``bindings`` keyword (which forwards to
:func:`rdflib.plugins.sparql.prepareQuery` ``initBindings``).
Its ``SPARQL Bindings`` section enumerates the structural
interpolations vs the value bindings.
:meth:`get_individual_property_values` walks the graph directly and
builds no query.  Hardening rationale and the
docstring schema live in
``memory/project_sparql_fstring_hardening.md``.

Related Modules
---------------
- :mod:`dynamat.ontology.core` — :class:`OntologyLoader` and
  :class:`NamespaceManager`
- :mod:`dynamat.ontology.query` — :class:`SPARQLExecutor` and
  :class:`DomainQueries`
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by the SPARQL-building method
- :mod:`dynamat.ontology.query.quantity_helpers` — the shared
  measurement-BNode reader behind :meth:`get_individual_property_values`
- :mod:`dynamat.ontology.cache` — :class:`MetadataCache`
- :mod:`dynamat.ontology.schema` — :class:`GUISchemaBuilder` and the
  :class:`ClassMetadata` payload
- :mod:`dynamat.ontology.qudt` — :class:`QUDTManager`
- :mod:`dynamat.config` — default paths and runtime configuration
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from rdflib import Graph, Literal, URIRef

# Import specialized components
from .core import NamespaceManager, OntologyLoader
from .query import DomainQueries, SHPBDomainQueries, SPARQLExecutor
from .query.binding_helpers import bind_literal, finalize
from .query.quantity_helpers import (
    extract_measurement_dict, is_quantity_value_bnode, preferred_measurement,
)
from .cache import MetadataCache
from .schema import (
    ClassMetadata,
    DisplayPropertyEntry,
    GUISchemaBuilder,
    SelectorRoleEntry,
)
from .qudt import QUDTManager


if TYPE_CHECKING:
    from .query.instance_query_builder import InstanceQueryBuilder
    from .query.reference_index import ReferenceIndex

logger = logging.getLogger(__name__)


def _scalar_string(graph: Graph, obj: Any) -> str:
    """
    Render one property object as the string a population rule consumes.

    A literal renders through its Python value (``"2700.0"``, not the
    lexical ``"2700.00"``), a point-value BNode through its numeric
    value, anything else through ``str``.  Matches what the retired
    SPARQL path produced for scalars and list members.

    Parameters
    ----------
    graph : rdflib.Graph
        Graph holding *obj*'s triples.
    obj : Any
        Object of a property triple.

    Returns
    -------
    str
        The display string.
    """
    if is_quantity_value_bnode(graph, obj):
        for value in graph.objects(obj, URIRef("http://qudt.org/schema/qudt/numericValue")):
            if isinstance(value, Literal):
                obj = value
                break
    if isinstance(obj, Literal):
        return str(obj.toPython())
    return str(obj)


class OntologyManager:
    """
    Central orchestrator for the DynaMat ontology package.

    Wires the five specialised sub-packages (core, query, cache, schema,
    qudt) together and exposes a small public surface that the GUI and
    analysis modules depend on: form-metadata builders, individual
    lookups, namespace shortcuts, and cache-management utilities. Loads
    the ontology graph eagerly at construction; callers never interact
    with the underlying sub-components directly.

    Parameters
    ----------
    ontology_dir : Path or None, optional
        Directory containing the ontology TTL tree. Defaults to this
        module's own directory (``src/dynamat/ontology/``) when
        ``None``.

    Attributes
    ----------
    ontology_dir : Path
        Root directory used by :class:`OntologyLoader`.
    loader : OntologyLoader
        Owns the loaded ``rdflib.Graph``.
    namespace_manager : NamespaceManager
        Prefix registry populated from the loaded graph.
    cache : MetadataCache
        Shared cache used by the schema builder.
    qudt_manager : QUDTManager
        Unit / quantity-kind registry loaded at init.
    sparql_executor : SPARQLExecutor
        Prefix-injecting executor for all SPARQL queries.
    domain_queries : DomainQueries
        High-level domain-query API (individuals, classes, SHPB series).
    shpb_queries : SHPBDomainQueries
        SHPB-specialised query API (bar / specimen / material / gauge
        property batch lookups).  Independent of :attr:`domain_queries`
        — see :class:`SHPBDomainQueries` for scope.
    gui_schema_builder : GUISchemaBuilder
        Builds :class:`ClassMetadata` payloads for form construction.
    disk_reload_count : int
        Counter bumped by GUI writers after producing a user-data TTL;
        :meth:`get_instance_index` re-indexes every file of a builder
        whose snapshot lags it.  Not bumped by headless producers or
        sync pulls, so no index relies on it to see a change: both
        disk-backed indices re-stat their files on every read.
    reload_count : int
        Monotonically increasing sentinel bumped by every call to
        :meth:`reload_ontology`.  Downstream components that hold their
        own caches (e.g. :class:`dynamat.gui.core.FormManager`'s form
        and metadata caches) compare the current value to a snapshot
        and invalidate locally when the counter has moved — complements
        the explicit ``self.cache.clear_all_caches()`` /
        ``self.sparql_executor.clear_cache()`` calls used for the
        directly-owned caches.  Starts at ``0`` after the initial load.
    """

    def __init__(self, ontology_dir: Path | None = None):
        # Determine ontology directory — default to this module's own directory
        if ontology_dir is None:
            ontology_dir = Path(__file__).parent

        self.ontology_dir = Path(ontology_dir)
        self.reload_count: int = 0

        # Counter bumped by the GUI writers that produce a TTL under
        # user_data/ — specimens, mechanical tests, lattice designs,
        # manufacturing / FEA model bundles.  Mirrors ``reload_count``
        # but tracks disk state, not ontology state, so the two can
        # advance independently.  A bump forces a full re-index on the
        # next read; new and changed files are found by stat without it.
        # See :meth:`get_instance_index` for the consumer protocol and
        # :meth:`bump_disk_reload_count` for the producer side.
        self.disk_reload_count: int = 0

        # Shared :class:`InstanceQueryBuilder` registry keyed by
        # ``(resolved_directory, class_uri, file_pattern, recursive)``.
        # Each entry pairs the builder with its snapshot of
        # ``disk_reload_count`` taken at last scan.  Every read refreshes
        # the builder in place by file stamp (preserving builder
        # identity); a counter mismatch forces a full re-index.
        # Cleared by :meth:`reload_ontology` because builders capture
        # the namespace registry at construction.
        from .query.instance_query_builder import InstanceQueryBuilder
        self._InstanceQueryBuilder = InstanceQueryBuilder
        self._instance_indices: dict[
            tuple[str, str, str, bool],
            tuple[InstanceQueryBuilder, int],
        ] = {}

        # Guards ``_instance_indices`` and ``_instance_prefetch``, both of
        # which are mutated from background prefetch threads as well as
        # the GUI thread.  Never held while waiting on a prefetch event —
        # see :meth:`get_instance_index`.
        self._instance_lock = threading.Lock()

        # Keys with a scan currently in flight → the event that fires
        # when it lands.  :meth:`get_instance_index` waits on this so a
        # caller that arrives mid-scan blocks and then receives a
        # *complete* index rather than a partial one.
        self._instance_prefetch: dict[tuple[str, str, str, bool], threading.Event] = {}

        # Shared :class:`ReferenceIndex` registry keyed by the resolved
        # root tuple.  Unlike the instance indices these refresh
        # themselves by file mtime on every lookup, so they carry no
        # ``disk_reload_count`` snapshot and survive
        # :meth:`reload_ontology`.  The lock guards the dict only; each
        # index serialises its own refresh.
        self._reference_indices: dict[tuple[str, ...], ReferenceIndex] = {}
        self._reference_lock = threading.Lock()

        # Initialize components that don't need the loaded graph yet
        self.loader = OntologyLoader(self.ontology_dir)
        self.cache = MetadataCache()
        self.qudt_manager = QUDTManager()

        # Load ontology and wire up graph-dependent components
        self._initialize()

        logger.info(f"Ontology manager initialized with {self.loader.get_files_loaded_count()} TTL files")

    def _initialize(self):
        """Load ontology files and wire up every graph-dependent component."""
        # Load ontology files
        graph = self.loader.load_ontology_files()

        self._wire_graph_dependent_components(graph)

        # Load QUDT data after initialization
        logger.info("Loading QUDT units data...")
        self.qudt_manager.load()
        logger.info("QUDT units loaded successfully")

    def _wire_graph_dependent_components(self, graph):
        """Rebuild every component that holds a direct graph reference.

        Called from :meth:`_initialize` on first construction and from
        :meth:`reload_ontology` after the loader swaps its graph object.
        Re-instantiating SPARQLExecutor / DomainQueries / GUISchemaBuilder
        is required because they capture *graph* at construction time;
        without this rewire, post-reload queries would still execute
        against the pre-reload (stale) graph reference.
        """
        # Setup namespaces against the loaded graph
        self.namespace_manager = NamespaceManager(graph)
        self.namespace_manager.setup_graph_namespaces(graph)

        # Initialize query and schema components
        self.sparql_executor = SPARQLExecutor(graph, self.namespace_manager)
        self.domain_queries = DomainQueries(self.sparql_executor, self.namespace_manager, self.qudt_manager)
        self.shpb_queries = SHPBDomainQueries(self)
        self.gui_schema_builder = GUISchemaBuilder(
            self.sparql_executor,
            self.namespace_manager,
            self.cache,
            self.qudt_manager,
        )
    
    # ============================================================================
    # PRIMARY INTERFACE - Used by form_builder.py
    # ============================================================================
    
    def get_class_metadata_for_form(self, class_uri: str) -> ClassMetadata:
        """
        Build the :class:`ClassMetadata` payload used by the form builder.

        Delegates to :meth:`GUISchemaBuilder.get_class_metadata_for_form`.

        Parameters
        ----------
        class_uri : str
            Ontology class URI (prefixed or full form).

        Returns
        -------
        ClassMetadata
            Fully populated class metadata with properties organised
            into form groups.
        """
        return self.gui_schema_builder.get_class_metadata_for_form(class_uri)

    def get_selector_roles(self, class_uri: str) -> dict[str, list[SelectorRoleEntry]]:
        """
        Query ``gui:hasSelectorRole`` annotations for entity selector widgets.

        Delegates to :meth:`GUISchemaBuilder.get_selector_roles`.

        Parameters
        ----------
        class_uri : str
            Full OWL class URI.

        Returns
        -------
        dict
            Mapping of role (``column`` / ``detail`` / ``filter``) to
            list of property row dicts, sorted by
            ``gui:hasDisplayOrder``.
        """
        return self.gui_schema_builder.get_selector_roles(class_uri)

    def get_display_properties(self, class_uri: str) -> list[DisplayPropertyEntry]:
        """
        Query properties carrying ``gui:hasDisplayName`` for read-only display panels.

        Delegates to :meth:`GUISchemaBuilder.get_display_properties`.

        Parameters
        ----------
        class_uri : str
            Full OWL class URI.

        Returns
        -------
        list of dict
            Rows with keys ``uri``, ``display_name``,
            ``display_order``, sorted by ``gui:hasDisplayOrder``.
        """
        return self.gui_schema_builder.get_display_properties(class_uri)

    def get_all_individuals(self, class_uri: str | None = None, include_subclasses: bool = True) -> list[str]:
        """
        Return URIs of individuals of a class — legacy-compatibility shim.

        Kept in the URI-list shape for callers that pre-date the richer
        dict payloads returned by
        :meth:`DomainQueries.get_instances_of_class`.

        Parameters
        ----------
        class_uri : str or None, optional
            Target class URI, full or prefixed (``"dyn:Material"``);
            ``None`` returns all individuals in the graph.
        include_subclasses : bool, optional
            Whether to include individuals of ``rdfs:subClassOf``
            descendants (default ``True``). Ignored when ``class_uri``
            is ``None``.

        Returns
        -------
        list of str
            Individual URIs.
        """
        if class_uri:
            instances = self.domain_queries.get_instances_of_class(class_uri, include_subclasses=include_subclasses)
            return [inst['uri'] for inst in instances]
        else:
            return self.domain_queries.get_all_individuals()

    def get_classes_with_individuals(self) -> list[dict[str, str]]:
        """
        List classes with ``owl:NamedIndividual`` instances and ``gui:allowsUserCreation``.

        Feeds the Individual Manager's class-selector dropdown. Only
        classes annotated ``gui:allowsUserCreation true`` are returned.

        Returns
        -------
        list of dict
            Each dict carries ``uri`` (prefixed form), ``label``
            (``rdfs:label`` text), and ``full_uri`` (absolute URI).

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``):
        - ``dyn_namespace`` → plain ``Literal`` consumed by the
          ``STRSTARTS(STR(?class), ...)`` predicate to restrict
          results to the ``dyn:`` namespace.  Platform-controlled
          (read from :attr:`NamespaceManager.DYN`) but routed through
          the binding helper for consistency.
        """
        dyn_namespace = str(self.namespace_manager.DYN)
        bindings: dict = {}
        ns_ref = bind_literal(bindings, dyn_namespace)

        # Walk rdfs:subClassOf* so a class annotated gui:allowsUserCreation
        # surfaces whenever *any* of its descendants has individuals.  This
        # lets dyn:Material — whose individuals are typed as concrete
        # subclasses (AluminiumAlloy, SteelAlloy, Composite, Metal, Polymer)
        # — appear in the selector even though no individual is typed as
        # dyn:Material directly.  Subclass dispatch in the editor itself
        # happens via the hardcoded "Class Type" combo on the Material form.
        query = f"""
            SELECT DISTINCT ?class ?label
            WHERE {{
                ?individual rdf:type owl:NamedIndividual ;
                           rdf:type ?actualType .
                ?actualType rdfs:subClassOf* ?class .
                ?class rdfs:label ?label ;
                       gui:allowsUserCreation true .
                FILTER(?class != owl:NamedIndividual)
                FILTER(STRSTARTS(STR(?class), {ns_ref}))
            }}
            ORDER BY ?label
        """

        results = self.sparql_executor.execute_query(query, bindings=finalize(bindings))

        # Convert to list of dicts with uri and label
        classes = []
        for result in results:
            class_uri = str(result['class'])
            # Convert full URI to prefixed form (dyn:ClassName)
            if class_uri.startswith(dyn_namespace):
                prefixed_uri = f"dyn:{class_uri[len(dyn_namespace):]}"
            else:
                prefixed_uri = class_uri

            classes.append({
                'uri': prefixed_uri,
                'label': str(result['label']),
                'full_uri': class_uri
            })

        logger.debug(f"Found {len(classes)} classes with individuals")
        return classes

    # ============================================================================
    # NAMESPACE ACCESS - Used by form_builder.py and other components
    # ============================================================================
    
    @property
    def DYN(self):
        """Get the DynaMat namespace."""
        return self.namespace_manager.DYN
    
    @property
    def QUDT(self):
        """Get the QUDT namespace."""
        return self.namespace_manager.QUDT
    
    @property
    def UNIT(self):
        """Get the UNIT namespace."""
        return self.namespace_manager.UNIT
    
    @property
    def QKDV(self):
        """Get the quantity kind namespace."""
        return self.namespace_manager.QKDV
    
    # ============================================================================
    # COMPONENT ACCESS
    # ============================================================================
    
    @property
    def graph(self):
        """Get the RDF graph."""
        return self.loader.get_graph()
    
    @property
    def classes_cache(self):
        """Get the classes cache - used by form_builder.py for cache clearing."""
        return self.cache.classes_cache
    
    @property
    def properties_cache(self):
        """Get the properties cache."""  
        return self.cache.properties_cache
    
    # ============================================================================
    # QUERY METHODS - Consolidated common operations
    # ============================================================================
    
    def get_all_classes(self) -> list[str]:
        """Get all classes defined in the ontology."""
        return self.domain_queries.get_all_classes()
    
    def get_individual_property_values(
        self, individual_uri: str, property_uris: list[str],
    ) -> dict[str, Any]:
        """
        Fetch property values for one individual, unwrapping measurement BNodes.

        Walks the ontology graph for each requested property.  A
        measurement object (a ``qudt:QuantityValue`` point value or a
        ``qudt:lowerBound`` / ``qudt:upperBound`` corridor,
        ``dyn:BoundsQuantityValueShape``) is read by the shared
        :func:`~dynamat.ontology.query.quantity_helpers.extract_measurement_dict`,
        the same reader behind :class:`InstanceQueryBuilder` and the
        catalog editor, so a population rule fills a point-value or
        corridor widget with the shape it would get from any other load
        path.

        Parameters
        ----------
        individual_uri : str
            Full URI of the individual.
        property_uris : list of str
            Full URIs of the properties to retrieve.

        Returns
        -------
        dict
            Mapping of ``property_uri`` → value. Shape depends on the
            bound object:

            - Scalar literal or object URI (single value): returned as
              a plain string (a literal via its Python value, so
              ``"2700.0"`` for an ``xsd:double``).
            - ``qudt:QuantityValue`` BNode (single value): the
              :class:`~dynamat.ontology.types.QuantityValueDict` with
              ``pattern`` ``'quantity_value'``, ``value`` (float),
              ``unit``, plus ``uncertainty`` / ``quantity_kind`` when
              the BNode carries them.  Read with
              ``include_provenance=False``: the rule copies the value
              into another subject's form, and the individual's
              ``dc:source`` / citation do not describe that copy.
            - Bounds BNode (single value): the
              :func:`~dynamat.ontology.query.quantity_helpers.extract_bounds_dict`
              dict — ``pattern`` (``'bounds'``), ``lower_bound`` /
              ``upper_bound`` (float), plus ``unit`` /
              ``quantity_kind`` only when the BNode carries them
              (absent on a corridor written before 2026-12-25).
            - Several point values (a Literature value beside the
              Consensus one): the measurement dict of the one
              :func:`~dynamat.ontology.query.quantity_helpers.preferred_measurement`
              takes, by the property's value-role order, then by
              ``dc:source`` (Consensus first while
              ``config.PREFER_CONSENSUS_VALUES`` is on).
            - Any other multi-valued property: list of strings (a
              point-value BNode contributes its numeric value).
            - Property with no triple on the individual: key absent.

        Notes
        -----
        This used to be one SPARQL query per property that recognised a
        point value by a bound ``qudt:unit`` row.  The graph walk
        recognises it by ``rdf:type qudt:QuantityValue`` instead (every
        writer types it), so a typed point value without a unit now
        comes back as a dict rather than its bare number.
        """
        graph = self.graph
        subject = URIRef(str(individual_uri))
        property_values: dict[str, Any] = {}

        for prop_uri in property_uris:
            objects = list(graph.objects(subject, URIRef(str(prop_uri))))
            if not objects:
                continue
            if len(objects) == 1:
                measurement = extract_measurement_dict(
                    graph, objects[0], include_provenance=False,
                )
                property_values[prop_uri] = (
                    measurement if measurement is not None
                    else _scalar_string(graph, objects[0])
                )
            elif (preferred := preferred_measurement(
                    graph, objects, URIRef(str(prop_uri)))) is not None:
                # Several point values (a Literature value beside the
                # Consensus one): the one every reader takes.
                property_values[prop_uri] = extract_measurement_dict(
                    graph, preferred, include_provenance=False,
                )
            else:
                values = [_scalar_string(graph, obj) for obj in objects]
                property_values[prop_uri] = values
                logger.debug(f"Property {prop_uri} has {len(values)} values: {values}")

        return property_values

    # ============================================================================
    # UTILITY METHODS
    # ============================================================================
    
    def reload_ontology(self):
        """
        Reload the ontology graph and invalidate every downstream cache.

        Discards the loader's existing graph (via
        :meth:`OntologyLoader.reload_ontology`, which replaces
        ``self.graph`` with a fresh :class:`rdflib.Graph` before
        re-parsing every file), clears the metadata cache and the
        SPARQL executor's query cache, then rewires every
        graph-dependent component against the new graph.  Increments
        :attr:`reload_count` after the reload completes so sibling
        caches (e.g. :class:`dynamat.gui.core.FormManager`'s form
        cache) can detect staleness lazily by comparing the current
        sentinel to their own snapshot.

        Prior implementation called :meth:`_initialize` which in turn
        called :meth:`OntologyLoader.load_ontology_files` — that path
        re-parses TTL files onto the *existing* graph object, leaving
        triples removed since the last load (deletions via the
        Individual Manager, for example) silently present.  Using
        :meth:`OntologyLoader.reload_ontology` guarantees a fresh
        graph instance every time.

        A reload that raises (a TTL file that does not parse) leaves the
        previous graph in place, still wired to every component, and
        :attr:`reload_count` unmoved: the loader restores its last good
        graph before the error propagates.  Only the caches are lost,
        and they refill from that graph.
        """
        logger.info("Reloading ontology...")

        # Clear all caches
        self.cache.clear_all_caches()
        self.sparql_executor.clear_cache()
        # Drop disk-backed instance indices — builders captured the
        # pre-reload namespace registry at construction.
        self._instance_indices.clear()

        # Replace the loader's graph and re-parse every TTL file.
        graph = self.loader.reload_ontology()
        self._wire_graph_dependent_components(graph)

        self.reload_count += 1
        logger.info(f"Ontology reloaded successfully (reload_count={self.reload_count})")

    def clear_caches(self):
        """
        Clear the metadata cache and the SPARQL executor's query cache.

        Also drops :class:`DomainQueries`'s per-class instance cache,
        which sits one level above the SPARQL executor's query cache
        (instance results are decoded into ``InstanceResult`` dicts and
        memoised post-decode).  Leaves the loaded graph intact — use
        :meth:`reload_ontology` if the underlying TTL files changed.
        """
        self.cache.clear_all_caches()
        self.sparql_executor.clear_cache()
        self.domain_queries.clear_caches()
        logger.info("All caches cleared")

    # ============================================================================
    # DISK-BACKED INSTANCE INDICES
    # ============================================================================

    def bump_disk_reload_count(self) -> None:
        """
        Signal that a writer produced or replaced a user_data TTL file.

        Increments :attr:`disk_reload_count`; cached
        :class:`InstanceQueryBuilder` snapshots in
        :attr:`_instance_indices` detect the mismatch on next read and
        re-index every file in place.  Not needed for the index to see
        a new or changed file (each read re-stats the files); it covers
        a rewrite that kept the file's size and mtime.  Call this from
        every writer whose output is indexed by
        :meth:`get_instance_index` — currently
        :class:`InstanceWriter.write_instance` /
        ``write_multi_instance_file`` / ``update_instance``, the
        lattice :func:`write_model_bundle`, and
        :class:`GeometryDesignWriter` save paths.

        Cheap (single int increment); safe to call from any writer
        regardless of whether anyone is actually reading the index.
        """
        self.disk_reload_count += 1

    def get_instance_index(
        self,
        directory: "Path | Sequence[Path]",
        class_uri: str,
        file_pattern: str = "*.ttl",
        *,
        recursive: bool = False,
    ) -> "InstanceQueryBuilder":
        """
        Return a shared :class:`InstanceQueryBuilder` for *directory*.

        Registry-style accessor that replaces per-widget
        ``InstanceQueryBuilder(om)`` + ``builder.scan_and_index(...)``
        boilerplate.  Cache key is
        ``(resolved_directories, class_uri, file_pattern, recursive)``;
        first call for a key constructs the builder and scans, later
        calls return the same builder, refreshed in place first
        (:meth:`InstanceQueryBuilder.refresh`): files that are new or
        whose ``(st_mtime_ns, st_size)`` changed are re-indexed and
        vanished ones dropped, whoever wrote them — a GUI writer, a
        ``dynamat`` CLI in another process, a data-repo pull.  When
        :attr:`disk_reload_count` has advanced since the last read (a
        platform writer bumped it), every file is re-indexed, which
        also catches a rewrite that kept size and mtime.  Widgets that
        hold the builder reference keep a current index.

        Parameters
        ----------
        directory : pathlib.Path or sequence of pathlib.Path
            Directory (or directories) to scan.  A sequence indexes
            every directory into the same builder — the export-control
            read-union case, e.g. ``config.specimen_roots()`` so
            restricted specimens appear alongside syncable ones.
            Missing directories are tolerated — the builder is
            registered with an empty (or partial) index and the caller
            sees only what exists on disk.
        class_uri : str
            Full class URI to filter on, forwarded to
            :meth:`InstanceQueryBuilder.scan_and_index`.
        file_pattern : str, optional
            Glob for TTL files.  Defaults to ``"*.ttl"``.
        recursive : bool, optional
            Forwarded to :meth:`InstanceQueryBuilder.scan_and_index`.
            Defaults to ``False``.

        Returns
        -------
        InstanceQueryBuilder
            Shared builder for the requested key.  Multiple callers
            that request the same key receive the same instance.

        Notes
        -----
        **This call blocks until the index is complete.**  If
        :meth:`prefetch_instance_index` has a scan in flight for the
        same key, this waits for it rather than returning a partial
        index or starting a second scan — a caller can never observe a
        half-built index, so no consumer needs refresh-on-ready wiring.
        In the common case the prefetch finished long before the user
        navigated here and the wait is zero.

        **Every later call pays a stat pass** over the indexed files
        (about 0.1 s for the ~290 specimen records on the real data
        tree) plus a parse of each changed file.

        Safe to call from any thread; :attr:`_instance_lock` is held
        only for registry reads and writes, never across a scan.
        """
        directories, key = self._instance_index_key(
            directory, class_uri, file_pattern, recursive,
        )

        # Wait out any prefetch already scanning this key.  The lock is
        # released before waiting: the prefetch worker needs it to
        # publish its result, so holding it here would deadlock.
        with self._instance_lock:
            pending = self._instance_prefetch.get(key)
        if pending is not None:
            logger.debug(f"Waiting on in-flight index prefetch for {class_uri}")
            pending.wait()

        with self._instance_lock:
            entry = self._instance_indices.get(key)

        if entry is None:
            return self._build_instance_index(
                directories, key, class_uri, file_pattern, recursive,
            )

        # Refresh in place, *outside* the lock: a forced re-parse is
        # seconds of disk I/O and must not stall readers of other keys.
        # The counter is read before refreshing, so a bump during the
        # refresh leaves the entry stale for the next read.
        builder, snapshot = entry
        current = self.disk_reload_count
        builder.refresh(
            directories, class_uri, file_pattern, recursive=recursive,
            force=snapshot != current,
        )
        if snapshot != current:
            with self._instance_lock:
                self._instance_indices[key] = (builder, current)
        return builder

    def _instance_index_key(
        self,
        directory: "Path | Sequence[Path]",
        class_uri: str,
        file_pattern: str,
        recursive: bool,
    ) -> "tuple[list[Path], tuple[str, str, str, bool]]":
        """Resolve *directory* to a path list plus its registry cache key."""
        directories = (
            [Path(directory)] if isinstance(directory, (str, Path))
            else [Path(d) for d in directory]
        )
        key = (
            tuple(str(d.resolve()) for d in directories),
            class_uri,
            file_pattern,
            recursive,
        )
        return directories, key

    def _build_instance_index(
        self,
        directories: list[Path],
        key: tuple,
        class_uri: str,
        file_pattern: str,
        recursive: bool,
    ) -> "InstanceQueryBuilder":
        """
        Construct and scan a fresh builder, then publish it to the registry.

        Runs the scan *outside* :attr:`_instance_lock` — a cold specimen
        scan is seconds of disk I/O and must not block a concurrent
        reader of a different key.  The builder is private to this call
        until the final publish, so nothing can observe it half-scanned.

        Notes
        -----
        The ``disk_reload_count`` snapshot is taken *before* scanning,
        not after.  A writer that bumps the counter mid-scan must leave
        the entry looking stale so the next read re-scans; stamping the
        post-scan value would silently swallow that write.
        """
        snapshot = self.disk_reload_count
        builder = self._InstanceQueryBuilder(self)
        for d in directories:
            if d.exists():
                builder.scan_and_index(
                    d, class_uri, file_pattern, recursive=recursive,
                )

        with self._instance_lock:
            self._instance_indices[key] = (builder, snapshot)
        return builder

    def prefetch_instance_index(
        self,
        directory: "Path | Sequence[Path]",
        class_uri: str,
        file_pattern: str = "*.ttl",
        *,
        recursive: bool = False,
    ) -> bool:
        """
        Start scanning an instance index on a background thread.

        Fire-and-forget warm-up for indexes the GUI will need later but
        does not need to *construct* itself.  The specimen index is the
        motivating case: :class:`SpecimenFormWidget` only consumes it
        when the user opens "Load Existing Specimen", yet scanning it
        costs ~850 ms warm and ~3.5 s cold (mostly per-file disk
        latency, not parsing).  Kicking the scan off at window
        construction moves that cost off the startup path entirely.

        Parameters
        ----------
        directory : pathlib.Path or sequence of pathlib.Path
            Forwarded to :meth:`get_instance_index`.
        class_uri : str
            Full class URI to filter on.
        file_pattern : str, optional
            Glob for TTL files.  Defaults to ``"*.ttl"``.
        recursive : bool, optional
            Forwarded to :meth:`InstanceQueryBuilder.scan_and_index`.

        Returns
        -------
        bool
            ``True`` if a background scan was started, ``False`` if the
            index was already current or a scan was already in flight.

        Notes
        -----
        Callers never handle the result: a later
        :meth:`get_instance_index` for the same key blocks on the scan
        and returns the finished builder, so a user who navigates
        faster than the scan waits rather than seeing a partial list.
        Failures are logged and swallowed — the waiting
        :meth:`get_instance_index` then rebuilds synchronously, which
        is exactly the pre-prefetch behaviour.

        The worker touches only its own :class:`InstanceQueryBuilder`
        and that builder's private index graph; it never reads or
        mutates the main ontology graph, and it issues no SPARQL (the
        scan path uses direct triple access), so it cannot collide with
        GUI-thread queries.  See ``query/README.md`` for the
        ``prepareQuery`` thread-safety contract this relies on.
        """
        directories, key = self._instance_index_key(
            directory, class_uri, file_pattern, recursive,
        )

        with self._instance_lock:
            entry = self._instance_indices.get(key)
            if entry is not None and entry[1] == self.disk_reload_count:
                return False
            if key in self._instance_prefetch:
                return False
            done = threading.Event()
            self._instance_prefetch[key] = done

        def _scan() -> None:
            try:
                self._build_instance_index(
                    directories, key, class_uri, file_pattern, recursive,
                )
            except Exception as e:
                logger.warning(f"Background index prefetch failed for {class_uri}: {e}")
            finally:
                with self._instance_lock:
                    self._instance_prefetch.pop(key, None)
                # Set last, and outside the lock: a waiter wakes and
                # immediately reaches for the lock to read the result.
                done.set()

        threading.Thread(
            target=_scan,
            name=f"dynamat-index-prefetch-{class_uri.rsplit('#', 1)[-1]}",
            daemon=True,
        ).start()
        logger.debug(f"Started background index prefetch for {class_uri}")
        return True

    # ============================================================================
    # DISK-BACKED REVERSE-REFERENCE INDICES
    # ============================================================================

    def get_reference_index(self, roots: "Sequence[Path]") -> "ReferenceIndex":
        """
        Return the shared :class:`ReferenceIndex` watching *roots*.

        Registry-style accessor mirroring :meth:`get_instance_index`: the
        cache key is the tuple of resolved root paths, so every caller
        that asks about the same roots shares one index and the TTL tree
        under them is parsed once per session, then only where files
        changed.

        Parameters
        ----------
        roots : sequence of pathlib.Path
            Directories the index watches recursively, in order.  Missing
            roots are tolerated.

        Returns
        -------
        ReferenceIndex
            Shared index for the root set, indexing the default
            predicates (``prov:used``, ``prov:wasInformedBy``,
            ``prov:hadMember``, ``prov:wasDerivedFrom``, ``dyn:usedDesign``).

        Notes
        -----
        Construction is cheap and does not touch the disk; the first
        :meth:`ReferenceIndex.referrers` call pays the full parse.  The
        index refreshes itself by ``(st_mtime_ns, st_size)`` on every
        lookup instead of trusting :attr:`disk_reload_count`, because
        the headless calibration producers and a data-repo sync pull
        write TTL files without bumping it.  For the same reason it is
        not dropped by :meth:`reload_ontology`: its records hold full
        URIs and never touch the ontology graph or namespace registry.
        """
        from .query.reference_index import ReferenceIndex

        paths = [Path(r) for r in roots]
        key = tuple(str(p.resolve()) for p in paths)
        with self._reference_lock:
            index = self._reference_indices.get(key)
            if index is None:
                index = ReferenceIndex(paths)
                self._reference_indices[key] = index
        return index


    def get_statistics(self) -> dict[str, Any]:
        """
        Produce the unified statistics payload for testing and diagnostics.

        Returns
        -------
        dict
            Nested payload with five top-level keys:

            - ``configuration`` — ontology directory.
            - ``execution`` — cache counters (classes / properties
              cached, hit ratio, SPARQL query-cache size).
            - ``health`` — per-component readiness flags.
            - ``content`` — triple counts, class / individual / namespace
              totals.
            - ``components`` — nested statistics of the loader and
              schema builder.
        """
        cache_stats = self.cache.get_cache_stats()
        query_stats = self.sparql_executor.get_cache_stats()

        return {
            'configuration': {
                'ontology_directory': str(self.ontology_dir),
            },
            'execution': {
                'cache_operations': {
                    'classes_cached': cache_stats.classes_cached,
                    'properties_cached': cache_stats.properties_cached,
                    'cache_hit_ratio': self.cache.get_cache_hit_ratio(),
                    'query_cache_size': query_stats.get('cached_queries', 0)
                }
            },
            'health': {
                'components': {
                    'loader_ready': self.loader.is_loaded(),
                    'qudt_loaded': self.qudt_manager.is_loaded,
                    'graph_initialized': self.graph is not None
                }
            },
            'content': {
                'ontology_data': {
                    'total_triples': self.sparql_executor.count_triples(),
                    'total_classes': len(self.get_all_classes()),
                    'total_individuals': len(self.domain_queries.get_all_individuals()),
                    'namespaces_bound': len(self.namespace_manager.get_all_namespaces())
                }
            },
            'components': {
                'loader': self.loader.get_statistics(),
                'schema_builder': self.gui_schema_builder.get_statistics()
            }
        }
    
