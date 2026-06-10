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
- ``qudt:numericValue`` / ``qudt:unit`` / ``qudt:standardUncertainty``
  / ``qudt:hasQuantityKind`` — extracted by
  :meth:`get_individual_property_values` from ``qudt:QuantityValue``
  blank nodes

SPARQL Bindings
---------------
The two SPARQL-string-building methods on :class:`OntologyManager`
(:meth:`get_classes_with_individuals`,
:meth:`get_individual_property_values`) route caller-supplied URIs
through :mod:`dynamat.ontology.query.binding_helpers` and hand the
resulting dict to :meth:`SPARQLExecutor.execute_query` as the
``bindings`` keyword (which forwards to
:func:`rdflib.plugins.sparql.prepareQuery` ``initBindings``).
Per-method ``SPARQL Bindings`` sections enumerate the structural
interpolations vs the value bindings.  Hardening rationale and the
docstring schema live in
``memory/project_sparql_fstring_hardening.md``.

Related Modules
---------------
- :mod:`dynamat.ontology.core` — :class:`OntologyLoader` and
  :class:`NamespaceManager`
- :mod:`dynamat.ontology.query` — :class:`SPARQLExecutor` and
  :class:`DomainQueries`
- :mod:`dynamat.ontology.query.binding_helpers` — clause + binding
  builders consumed by the two SPARQL-building methods
- :mod:`dynamat.ontology.cache` — :class:`MetadataCache`
- :mod:`dynamat.ontology.schema` — :class:`GUISchemaBuilder` and the
  :class:`ClassMetadata` payload
- :mod:`dynamat.ontology.qudt` — :class:`QUDTManager`
- :mod:`dynamat.config` — default paths and runtime configuration
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

# Import specialized components
from .core import NamespaceManager, OntologyLoader
from .query import DomainQueries, SHPBDomainQueries, SPARQLExecutor
from .query.binding_helpers import bind_literal, bind_uri, finalize
from .cache import MetadataCache
from .schema import (
    ClassMetadata,
    DisplayPropertyEntry,
    GUISchemaBuilder,
    SelectorRoleEntry,
)
from .qudt import QUDTManager

from ..config import config

logger = logging.getLogger(__name__)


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

        # Counter bumped by every writer that produces a TTL under
        # user_data/ — specimens, mechanical tests, lattice designs,
        # manufacturing / FEA model bundles.  Mirrors ``reload_count``
        # but tracks disk state, not ontology state, so the two can
        # advance independently.  See :meth:`get_instance_index` for the
        # consumer protocol and :meth:`bump_disk_reload_count` for the
        # producer side.
        self.disk_reload_count: int = 0

        # Shared :class:`InstanceQueryBuilder` registry keyed by
        # ``(resolved_directory, class_uri, file_pattern, recursive)``.
        # Each entry pairs the builder with its snapshot of
        # ``disk_reload_count`` taken at last scan; a mismatch on read
        # triggers a re-scan in place (preserving builder identity).
        # Cleared by :meth:`reload_ontology` because builders capture
        # the namespace registry at construction.
        from .query.instance_query_builder import InstanceQueryBuilder
        self._InstanceQueryBuilder = InstanceQueryBuilder
        self._instance_indices: dict[
            tuple[str, str, str, bool],
            tuple[InstanceQueryBuilder, int],
        ] = {}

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

    def get_selector_roles(self, class_uri: str) -> Dict[str, List[SelectorRoleEntry]]:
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

    def get_display_properties(self, class_uri: str) -> List[DisplayPropertyEntry]:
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

    def get_all_individuals(self, class_uri: str | None = None, include_subclasses: bool = True) -> List[str]:
        """
        Return URIs of individuals of a class — legacy-compatibility shim.

        Kept in the URI-list shape for callers that pre-date the richer
        dict payloads returned by
        :meth:`DomainQueries.get_instances_of_class`.

        Parameters
        ----------
        class_uri : str or None, optional
            Target class URI; ``None`` returns all individuals in the
            graph.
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

    def get_classes_with_individuals(self) -> List[Dict[str, str]]:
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
    
    def get_all_classes(self) -> List[str]:
        """Get all classes defined in the ontology."""
        return self.domain_queries.get_all_classes()
    
    def get_individual_property_values(self, individual_uri: str, property_uris: List[str]) -> Dict[str, Any]:
        """
        Fetch property values for one individual, unwrapping QuantityValue BNodes.

        For each requested property runs a SPARQL query that follows
        the object through a possible ``qudt:QuantityValue`` blank node
        and extracts ``qudt:numericValue``, ``qudt:unit``,
        ``qudt:standardUncertainty``, and ``qudt:hasQuantityKind``.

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
              a plain string.
            - ``qudt:QuantityValue`` BNode (single value): dict with
              keys ``value`` (float), ``unit`` (str), ``pattern``
              (``'quantity_value'``), plus optional ``uncertainty``
              (float) and ``quantity_kind`` (str).
            - Multi-valued property: list of strings.

        SPARQL Bindings
        ---------------
        Value bindings (via ``initBindings``, re-minted per property
        iteration since each query is independent):

        - ``individual_uri`` → ``URIRef`` in subject position.
        - ``prop_uri`` → ``URIRef`` in predicate position.
        """
        # Build SPARQL query to get all requested properties
        property_values = {}

        for prop_uri in property_uris:
            # Extract full QuantityValue data (value, unit, uncertainty)
            # when the property points to a QV BNode, otherwise return
            # the raw literal/URI as a string.
            bindings: dict = {}
            subj_ref = bind_uri(bindings, individual_uri)
            prop_ref = bind_uri(bindings, prop_uri)
            query = f"""
            PREFIX qudt: <http://qudt.org/schema/qudt/>
            SELECT ?value ?unit ?uncertainty ?quantityKind WHERE {{
                {subj_ref} {prop_ref} ?raw .
                OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
                OPTIONAL {{ ?raw qudt:unit ?unit }}
                OPTIONAL {{ ?raw qudt:standardUncertainty ?uncertainty }}
                OPTIONAL {{ ?raw qudt:hasQuantityKind ?quantityKind }}
                BIND(COALESCE(?qvValue, ?raw) AS ?value)
            }}
            """

            results = self.sparql_executor.execute_query(query, bindings=finalize(bindings))

            if results:
                # Check if property has multiple values
                if len(results) == 1:
                    row = results[0]
                    unit = row.get('unit')
                    if unit:
                        # QuantityValue BNode — return full measurement dict
                        qv_data = {
                            'value': float(str(row['value'])),
                            'unit': str(unit),
                            'pattern': 'quantity_value',
                        }
                        uncertainty = row.get('uncertainty')
                        if uncertainty is not None:
                            qv_data['uncertainty'] = float(str(uncertainty))
                        quantity_kind = row.get('quantityKind')
                        if quantity_kind:
                            qv_data['quantity_kind'] = str(quantity_kind)
                        property_values[prop_uri] = qv_data
                    else:
                        # Simple literal or URI — return as string
                        property_values[prop_uri] = str(row['value'])
                else:
                    # Multiple values - return as list
                    values = [str(result['value']) for result in results]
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
        re-scan in place.  Call this from every writer whose output is
        indexed by :meth:`get_instance_index` — currently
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
        calls return the same builder.  When :attr:`disk_reload_count`
        has advanced since the last scan (a writer bumped it), the
        builder is re-scanned in place before return so the index
        graph stays current without breaking widgets that hold the
        builder reference.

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
        """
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
        entry = self._instance_indices.get(key)

        if entry is not None:
            builder, snapshot = entry
            if snapshot == self.disk_reload_count:
                return builder
            # Stale — re-scan in place.  The builder's index_graph is
            # not cleared before rescanning, mirroring the long-standing
            # behaviour of pre-Layer-2 callers that called
            # ``scan_and_index`` again on the same builder after a save.
            for d in directories:
                if d.exists():
                    builder.scan_and_index(
                        d, class_uri, file_pattern, recursive=recursive,
                    )
            self._instance_indices[key] = (builder, self.disk_reload_count)
            return builder

        builder = self._InstanceQueryBuilder(self)
        for d in directories:
            if d.exists():
                builder.scan_and_index(
                    d, class_uri, file_pattern, recursive=recursive,
                )
        self._instance_indices[key] = (builder, self.disk_reload_count)
        return builder
    
    def get_statistics(self) -> Dict[str, Any]:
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
    
