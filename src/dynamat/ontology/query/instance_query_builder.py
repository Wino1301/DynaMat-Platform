"""
SPARQL-backed index and lazy loader for entity TTL files.

Role
----
Maintains a lightweight in-memory **index graph** separate from the
main ontology graph.  On demand (:meth:`InstanceQueryBuilder.scan_and_index`)
it walks a directory of per-instance TTL folders, extracts a minimal
metadata projection from each file, and stamps the index with the
source file path so the full graph can be re-parsed lazily when the
GUI actually needs it (:meth:`load_full_instance_data`).  Queries
against the index are SPARQL strings run directly on that graph —
this module deliberately bypasses :class:`SPARQLExecutor` because the
index is a distinct graph from the ontology graph executed against
elsewhere.

Ontology Terms
--------------
- ``dyn:Specimen``, ``dyn:MechanicalTest`` and other classes whose
  instances are indexed — caller supplies the class URI.
- ``dyn:hasFilePath``, ``dyn:hasLastIndexed`` — custom index-only
  predicates stamped on every indexed instance (defined on the
  ``dyn:`` namespace attached to the index graph).
- ``qudt:QuantityValue`` — BNode pattern decoded by
  :meth:`_extract_quantity_value` into a :class:`QuantityValueDict`.
- ``qudt:numericValue``, ``qudt:unit``, ``qudt:hasQuantityKind``,
  ``qudt:standardUncertainty`` — QV payload predicates.
- ``qudt:lowerBound``, ``qudt:upperBound`` — bounds BNode predicates
  (pattern ``'bounds_quantity_value'``).
- ``dc:source`` — Dublin Core provenance text (``"Literature"`` /
  ``"Consensus"``).
- ``prov:wasGeneratedBy`` — PROV-O traceability link from a measured
  value to the test activity that produced it.

Related Modules
---------------
- :mod:`dynamat.ontology.types` — defines :class:`QuantityValueDict`,
  the shape produced by :meth:`_extract_quantity_value`.
- :mod:`dynamat.ontology.core` — supplies
  :class:`NamespaceManager` when an ontology manager is injected.
- :mod:`dynamat.ontology.manager` — primary owner of this builder.

Notes
-----
Query strings in :meth:`filter_instances` currently interpolate filter
values via f-strings.  This is a latent SPARQL-injection vector; the
fix lives in the queued parameterisation-hardening pass (see
``memory/project_sparql_fstring_hardening.md``) and is intentionally
deferred from the documentation pass.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from rdflib import BNode, Graph, Literal, Namespace, RDF, URIRef
from rdflib.namespace import XSD

if TYPE_CHECKING:
    from ..manager import OntologyManager

# Fixed external namespaces used only for blank-node decoding.
# These are independent of NamespaceManager because the index graph
# can be built without a fully-initialised OntologyManager.
QUDT = Namespace("http://qudt.org/schema/qudt/")
PROV = Namespace("http://www.w3.org/ns/prov#")
DC = Namespace("http://purl.org/dc/elements/1.1/")

logger = logging.getLogger(__name__)


class InstanceQueryBuilder:
    """
    Index, query, and lazy-load entity TTL files via SPARQL.

    Hybrid indexing: scans each per-instance TTL folder (e.g.
    ``user_data/specimens/DYNML-A356-0001/``), extracts a minimal
    metadata projection per file, and stores it in an internal
    ``rdflib.Graph`` with a synthetic ``dyn:hasFilePath`` triple per
    instance.  Queries against this lightweight index are cheap; full
    instance data is re-parsed from disk only when
    :meth:`load_full_instance_data` is called.

    Parameters
    ----------
    ontology_manager : OntologyManager, optional
        Supplies a :class:`NamespaceManager` for platform-consistent
        prefix resolution when constructing the index graph's
        ``dyn:`` / ``gui:`` namespaces.  When omitted, hardcoded
        defaults are used — this keeps the class usable in lightweight
        tests that do not need a full ontology load.

    Attributes
    ----------
    ontology_manager : OntologyManager or None
        The injected manager (or ``None``).
    index_graph : rdflib.Graph
        The in-memory index.
    DYN, GUI : rdflib.Namespace
        Namespaces bound onto the index graph.  Resolved via
        ``ontology_manager.namespace_manager`` when available,
        otherwise hardcoded.
    FILE_PATH : rdflib.URIRef
        Predicate URI for the synthetic ``dyn:hasFilePath`` triple.
    LAST_INDEXED : rdflib.URIRef
        Predicate URI for the synthetic ``dyn:hasLastIndexed`` triple.
    indexed_classes : dict
        Class URI → ``{'dir', 'pattern', 'count', 'last_scan'}``.

    Examples
    --------
    >>> query_builder = InstanceQueryBuilder(ontology_manager)
    >>> query_builder.scan_and_index(
    ...     Path("specimens"),
    ...     "https://dynamat.utep.edu/ontology#Specimen",
    ...     "*_specimen.ttl",
    ... )
    >>> specimens = query_builder.find_all_instances(
    ...     "https://dynamat.utep.edu/ontology#Specimen"
    ... )
    """

    def __init__(self, ontology_manager: Optional["OntologyManager"] = None):
        self.logger = logging.getLogger(__name__)
        self.ontology_manager = ontology_manager

        # Index graph for fast queries
        self.index_graph = Graph()

        # Platform namespaces — delegated to NamespaceManager when available.
        if ontology_manager is not None and hasattr(ontology_manager, "namespace_manager"):
            ns = ontology_manager.namespace_manager
            self.DYN = ns.DYN
            self.GUI = ns.GUI
        else:
            self.DYN = Namespace("https://dynamat.utep.edu/ontology#")
            # Matches NamespaceManager's gui: prefix — the canonical platform
            # namespace covering both form-annotation and constraint terms.
            self.GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")

        self.index_graph.bind("dyn", self.DYN)
        self.index_graph.bind("gui", self.GUI)
        self.index_graph.bind("xsd", XSD)

        # Custom index-only predicates (live on the dyn: namespace)
        self.FILE_PATH = self.DYN.hasFilePath
        self.LAST_INDEXED = self.DYN.hasLastIndexed

        # Index metadata
        self.indexed_classes: Dict[str, Dict[str, Any]] = {}

        self.logger.info("InstanceQueryBuilder initialized")

    # ============================================================================
    # INDEXING METHODS
    # ============================================================================

    def scan_and_index(self, entity_dir: Path, class_uri: str, file_pattern: str = "*.ttl") -> int:
        """
        Walk *entity_dir* and index every TTL file whose instance matches *class_uri*.

        Extracts a minimal projection per file (instance URI, display
        properties, inline ``qudt:QuantityValue`` / bounds BNodes) and
        stamps the index with ``dyn:hasFilePath`` and
        ``dyn:hasLastIndexed``.

        Parameters
        ----------
        entity_dir : Path
            Directory containing per-instance folders
            (e.g. ``user_data/specimens``).
        class_uri : str
            Full URI of the target ontology class.
        file_pattern : str, optional
            Glob pattern for TTL files.  Defaults to ``"*.ttl"``.

        Returns
        -------
        int
            Number of instances successfully indexed.  Returns ``0``
            if *entity_dir* does not exist or on top-level error.
        """
        try:
            self.logger.info(f"Scanning {entity_dir} for {class_uri} instances with pattern {file_pattern}")

            if not entity_dir.exists():
                self.logger.warning(f"Directory does not exist: {entity_dir}")
                return 0

            indexed_count = 0
            class_uri_ref = URIRef(class_uri)

            # Scan directory structure
            for entity_folder in entity_dir.iterdir():
                if not entity_folder.is_dir():
                    continue

                # Find TTL files matching pattern
                ttl_files = list(entity_folder.glob(file_pattern))

                for ttl_file in ttl_files:
                    try:
                        # Extract key metadata from TTL file
                        metadata = self._extract_index_metadata(ttl_file, class_uri_ref)

                        if metadata:
                            # Add to index graph
                            self._add_to_index(metadata, ttl_file, class_uri_ref)
                            indexed_count += 1
                            self.logger.debug(f"Indexed: {ttl_file.name}")

                    except Exception as e:
                        self.logger.error(f"Failed to index {ttl_file}: {e}")
                        continue

            # Store index metadata
            self.indexed_classes[class_uri] = {
                'dir': entity_dir,
                'pattern': file_pattern,
                'count': indexed_count,
                'last_scan': datetime.now(),
            }

            self.logger.info(f"Indexed {indexed_count} instances of {class_uri}")
            return indexed_count

        except Exception as e:
            self.logger.error(f"Failed to scan and index {entity_dir}: {e}")
            return 0

    def _extract_index_metadata(self, ttl_file: Path, class_uri: URIRef) -> Optional[Dict[str, Any]]:
        """Parse *ttl_file* and return a flat metadata dict, or ``None`` on invalid file."""
        try:
            # Load TTL file
            graph = Graph()
            graph.parse(ttl_file, format="turtle")

            # Find instance of the specified class
            instance_uri = None
            for s in graph.subjects(RDF.type, class_uri):
                instance_uri = s
                break

            if not instance_uri:
                self.logger.debug(f"No instance of {class_uri} found in {ttl_file.name}")
                return None

            # Extract common display properties
            metadata: Dict[str, Any] = {
                'uri': instance_uri,
                'type': class_uri,
            }

            # Extract all properties for this instance
            for pred, obj in graph.predicate_objects(instance_uri):
                pred_str = str(pred)

                # Convert RDF value to Python value
                if isinstance(obj, Literal):
                    metadata[pred_str] = obj.toPython()
                elif isinstance(obj, URIRef):
                    metadata[pred_str] = str(obj)
                elif isinstance(obj, BNode) and (obj, RDF.type, QUDT.QuantityValue) in graph:
                    metadata[pred_str] = self._extract_quantity_value(graph, obj)
                elif isinstance(obj, BNode) and self._is_bounds_bnode(graph, obj):
                    metadata[pred_str] = self._extract_bounds_quantity_value(graph, obj)

            return metadata

        except Exception as e:
            self.logger.error(f"Failed to extract metadata from {ttl_file}: {e}")
            return None

    def _add_to_index(self, metadata: Dict[str, Any], ttl_file: Path, class_uri: URIRef) -> None:
        """Project *metadata* onto the index graph with file-path + timestamp stamps."""
        instance_uri = metadata['uri']

        # Add instance type
        self.index_graph.add((instance_uri, RDF.type, class_uri))

        # Add file path for lazy loading
        self.index_graph.add((
            instance_uri,
            self.FILE_PATH,
            Literal(str(ttl_file.absolute())),
        ))

        # Add last indexed timestamp
        self.index_graph.add((
            instance_uri,
            self.LAST_INDEXED,
            Literal(datetime.now().isoformat(), datatype=XSD.dateTime),
        ))

        # Add all other properties from metadata
        for prop_uri, value in metadata.items():
            if prop_uri in ['uri', 'type']:
                continue

            try:
                prop_ref = URIRef(prop_uri)

                # Add as literal or URI reference
                if isinstance(value, str) and (value.startswith('http://') or value.startswith('https://')):
                    self.index_graph.add((instance_uri, prop_ref, URIRef(value)))
                else:
                    # Infer datatype
                    if isinstance(value, bool):
                        lit = Literal(value, datatype=XSD.boolean)
                    elif isinstance(value, int):
                        lit = Literal(value, datatype=XSD.integer)
                    elif isinstance(value, float):
                        lit = Literal(value, datatype=XSD.double)
                    else:
                        lit = Literal(str(value))

                    self.index_graph.add((instance_uri, prop_ref, lit))

            except Exception as e:
                self.logger.debug(f"Could not add property {prop_uri}: {e}")

    # ============================================================================
    # QUERY METHODS
    # ============================================================================

    def find_all_instances(
        self,
        class_uri: str,
        display_properties: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Return every indexed instance of *class_uri*.

        Parameters
        ----------
        class_uri : str
            Full URI of the target class.
        display_properties : list of str, optional
            When supplied, the returned dicts contain only these
            property URIs (plus ``uri`` and ``file_path``).  When
            ``None``, every property stamped on the index is returned.

        Returns
        -------
        list of dict
            One dict per instance with at least ``uri`` and
            ``file_path`` keys.  Returns an empty list on error.
        """
        try:
            # Build SPARQL query
            if display_properties:
                # Include specific properties
                prop_vars = []
                optional_clauses = []

                for i, prop_uri in enumerate(display_properties):
                    var_name = f"prop{i}"
                    prop_vars.append(f"?{var_name}")
                    optional_clauses.append(f"OPTIONAL {{ ?instance <{prop_uri}> ?{var_name} }}")

                query = f"""
                    SELECT ?instance ?filePath {' '.join(prop_vars)}
                    WHERE {{
                        ?instance a <{class_uri}> .
                        ?instance <{self.FILE_PATH}> ?filePath .
                        {' '.join(optional_clauses)}
                    }}
                    ORDER BY ?instance
                """
            else:
                # Get all properties
                query = f"""
                    SELECT ?instance ?filePath ?property ?value
                    WHERE {{
                        ?instance a <{class_uri}> .
                        ?instance <{self.FILE_PATH}> ?filePath .
                        OPTIONAL {{ ?instance ?property ?value }}
                    }}
                    ORDER BY ?instance
                """

            # Execute query
            results = self.index_graph.query(query)

            # Process results
            if display_properties:
                # Structured results with specific properties
                instances = []
                for row in results:
                    instance_data = {
                        'uri': str(row.instance),
                        'file_path': str(row.filePath),
                    }

                    # Add display properties
                    for i, prop_uri in enumerate(display_properties):
                        var_name = f"prop{i}"
                        value = getattr(row, var_name, None)
                        if value is not None:
                            instance_data[prop_uri] = str(value)

                    instances.append(instance_data)

                return instances
            else:
                # Group by instance URI
                instances_dict: Dict[str, Dict[str, Any]] = {}
                for row in results:
                    uri = str(row.instance)

                    if uri not in instances_dict:
                        instances_dict[uri] = {
                            'uri': uri,
                            'file_path': str(row.filePath),
                        }

                    # Add property if present
                    if row.property and row.value:
                        prop_uri = str(row.property)
                        if prop_uri != str(self.FILE_PATH) and prop_uri != str(self.LAST_INDEXED):
                            instances_dict[uri][prop_uri] = str(row.value)

                return list(instances_dict.values())

        except Exception as e:
            self.logger.error(f"Failed to find instances of {class_uri}: {e}")
            return []

    def filter_instances(self, class_uri: str, filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Return instances of *class_uri* whose property values match *filters*.

        Parameters
        ----------
        class_uri : str
            Full URI of the target class.
        filters : dict
            Property URI (prefixed or full) → value.  Value type
            decides the SPARQL binding form: ``URIRef`` / URI string →
            ``<uri>``; ``bool`` → ``"true"^^xsd:boolean`` /
            ``"false"^^xsd:boolean``; ``int`` / ``float`` → numeric
            literal; other strings → ``"s"^^xsd:string``.

        Returns
        -------
        list of dict
            Matching instances with every indexed property.  Empty on
            error.

        Notes
        -----
        String values are interpolated directly into the SPARQL text
        (``"{value}"^^xsd:string``) — this is a latent injection vector
        if callers ever pass untrusted input.  The fix is tracked in
        ``memory/project_sparql_fstring_hardening.md`` and will move
        the whole path to :func:`prepareQuery` + ``initBindings``.
        """
        try:
            # Build filter clauses
            filter_clauses = []
            for prop_uri, value in filters.items():
                # Handle short property names
                if not prop_uri.startswith('http'):
                    prop_uri = f"{self.DYN}{prop_uri}"

                # Build filter based on value type
                # IMPORTANT: Check for URI strings BEFORE generic strings
                # since URIs are also strings
                if isinstance(value, URIRef):
                    filter_clauses.append(f'?instance <{prop_uri}> <{value}>')
                elif isinstance(value, str) and (value.startswith('http://') or value.startswith('https://')):
                    # String that looks like a URI - treat as URI reference
                    filter_clauses.append(f'?instance <{prop_uri}> <{value}>')
                elif isinstance(value, bool):
                    filter_clauses.append(f'?instance <{prop_uri}> "{str(value).lower()}"^^xsd:boolean')
                elif isinstance(value, (int, float)):
                    filter_clauses.append(f'?instance <{prop_uri}> {value}')
                elif isinstance(value, str):
                    # Regular string literal
                    filter_clauses.append(f'?instance <{prop_uri}> "{value}"^^xsd:string')

            query = f"""
                SELECT ?instance ?filePath ?property ?value
                WHERE {{
                    ?instance a <{class_uri}> .
                    {' . '.join(filter_clauses)} .
                    ?instance <{self.FILE_PATH}> ?filePath .
                    OPTIONAL {{ ?instance ?property ?value }}
                }}
                ORDER BY ?instance
            """

            self.logger.debug(f"Filter query: {query}")
            results = self.index_graph.query(query)

            # Group by instance
            instances_dict: Dict[str, Dict[str, Any]] = {}
            for row in results:
                uri = str(row.instance)

                if uri not in instances_dict:
                    instances_dict[uri] = {
                        'uri': uri,
                        'file_path': str(row.filePath),
                    }

                # Add property
                if row.property and row.value:
                    prop_uri = str(row.property)
                    if prop_uri != str(self.FILE_PATH) and prop_uri != str(self.LAST_INDEXED):
                        instances_dict[uri][prop_uri] = str(row.value)

            return list(instances_dict.values())

        except Exception as e:
            self.logger.error(f"Failed to filter instances: {e}")
            return []

    # ============================================================================
    # LAZY LOADING METHODS
    # ============================================================================

    def get_instance_file_path(self, instance_uri: str) -> Optional[Path]:
        """
        Return the ``dyn:hasFilePath`` for *instance_uri*, or ``None``.

        Parameters
        ----------
        instance_uri : str
            Full URI of the instance.

        Returns
        -------
        pathlib.Path or None
            Path to the TTL file, or ``None`` if the instance is not
            indexed or on query error.
        """
        try:
            query = f"""
                SELECT ?filePath
                WHERE {{
                    <{instance_uri}> <{self.FILE_PATH}> ?filePath
                }}
            """

            results = self.index_graph.query(query)

            for row in results:
                return Path(str(row.filePath))

            return None

        except Exception as e:
            self.logger.error(f"Failed to get file path for {instance_uri}: {e}")
            return None

    def load_full_instance_data(self, instance_uri: str) -> Dict[str, Any]:
        """
        Re-parse the source TTL file and return every property for *instance_uri*.

        The index stores only a projection; this call walks the full
        graph and returns each property in the format expected by form
        widgets — literals as Python values, URIs as strings,
        ``qudt:QuantityValue`` BNodes as :class:`QuantityValueDict`,
        bounds BNodes as their ``'bounds_quantity_value'`` dict form.

        Parameters
        ----------
        instance_uri : str
            Full URI of the instance.

        Returns
        -------
        dict
            Property URI → value.  Empty dict if the file is missing,
            unreadable, or the instance is not in the index.
        """
        try:
            # Get file path from index
            file_path = self.get_instance_file_path(instance_uri)

            if not file_path or not file_path.exists():
                self.logger.error(f"File not found for instance {instance_uri}")
                return {}

            # Parse full TTL file
            graph = Graph()
            graph.parse(file_path, format="turtle")

            # Extract all properties
            instance_ref = URIRef(instance_uri)
            data: Dict[str, Any] = {}

            for pred, obj in graph.predicate_objects(instance_ref):
                pred_str = str(pred)

                # Convert RDF value to Python value
                if isinstance(obj, Literal):
                    data[pred_str] = obj.toPython()
                elif isinstance(obj, URIRef):
                    data[pred_str] = str(obj)
                elif isinstance(obj, BNode) and (obj, RDF.type, QUDT.QuantityValue) in graph:
                    data[pred_str] = self._extract_quantity_value(graph, obj)
                elif isinstance(obj, BNode) and self._is_bounds_bnode(graph, obj):
                    data[pred_str] = self._extract_bounds_quantity_value(graph, obj)

            self.logger.info(f"Loaded {len(data)} properties for {instance_uri}")
            return data

        except Exception as e:
            self.logger.error(f"Failed to load full instance data: {e}")
            return {}

    @staticmethod
    def _is_bounds_bnode(graph: Graph, bnode: BNode) -> bool:
        """Return ``True`` if *bnode* has a ``qudt:lowerBound`` triple."""
        return any(graph.objects(bnode, QUDT.lowerBound))

    @staticmethod
    def _extract_bounds_quantity_value(graph: Graph, bnode: BNode) -> Dict[str, Any]:
        """
        Return a bounds dict from a bounds BNode.

        Reads ``qudt:lowerBound``, ``qudt:upperBound``, and optional
        ``qudt:unit`` / ``qudt:hasQuantityKind``.  Tagged with
        ``'pattern': 'bounds_quantity_value'``.
        """
        result: Dict[str, Any] = {'pattern': 'bounds_quantity_value'}
        for obj in graph.objects(bnode, QUDT.lowerBound):
            if isinstance(obj, Literal):
                result['lower_bound'] = float(obj.toPython())
            break
        for obj in graph.objects(bnode, QUDT.upperBound):
            if isinstance(obj, Literal):
                result['upper_bound'] = float(obj.toPython())
            break
        for obj in graph.objects(bnode, QUDT.unit):
            result['unit'] = str(obj)
            break
        for obj in graph.objects(bnode, QUDT.hasQuantityKind):
            result['quantity_kind'] = str(obj)
            break
        return result

    @staticmethod
    def _extract_quantity_value(graph: Graph, bnode: BNode) -> Dict[str, Any]:
        """
        Return a :class:`QuantityValueDict` from a ``qudt:QuantityValue`` BNode.

        Reads ``qudt:numericValue``, ``qudt:unit``,
        ``qudt:hasQuantityKind``, ``qudt:standardUncertainty``,
        ``dc:source``, and ``prov:wasGeneratedBy``.  Tagged with
        ``'pattern': 'quantity_value'``.
        """
        result: Dict[str, Any] = {'pattern': 'quantity_value'}
        for obj in graph.objects(bnode, QUDT.numericValue):
            if isinstance(obj, Literal):
                result['value'] = float(obj.toPython())
                break
        for obj in graph.objects(bnode, QUDT.unit):
            result['unit'] = str(obj)
            # FIXME: reference_unit duplicates 'unit' today. Investigate
            # whether any caller actually distinguishes the two and
            # remove the redundant key in a follow-up.
            result['reference_unit'] = str(obj)
            break
        for obj in graph.objects(bnode, QUDT.hasQuantityKind):
            result['quantity_kind'] = str(obj)
            break
        # Optional: standard uncertainty
        for obj in graph.objects(bnode, QUDT.standardUncertainty):
            if isinstance(obj, Literal):
                result['uncertainty'] = float(obj.toPython())
            break
        # Optional: Dublin Core source (provenance text)
        for obj in graph.objects(bnode, DC.source):
            result['source'] = str(obj)
            break
        # Optional: PROV-O activity link
        for obj in graph.objects(bnode, PROV.wasGeneratedBy):
            result['activity'] = str(obj)
            break
        return result
