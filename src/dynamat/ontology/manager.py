"""
DynaMat Platform - Ontology Manager
Clean, focused manager for ontology operations
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from enum import Enum

# Import specialized components
from .core import NamespaceManager, OntologyLoader
from .query import DomainQueries, SPARQLExecutor
from .cache import MetadataCache
from .schema.gui_schema_builder import GUISchemaBuilder, ClassMetadata
from .qudt import QUDTManager

from ..config import config

logger = logging.getLogger(__name__)


class QueryMode(Enum):
    """Query execution modes for different use cases"""
    EXPLORATION = "exploration"
    GUI_BUILDING = "gui_building" 
    DATA_RETRIEVAL = "data_retrieval"


class OntologyManager:
    """
    Central manager for ontology operations.
    
    Coordinates specialized components to provide a clean interface
    for GUI form building and data queries.
    """
    
    def __init__(self, ontology_dir: Optional[Path] = None):
        """
        Initialize the ontology manager.
        
        Args:
            ontology_dir: Path to ontology TTL files directory
        """
        # Determine ontology directory
        if ontology_dir is None:
            # Instead of using config.PROJECT_ROOT, use a relative path
            current_file = Path(__file__).parent
            ontology_dir = current_file  # This should be dynamat/ontology/
        
        self.ontology_dir = Path(ontology_dir)
        
        self.ontology_dir = Path(ontology_dir)
        
        # Initialize components
        self.loader = OntologyLoader(self.ontology_dir)
        self.namespace_manager = NamespaceManager()
        self.cache = MetadataCache()
        self.qudt_manager = QUDTManager()
        
        # Load ontology and setup components
        self._initialize()
        
        logger.info(f"Ontology manager initialized with {self.loader.get_files_loaded_count()} TTL files")
    
    def _initialize(self):
        """Load ontology and initialize all components."""
        # Load ontology files
        graph = self.loader.load_ontology_files()
        
        # Setup namespaces
        self.namespace_manager = NamespaceManager(graph)
        self.namespace_manager.setup_graph_namespaces(graph)
        
        # Initialize query and schema components
        self.sparql_executor = SPARQLExecutor(graph, self.namespace_manager)
        self.domain_queries = DomainQueries(self.sparql_executor, self.namespace_manager, self.qudt_manager)
        self.gui_schema_builder = GUISchemaBuilder(
                                                    self.sparql_executor, 
                                                    self.namespace_manager, 
                                                    self.cache,
                                                    self.qudt_manager  
                                                )
                                                
        # Load QUDT data after initialization
        logger.info("Loading QUDT units data...")
        self.qudt_manager.load()
        logger.info("QUDT units loaded successfully")
    
    # ============================================================================
    # PRIMARY INTERFACE - Used by form_builder.py
    # ============================================================================
    
    def get_class_metadata_for_form(self, class_uri: str) -> ClassMetadata:
        """
        Get comprehensive class metadata for form building.

        This is the main method called by form_builder.py.
        """
        return self.gui_schema_builder.get_class_metadata_for_form(class_uri)

    def get_selector_roles(self, class_uri: str):
        """Get gui:hasSelectorRole annotations for entity selector widgets.

        Returns properties grouped by role ('column', 'detail', 'filter'),
        sorted by gui:hasDisplayOrder within each role.
        """
        return self.gui_schema_builder.get_selector_roles(class_uri)

    def get_display_properties(self, class_uri: str):
        """Get properties with gui:hasDisplayName for property display panels.

        Returns list of dicts with 'uri', 'display_name', 'display_order',
        sorted by gui:hasDisplayOrder.
        """
        return self.gui_schema_builder.get_display_properties(class_uri)

    def get_all_individuals(self, class_uri: Optional[str] = None, include_subclasses: bool = True) -> List[str]:
        """
        Get all individuals of a class (backwards compatibility method).

        Args:
            class_uri: URI of the class, or None for all individuals
            include_subclasses: Whether to include instances of subclasses (default True)

        Returns:
            List of individual URIs (not dicts, just URIs for legacy compatibility)
        """
        if class_uri:
            instances = self.domain_queries.get_instances_of_class(class_uri, include_subclasses=include_subclasses)
            return [inst['uri'] for inst in instances]
        else:
            return self.domain_queries.get_all_individuals()

    def get_classes_with_individuals(self) -> List[Dict[str, str]]:
        """
        Get all classes that have NamedIndividual instances defined AND allow user creation.

        Used by Individual Manager to populate class selector dropdown.
        Only returns classes marked with gui:allowsUserCreation true.

        Returns:
            List of dicts with 'uri' and 'label' keys
            Example: [{'uri': 'dyn:User', 'label': 'User'}, ...]
        """
        query = """
            SELECT DISTINCT ?class ?label
            WHERE {
                ?individual rdf:type owl:NamedIndividual ;
                           rdf:type ?class .
                ?class rdfs:label ?label ;
                       gui:allowsUserCreation true .
                FILTER(?class != owl:NamedIndividual)
                FILTER(STRSTARTS(STR(?class), "https://dynamat.utep.edu/ontology#"))
            }
            ORDER BY ?label
        """

        results = self.sparql_executor.execute_query(query)

        # Convert to list of dicts with uri and label
        classes = []
        for result in results:
            class_uri = str(result['class'])
            # Convert full URI to prefixed form (dyn:ClassName)
            if "#" in class_uri:
                class_name = class_uri.split('#')[-1]
                prefixed_uri = f"dyn:{class_name}"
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
        Get property values for a specific individual.

        Args:
            individual_uri: URI of the individual to query
            property_uris: List of property URIs to retrieve

        Returns:
            Dictionary mapping property_uri -> value(s)
            For functional properties (single value): returns the value as string
            For non-functional properties (multiple values): returns list of strings
            For object properties, returns the URI of the object(s)
            For datatype properties, returns the literal value(s)
            For QuantityValue BNode properties: returns a dict with keys
                'value' (float), 'unit' (str), 'pattern' ('quantity_value'),
                and optionally 'uncertainty' (float) and 'quantity_kind' (str)
        """
        # Build SPARQL query to get all requested properties
        property_values = {}

        for prop_uri in property_uris:
            # Extract full QuantityValue data (value, unit, uncertainty)
            # when the property points to a QV BNode, otherwise return
            # the raw literal/URI as a string.
            query = f"""
            PREFIX qudt: <http://qudt.org/schema/qudt/>
            SELECT ?value ?unit ?uncertainty ?quantityKind WHERE {{
                <{individual_uri}> <{prop_uri}> ?raw .
                OPTIONAL {{ ?raw qudt:numericValue ?qvValue }}
                OPTIONAL {{ ?raw qudt:unit ?unit }}
                OPTIONAL {{ ?raw qudt:standardUncertainty ?uncertainty }}
                OPTIONAL {{ ?raw qudt:hasQuantityKind ?quantityKind }}
                BIND(COALESCE(?qvValue, ?raw) AS ?value)
            }}
            """

            results = self.sparql_executor.execute_query(query)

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

        Clears the metadata cache and the SPARQL executor's query cache
        before re-running :meth:`_initialize`, so the next query hits a
        fresh graph with no stale memoisation.
        """
        logger.info("Reloading ontology...")

        # Clear all caches
        self.cache.clear_all_caches()
        self.sparql_executor.clear_cache()

        # Reload ontology
        self._initialize()

        logger.info("Ontology reloaded successfully")

    def clear_caches(self):
        """
        Clear the metadata cache and the SPARQL executor's query cache.

        Leaves the loaded graph intact — use :meth:`reload_ontology` if
        the underlying TTL files changed.
        """
        self.cache.clear_all_caches()
        self.sparql_executor.clear_cache()
        logger.info("All caches cleared")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive ontology manager statistics for testing and debugging.

        Returns:
            Dictionary following unified statistics structure:
            - configuration: Directory and query mode
            - execution: Query and cache operations
            - health: Component status checks
            - content: Ontology data content
            - components: Nested component statistics
        """
        cache_stats = self.cache.get_cache_stats()
        query_stats = self.sparql_executor.get_cache_stats()

        return {
            'configuration': {
                'ontology_directory': str(self.ontology_dir),
                'query_mode': 'memory'  # Future: track query mode if configurable
            },
            'execution': {
                'total_queries': 0,  # Future: track queries if needed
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
                    'qudt_loaded': self.qudt_manager.is_loaded if hasattr(self.qudt_manager, 'is_loaded') else None,
                    'graph_initialized': self.graph is not None
                }
            },
            'content': {
                'ontology_data': {
                    'total_triples': self.sparql_executor.count_triples(),
                    'total_classes': len(self.get_all_classes()) if hasattr(self, 'get_all_classes') else 0,
                    'total_individuals': len(self.domain_queries.get_all_individuals()) if hasattr(self.domain_queries, 'get_all_individuals') else 0,
                    'namespaces_bound': len(self.namespace_manager.get_all_namespaces()) if hasattr(self.namespace_manager, 'get_all_namespaces') else 0
                }
            },
            'components': {
                'loader': self.loader.get_statistics(),
                'schema_builder': self.gui_schema_builder.get_statistics()
            }
        }
    
