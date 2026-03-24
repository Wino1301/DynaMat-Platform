"""
DynaMat Platform - Namespace Manager
Handles all namespace setup and binding for RDF graphs
Extracted from manager.py for better separation of concerns
"""

import logging
from typing import Dict, Union

from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF, RDFS, OWL, XSD

logger = logging.getLogger(__name__)


class NamespaceManager:
    """
    Manages all RDF namespaces and their bindings.
    
    Responsibilities:
    - Setup and bind all required namespaces
    - Provide easy access to namespace objects
    - Maintain namespace registry
    """
    
    def __init__(self, graph=None):
        """Initialize the namespace manager with optional graph."""
        self.graph = graph
        self.namespaces = {}
        self.DYN = None
        self.GUI = None
        self.QUDT = None
        self.UNIT = None
        self.QKDV = None
        self.SH = None
        self.DC = None
        self.PROV = None
        self.DC_ELEMENTS = None
        self.DQV = None
        self.OA = None
        self.SKOS = None

        self._setup_namespace_uris()
        logger.info("Namespace manager initialized")
    
    def _setup_namespace_uris(self):
        """Setup all namespace URIs."""
        # Core DynaMat namespace
        self.DYN = Namespace("https://dynamat.utep.edu/ontology#")
        self.GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")

        # External vocabularies
        self.QUDT = Namespace("http://qudt.org/schema/qudt/")
        self.UNIT = Namespace("http://qudt.org/vocab/unit/")
        self.QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
        self.SH = Namespace("http://www.w3.org/ns/shacl#")
        self.DC = Namespace("http://purl.org/dc/terms/")
        self.PROV = Namespace("http://www.w3.org/ns/prov#")
        self.DC_ELEMENTS = Namespace("http://purl.org/dc/elements/1.1/")
        self.DQV = Namespace("http://www.w3.org/ns/dqv#")
        self.OA = Namespace("http://www.w3.org/ns/oa#")
        self.SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")

        # Store all namespaces
        self.namespaces = {
            'dyn': self.DYN,
            'gui': self.GUI,
            'qudt': self.QUDT,
            'unit': self.UNIT,
            'qkdv': self.QKDV,
            'sh': self.SH,
            'dc': self.DC,
            'prov': self.PROV,
            'dce': self.DC_ELEMENTS,
            'dqv': self.DQV,
            'oa': self.OA,
            'skos': self.SKOS,
            'rdf': RDF,
            'rdfs': RDFS,
            'owl': OWL,
            'xsd': XSD
        }
    
    def setup_graph_namespaces(self, graph: Graph):
        """
        Bind all namespaces to the given graph.
        
        Args:
            graph: RDF graph to bind namespaces to
        """
        # Bind custom namespaces
        graph.bind("dyn", self.DYN)
        graph.bind("gui", self.GUI)
        graph.bind("qudt", self.QUDT)
        graph.bind("unit", self.UNIT)
        graph.bind("qkdv", self.QKDV)
        graph.bind("sh", self.SH)
        graph.bind("dc", self.DC)
        graph.bind("prov", self.PROV)
        graph.bind("dce", self.DC_ELEMENTS)
        graph.bind("dqv", self.DQV)
        graph.bind("oa", self.OA)
        graph.bind("skos", self.SKOS)

        # Bind standard namespaces
        graph.bind("rdf", RDF)
        graph.bind("rdfs", RDFS)
        graph.bind("owl", OWL)
        graph.bind("xsd", XSD)
        
        logger.debug("All namespaces bound to graph")
    
    def get_namespace(self, prefix: str) -> Namespace:
        """
        Get namespace by prefix.
        
        Args:
            prefix: Namespace prefix (e.g., 'dyn', 'qudt')
            
        Returns:
            Namespace object
            
        Raises:
            KeyError: If prefix not found
        """
        if prefix not in self.namespaces:
            raise KeyError(f"Namespace prefix '{prefix}' not found")
        return self.namespaces[prefix]
    
    def get_all_namespaces(self) -> Dict[str, str]:
        """Get all registered namespaces."""
        if self.graph:
            # Get namespaces from the actual ontology graph
            graph_namespaces = dict(self.graph.namespaces())
            # Combine with manually registered ones
            all_namespaces = {**self.namespaces, **graph_namespaces}
            return all_namespaces
        else:
            # Fallback to manually registered namespaces only
            return self.namespaces.copy()
    
    def get_dyn_namespace(self) -> Namespace:
        """Get the main DynaMat namespace."""
        return self.DYN
    
    def get_qudt_namespace(self) -> Namespace:
        """Get the QUDT namespace."""
        return self.QUDT
    
    def get_unit_namespace(self) -> Namespace:
        """Get the UNIT namespace."""
        return self.UNIT
    
    def get_quantity_kind_namespace(self) -> Namespace:
        """Get the quantity kind namespace."""
        return self.QKDV
    
    def get_shapes_namespace(self) -> Namespace:
        """Get the SHACL shapes namespace."""
        return self.SH

    def resolve_prefixed_uri(self, uri_string: str) -> URIRef:
        """Resolve a prefixed or full URI string to an rdflib URIRef.

        - Full HTTP(S) URIs are returned as-is.
        - Prefixed URIs (e.g. ``'dyn:Specimen'``, ``'unit:MilliM'``) are
          expanded using the registered namespace dict.
        - Bare local names (no colon, no scheme) default to the DYN namespace.

        Args:
            uri_string: Prefixed or full URI string.

        Returns:
            rdflib.URIRef
        """
        if uri_string.startswith("http"):
            return URIRef(uri_string)
        if ":" in uri_string:
            prefix, local = uri_string.split(":", 1)
            ns = self.namespaces.get(prefix)
            if ns is not None:
                return URIRef(ns[local])
            return URIRef(uri_string)
        return URIRef(self.DYN[uri_string])