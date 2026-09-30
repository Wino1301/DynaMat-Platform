"""
Public entry point for the DynaMat ontology layer.

Role
----
Top-level façade for the ontology package. Re-exports the primary
classes from every sub-package (``core``, ``query``, ``cache``,
``schema``, plus the ``types`` canonical-TypedDict home) and the
orchestrator :class:`OntologyManager` so that external callers have
one short public path::

    from dynamat.ontology import OntologyManager, ClassMetadata

Also surfaces the three factory helpers used by legacy callers:
:func:`create_validator`, :func:`create_query_builder`,
:func:`create_instance_query_builder`. SHACL validation classes are
re-exported from :mod:`dynamat.ontology.validation` (single-graph
:class:`SHACLValidator`) and :mod:`dynamat.ontology.input_contract`
(cross-file :class:`InputContract`), so consumers can import
everything they need for form-building, querying, and validation from
this one package.

Ontology Terms
--------------
None directly — this module is pure Python re-exports. Ontology term
usage lives in the sub-packages:

- :mod:`dynamat.ontology.schema.gui_schema_builder` — ``gui:*``,
  ``qudt:hasQuantityKind``, ``owl:FunctionalProperty``
- :mod:`dynamat.ontology.query.domain_queries` — ``dyn:*`` class
  properties
- :mod:`dynamat.ontology.core.ontology_loader` — loads ``dyn:*``,
  ``gui:*``, ``qudt:*``, ``qkdv:*``, ``unit:*`` TTL files

Related Modules
---------------
- :mod:`dynamat.ontology.manager` — :class:`OntologyManager`
  orchestrator
- :mod:`dynamat.ontology.schema` — form-metadata dataclasses + builder
- :mod:`dynamat.ontology.query` — SPARQL executor + domain queries +
  instance index
- :mod:`dynamat.ontology.core` — TTL loader + namespace registry
- :mod:`dynamat.ontology.cache` — metadata cache
- :mod:`dynamat.ontology.qudt` — QUDT units / converter (accessed via
  ``from dynamat.ontology.qudt import QUDTManager`` — not re-exported
  here to keep the top-level surface lean)
- :mod:`dynamat.ontology.consensus` — inverse-variance aggregation of
  measured QV values (accessed via
  ``from dynamat.ontology.consensus import ConsensusRunner``)
- :mod:`dynamat.ontology.types` — canonical cross-cutting TypedDicts
  (``QuantityValueDict``, the one measurement dict shape platform-wide,
  re-exported by :mod:`dynamat.gui.widgets.analysis.shared`;
  ``InstanceResult``)
- :mod:`dynamat.ontology.validation` — SHACL validation classes
  re-exported here
- :mod:`dynamat.ontology.input_contract` — cross-file SHACL engine
  (:class:`InputContract`, merge-and-scope over many files) re-exported
  here; consumed by every save gate (the GUI form gate
  ``gui.parsers.rdf_core.validate_graph`` and the analysis wizards'
  export gates) and by :mod:`dynamat.ontology.tree_validation`
- :mod:`dynamat.ontology.tree_validation` — data-tree SHACL pass behind
  ``dynamat --validate`` (accessed via
  ``from dynamat.ontology.tree_validation import validate_data_tree``)
"""

from __future__ import annotations

# Main manager class
from .manager import OntologyManager

# Data classes used by GUI components + the builder that produces them
from .schema import ClassMetadata, GUISchemaBuilder, PropertyMetadata, UnitInfo

# Shared types
from .types import InstanceResult, QuantityValueDict

# Specialized components for advanced users
from .core import NamespaceManager, OntologyLoader
from .query import DomainQueries, InstanceQueryBuilder, SPARQLExecutor
from .cache import MetadataCache

# SHACL validation lives here, in the layer that owns the shapes.
from .validation import (
    SHACLValidator, ValidationResult, ValidationIssue, ValidationSeverity
)
# Cross-file SHACL engine (merge-and-scope); the wizards' save gates and
# the data-tree validator both run through it.
from .input_contract import (
    InputContract,
    ValidationReport,
    ValidationViolation,
    augment_with_external_types,
    get_cached_contract,
)

# Factory functions for refactored components
def create_validator(ontology_manager: 'OntologyManager') -> SHACLValidator:
    """Create a SHACLValidator with proper dependencies."""
    return SHACLValidator(ontology_manager)

def create_query_builder(ontology_manager: 'OntologyManager') -> DomainQueries:
    """
    Create a query builder with proper dependencies.

    Returns DomainQueries for backward compatibility with code that used
    create_query_builder(). The DomainQueries class provides all domain
    query methods previously available in DynaMatQueryBuilder.

    For direct access, use ontology_manager.domain_queries instead.
    """
    return ontology_manager.domain_queries

def create_instance_query_builder(ontology_manager: 'OntologyManager') -> InstanceQueryBuilder:
    """Create an InstanceQueryBuilder with proper dependencies."""
    return InstanceQueryBuilder(ontology_manager)

__all__ = [
    # Main interface
    'OntologyManager',

    # Data classes
    'PropertyMetadata',
    'ClassMetadata',
    'UnitInfo',

    # Shared types
    'InstanceResult',
    'QuantityValueDict',

    # Specialized components
    'OntologyLoader',
    'NamespaceManager',
    'SPARQLExecutor',
    'DomainQueries',
    'MetadataCache',
    'GUISchemaBuilder',

    # Additional components
    'SHACLValidator',
    'ValidationResult',
    'ValidationIssue',
    'ValidationSeverity',
    'InputContract',
    'ValidationReport',
    'ValidationViolation',
    'augment_with_external_types',
    'get_cached_contract',
    'InstanceQueryBuilder',

    # Factory functions
    'create_validator',
    'create_query_builder',
    'create_instance_query_builder'
]