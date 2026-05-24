"""
Query layer — SPARQL execution, domain helpers, instance indexing, calibration.

Re-exports the public classes and functions from every submodule in
:mod:`dynamat.ontology.query` so callers can write
``from dynamat.ontology.query import DomainQueries`` instead of
reaching into submodule paths.  The design doc
``hybrid_storage_architecture.md`` lives alongside this module and
documents how the current in-memory index fits into the planned
TTL + SQLite + columnar storage architecture.

Submodules
----------
- :mod:`.sparql_executor` — low-level SPARQL execution + caching.
- :mod:`.domain_queries` — high-level material / specimen / test
  queries; standalone elastic-test discovery.
- :mod:`.shpb_domain_queries` — SHPB-specialised batch queries
  (bar / specimen / material / gauge property lookups).
- :mod:`.instance_query_builder` — in-memory index + lazy TTL load.
- :mod:`.quantity_helpers` — coerce QV dicts / rdflib values / scalars
  to ``float``.
- :mod:`.calibration_experiment_loader` — assemble JC-PINN-ready
  datasets from SHPB tests.
- :mod:`.calibration_browse_queries` — discover past calibration
  runs on disk for the Model Browser launcher.
- :mod:`.batch_inheritance` — canonical set of predicates owned by
  ``dyn:SpecimenBatchID`` and inherited by linked specimens; helpers
  for strip-on-export and merge-on-read.
"""

from .batch_inheritance import (
    BATCH_OWNED_PREDICATE_LOCALS,
    BATCH_OWNED_PREDICATE_URIS,
    merge_batch_inherited,
    strip_batch_owned_for_export,
)
from .calibration_browse_queries import CalibrationBrowseQueries
from .calibration_experiment_loader import (
    CalibrationDataset,
    CalibrationExperimentLoader,
    JCBounds,
    TestData,
    TestManifestEntry,
)
from .domain_queries import DomainQueries, discover_elastic_tests
from .instance_query_builder import InstanceQueryBuilder
from .quantity_helpers import extract_numeric_value, extract_uncertainty_value
from .shpb_domain_queries import SHPBDomainQueries
from .sparql_executor import SPARQLExecutor

__all__ = [
    # SPARQL execution
    "SPARQLExecutor",
    # Domain queries
    "DomainQueries",
    "SHPBDomainQueries",
    "discover_elastic_tests",
    # Instance indexing
    "InstanceQueryBuilder",
    # QuantityValue coercion
    "extract_numeric_value",
    "extract_uncertainty_value",
    # Calibration datasets
    "CalibrationExperimentLoader",
    "CalibrationDataset",
    "TestData",
    "TestManifestEntry",
    "JCBounds",
    # Calibration browse / discovery
    "CalibrationBrowseQueries",
    # Specimen -> SpecimenBatchID inheritance
    "BATCH_OWNED_PREDICATE_LOCALS",
    "BATCH_OWNED_PREDICATE_URIS",
    "merge_batch_inherited",
    "strip_batch_owned_for_export",
]
