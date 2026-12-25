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
- :mod:`.quantity_helpers` — the single measurement-BNode reader (point
  ``qudt:QuantityValue`` or ``qudt:lowerBound`` / ``qudt:upperBound``
  corridor into a ``QuantityValueDict``); coerce QV dicts / rdflib values
  / scalars to ``float``.
- :mod:`.calibration_experiment_loader` — assemble PINN-ready
  datasets from SHPB tests.
- :mod:`.calibration_browse_queries` — discover past calibration
  runs on disk for the Model Browser launcher.
- :mod:`.comparison_fields` — the values that tell a set of loaded
  tests apart, for coloring their curves.
- :mod:`.batch_inheritance` — canonical set of predicates owned by
  ``dyn:SpecimenBatchID`` and inherited by linked specimens; helpers
  for strip-on-export and merge-on-read.
- :mod:`.export_control` — ``dyn:isExportControlled`` flag lookup and
  restricted-root path routing for export-controlled materials.
- :mod:`.reference_index` — reverse-reference index over TTL trees
  (``prov:used`` / ``prov:wasInformedBy`` / ``prov:hadMember`` /
  ``prov:wasDerivedFrom`` / ``dyn:usedDesign``), refreshed by file mtime on every lookup; one
  shared instance per root set via ``OntologyManager.get_reference_index``.
- :mod:`.reference_check` — block-on-referrer integrity checks for
  delete flows (a calibration's tests, ensemble
  ``prov:hadMember`` seed cards, model ``dyn:usedDesign`` designs), and the
  card names a renumber must not reuse (``runs_naming_cards``).
"""

from __future__ import annotations

from .batch_inheritance import (
    BATCH_OWNED_PREDICATE_LOCALS,
    BATCH_OWNED_PREDICATE_URIS,
    merge_batch_inherited,
    strip_batch_owned_for_export,
)
from .calibration_browse_queries import CalibrationBrowseQueries
from dynamat.models.constitutive import ParameterBounds
from .calibration_experiment_loader import (
    CalibrationDataset,
    CalibrationExperimentLoader,
    TestData,
    TestManifestEntry,
    resolve_surface_tstar_ref,
)
from .comparison_fields import (
    MEAN_STRAIN_RATE,
    ComparisonField,
    curve_values,
    differing_fields,
    record_values,
)
from .domain_queries import DomainQueries, discover_elastic_tests
from .export_control import (
    batches_root_for_batch,
    calibration_root_for_material,
    controlled_material_codes,
    controlled_material_uris,
    export_controlled_names,
    individuals_dir_for_flag,
    is_material_export_controlled,
    lattice_designs_root_for_materials,
    references_export_controlled_material,
    specimens_root_for_material,
)
from .instance_query_builder import InstanceQueryBuilder
from .quantity_helpers import (
    BOUNDS_PATTERN,
    QUANTITY_VALUE_PATTERN,
    extract_bounds_dict,
    extract_measurement_dict,
    extract_numeric_value,
    extract_quantity_value_dict,
    extract_uncertainty_value,
    is_bounds_bnode,
    is_quantity_value_bnode,
)
from .reference_check import (
    Referrer,
    calibrations_using_tests,
    ensembles_referencing,
    ensembles_referencing_any,
    models_using_design,
    runs_naming_cards,
)
from .reference_index import ReferenceIndex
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
    # Measurement BNode reader (point value + bounds corridor)
    "extract_measurement_dict",
    "is_quantity_value_bnode",
    "extract_quantity_value_dict",
    "is_bounds_bnode",
    "extract_bounds_dict",
    "QUANTITY_VALUE_PATTERN",
    "BOUNDS_PATTERN",
    # Calibration datasets
    "CalibrationExperimentLoader",
    "CalibrationDataset",
    "TestData",
    "TestManifestEntry",
    "ParameterBounds",
    "resolve_surface_tstar_ref",
    # Values that tell loaded tests apart
    "ComparisonField",
    "MEAN_STRAIN_RATE",
    "curve_values",
    "differing_fields",
    "record_values",
    # Calibration browse / discovery
    "CalibrationBrowseQueries",
    # Specimen -> SpecimenBatchID inheritance
    "BATCH_OWNED_PREDICATE_LOCALS",
    "BATCH_OWNED_PREDICATE_URIS",
    "merge_batch_inherited",
    "strip_batch_owned_for_export",
    # Export-control routing
    "is_material_export_controlled",
    "references_export_controlled_material",
    "specimens_root_for_material",
    "calibration_root_for_material",
    "lattice_designs_root_for_materials",
    "batches_root_for_batch",
    "individuals_dir_for_flag",
    "controlled_material_uris",
    "controlled_material_codes",
    "export_controlled_names",
    # Delete-flow referential integrity
    "ReferenceIndex",
    "Referrer",
    "calibrations_using_tests",
    "ensembles_referencing",
    "ensembles_referencing_any",
    "models_using_design",
    "runs_naming_cards",
]
