"""SHPB I/O — bridges between raw CSV / RDF and the SHPB analysis pipeline.

Role
----
Six modules wire the SHPB analysis state to and from disk:

- :class:`CSVDataHandler` — validate + write raw-signal DataFrames.
- :class:`TestTTLLoader` — the **single** SHPB TTL→params parser: rebuilds
  per-stage form data from a previously exported test TTL, for both the
  wizard's re-analysis path and headless callers.
- :func:`resolve_equipment` — the **single** bar / gauge / material
  resolver, turning a test's equipment URIs into the dict
  :func:`build_calculator` consumes.
- :class:`SpecimenLoader` — query specimens / individuals from the
  RDF graph (delegates equipment-property reads to
  :class:`SHPBDomainQueries`).
- :mod:`series_config` — ontology-backed series metadata loaders
  (:func:`get_series_metadata` / :func:`get_windowed_series_metadata`).
- :func:`build_calculator` — assemble a configured
  :class:`StressStrainCalculator` from wizard analysis state, with
  unit-aware SI conversion of every numeric input.
- :func:`build_series_graph` — assemble the windowed + processed
  ``dyn:DataSeries`` RDF graph from calculator outputs.
- :mod:`response_end` — the one reader of the operator's end of the
  response (``dyn:hasResponseEndIndex``): from a form, a record, or the
  test TTL beside a processed file, and the cut of results and frames
  (imported as a module, not re-exported).
- :mod:`processed_files` — the bytes of the processed CSV and its Parquet
  twin, shared by the export and the regeneration (imported as a module).

Ontology Terms
--------------
None bound at the package level — see individual modules:
``CSVDataHandler`` operates on raw CSVs (no ontology coupling);
``SpecimenLoader`` and ``build_calculator`` consume specimen +
equipment individuals; ``build_series_graph`` writes
``dyn:DataSeries`` / ``dyn:AnalysisFile`` instances with their
metadata triples.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core` — owns
  :class:`StressStrainCalculator` and the
  :data:`SHPB_PROVENANCE_RULES` chain-of-derivation table.
- :mod:`dynamat.ontology.query.shpb_domain_queries` — owns the
  SHPB-specific batch queries that this layer's specimen / material
  / bar / gauge reads delegate to.
- :mod:`dynamat.gui.widgets.analysis.shpb.pages` — primary consumer.

Notes
-----
Top-level imports through this package run during the wizard's
boot sequence, before the ``OntologyManager`` is fully initialised.
The ``calculator_builder`` and ``results_graph_builder`` modules
defer their ``ontology`` / ``gui.parsers`` imports inside the
public functions to keep the cold-start import graph cycle-free.

Public API
----------
- :class:`SpecimenLoader`
- :class:`CSVDataHandler`
- :class:`TestTTLLoader` / :class:`SHPBStateLike`
- :func:`build_calculator`
- :func:`build_series_graph`
- :func:`resolve_equipment`
- :func:`write_test_bundle` / :func:`assemble_test_graph` /
  :class:`RecordWriteResult` -- the test-record writer
  (:mod:`.record_writer`; the wizard's export and the headless service)
"""

from .calculator_builder import build_calculator
from .csv_data_handler import CSVDataHandler
from .equipment_resolver import resolve_equipment
from .results_graph_builder import build_series_graph
from .specimen_loader import SpecimenLoader
from .ttl_loader import SHPBStateLike, TestTTLLoader
from .record_writer import RecordWriteResult, assemble_test_graph, write_test_bundle

__all__ = [
    'SpecimenLoader',
    'CSVDataHandler',
    'TestTTLLoader',
    'SHPBStateLike',
    'build_calculator',
    'build_series_graph',
    'resolve_equipment',
    'RecordWriteResult',
    'assemble_test_graph',
    'write_test_bundle',
]
