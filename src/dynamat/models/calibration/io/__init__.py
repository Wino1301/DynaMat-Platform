"""Calibration RDF / JSON persistence — shared between the PINN and Fit methods.

Role
----
Three writers that turn a calibration run's in-memory dicts into
on-disk artefacts under the shared
:class:`dyn:JCCalibrationActivity` / :class:`dyn:JCParameterCard`
ontology schema.  Two RDF (Turtle / TTL) writers + one JSON writer;
all stateless save for the ontology-manager handle the TTL writers
cache.  Consumed today by :mod:`dynamat.models.calibration.pinn` (per-seed +
ensemble training runs) and :mod:`dynamat.models.calibration.fit` (simplified
nonlinear-LS fit) — both treat this package as the source of truth
for the calibration RDF schema (Decision 6 of the doc pass).

- :mod:`dynamat.models.calibration.io.ttl_writer` — :class:`CalibrationTTLWriter` produces the
  per-seed :class:`dyn:JCCalibrationActivity` + :class:`dyn:JCParameterCard`
  TTL pair.  Owns the canonical :data:`JC_PARAM_MAP` table mapping
  the 5 JC parameter names to their ``dyn:has*`` ontology properties,
  ``qkdv:`` quantity kinds, and ``unit:`` URIs.  The
  ``dyn:PINNHyperparameterConfig`` schema (35 properties) is resolved
  at write time from the ontology via the ``gui:hasFieldName``
  annotation — see :meth:`CalibrationTTLWriter._load_hyperparameter_schema`.
- :mod:`dynamat.models.calibration.io.ensemble_writer` — :class:`EnsembleTTLWriter` inherits from
  :class:`CalibrationTTLWriter` and adds two methods for the
  ensemble-level pair: :class:`dyn:EnsembleCalibrationActivity` +
  :class:`dyn:EnsembleParameterCard`.  Inheritance gives free access
  to the parent's URI resolution helper (``_uri``), QV BNode builder
  (``_jc_param_qv``), calibration-config + applicability-condition +
  DQV-measurement + analysis-files writers — so the only ensemble-
  specific code is the two ``write_ensemble_*`` driver methods.
- :mod:`dynamat.models.calibration.io.applicability` —
  :func:`applicability_conditions` reads the strain / strain-rate / T*
  ranges a card applies over off its dataset, for every card producer;
  ``read_ranges`` reads them back off a card and ``check_history`` /
  ``check_value`` / ``check_span`` warn when a consumer asks the card for
  more, for every card consumer.
- :mod:`dynamat.models.calibration.io.quality_metrics` — the one table from
  assessment-summary keys to the card's ``dqv:QualityMeasurement`` metrics,
  used by every card writer and by the run-folder loader.
- :mod:`dynamat.models.calibration.io.json_writer` — :class:`TrainingCardWriter` produces the
  ``training_card.json`` reproducibility record.  Pure-JSON output
  with numpy-type sanitisation (recursive ``_sanitize`` over dicts
  + lists, ``_json_default`` fallback at serialize time).  No
  ontology coupling; same data captured in a different serialization
  for tools that don't speak RDF (notebooks, plotting, MAT_224
  pipelines).

The TTL writers route every ``qudt:QuantityValue`` BNode through
:func:`dynamat.gui.parsers.rdf_core.create_quantity_value` (Decision 7
of the doc pass) — the canonical platform helper used by every other
RDF-emitting module.  The writer's own ``_jc_param_qv`` is a thin
wrapper that filters NaN uncertainties and passes the rest to the
shared helper.

Both TTL writers require an :class:`OntologyManager` at construction
(Decision 8) — the writer reads namespaces + prefix bindings from
``ontology_manager.namespace_manager``; ``None`` raises ``ValueError``
loudly so callers can't fall back to a hardcoded namespace map.

Ontology Terms
--------------
Writes the full per-seed + ensemble vocabulary; see :mod:`dynamat.models.calibration.io.ttl_writer`
and :mod:`dynamat.models.calibration.io.ensemble_writer` module docstrings for the URI inventories.
Key URIs:

- ``dyn:JCCalibrationActivity`` / ``dyn:EnsembleCalibrationActivity``
- ``dyn:JCParameterCard`` / ``dyn:EnsembleParameterCard``
- ``dyn:CalibrationConfig`` / ``dyn:PINNHyperparameterConfig`` BNodes
- ``dyn:ParamSpreadMetric`` / ``dyn:SurfaceUncertaintyMetric`` /
  ``dyn:AdequacyConcordanceMetric`` (ensemble DQV)
- ``dyn:hasEnsembleIQR`` on each ensemble-card JC parameter QV BNode
- ``dyn:hasIdentifiabilityFlag_M`` on every parameter card
- ``qudt:QuantityValue`` / ``qudt:standardUncertainty`` /
  ``qudt:lowerBound`` / ``qudt:upperBound`` (via :mod:`rdf_core`)
- PROV-O: ``prov:startedAtTime`` / ``prov:endedAtTime`` /
  ``prov:used`` / ``prov:generated`` / ``prov:wasGeneratedBy`` /
  ``prov:wasInformedBy`` / ``prov:hadMember``

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — primary consumer;
  invokes :class:`CalibrationTTLWriter` per seed and
  :class:`EnsembleTTLWriter` once per ensemble run.  Also calls
  :class:`TrainingCardWriter` for the JSON sibling at both
  per-seed and ensemble level.
- :mod:`dynamat.models.calibration.pinn.core.config` — :class:`TrainingConfig`
  shadow source of the hyperparameter fields written under
  ``dyn:PINNHyperparameterConfig``; TYPE_CHECKING import for type
  annotations.  Coupling now mediated by the ontology's
  ``gui:hasFieldName`` annotations (single source of truth bridge).
- :mod:`dynamat.gui.parsers.rdf_core` — canonical platform QV BNode
  builder consumed by ``_jc_param_qv``.
- :mod:`dynamat.ontology.core.namespace_manager` — namespace
  resolution + graph prefix binding via
  ``setup_graph_namespaces``.
- :mod:`dynamat.models.calibration.fit.io.writer` — sibling-package consumer
  treating these writers as the shared calibration RDF schema
  (Decision 6, closed 2026-05-13).
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.results_page`
  — GUI consumer of :class:`CalibrationTTLWriter` for the
  "Save Card" flow.

Public API
----------
- :class:`CalibrationTTLWriter`
- :class:`EnsembleTTLWriter`
- :class:`TrainingCardWriter`
- :data:`JC_PARAM_MAP` — shared JC-parameter → ontology mapping
  (consumed by both TTL writers).
- :func:`applicability_conditions` — a card's ``applicability`` payload
  (see :mod:`.applicability`).
- :func:`quality_measurements` / :func:`quality_summary` — a card's quality
  values from an assessment summary, and back; :func:`validation_measurements`
  — the fit-quality values over the run's validation set (see
  :mod:`.quality_metrics`).
- :class:`RunName`, :func:`parse_run_name`, :func:`renumbered_run_name`,
  :func:`run_display_label`, :func:`card_local_name`,
  :func:`run_name_from_card_uri`, :func:`validation_set_uri`,
  :data:`RUN_NAME_RE` — the run-name
  identity token these writers embed in every card / activity URI,
  parsed back out for display, renumbered in place, and mapped to and
  from the card URI it names (see :mod:`.run_names`).
"""

from .applicability import applicability_conditions
from .ensemble_writer import EnsembleTTLWriter
from .quality_metrics import quality_measurements, quality_summary, validation_measurements
from .json_writer import TrainingCardWriter
from .run_names import (
    RUN_NAME_RE,
    RunName,
    card_local_name,
    parse_run_name,
    renumbered_run_name,
    run_display_label,
    run_name_from_card_uri,
    validation_set_uri,
)
from .ttl_writer import JC_PARAM_MAP, CalibrationTTLWriter

__all__ = [
    "CalibrationTTLWriter",
    "EnsembleTTLWriter",
    "TrainingCardWriter",
    "JC_PARAM_MAP",
    "applicability_conditions",
    "quality_measurements",
    "quality_summary",
    "validation_measurements",
    "RUN_NAME_RE",
    "RunName",
    "card_local_name",
    "parse_run_name",
    "renumbered_run_name",
    "run_display_label",
    "run_name_from_card_uri",
    "validation_set_uri",
]
