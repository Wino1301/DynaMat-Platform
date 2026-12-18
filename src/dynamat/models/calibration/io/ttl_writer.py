"""CalibrationTTLWriter: serialises the calibration activity + parameter card.

Role
----
Writes two TTL artifacts per single-seed calibration run.  The RDF
classes follow the resolved :class:`ConstitutiveModel` (Johnson-Cook by
default, or Zerilli-Armstrong when ``data["model"]`` carries a ZA
descriptor):

- :class:`dyn:JCCalibrationActivity` / :class:`dyn:ZACalibrationActivity`
  — the PROV-O activity recording the run (method, seed, timestamps, used
  tests, generated card, model-typed bounds link, calibration config +
  hyperparameter config blank nodes, associated analysis files).
- :class:`dyn:JCParameterCard` / :class:`dyn:ZAParameterCard` — the
  fitted-parameters output
  (5 JC parameter QV BNodes with standard uncertainty,
  ``dyn:forMaterial`` link, ``dyn:isActive`` flag,
  ``prov:wasGeneratedBy`` back-link to the activity, applicability
  conditions, DQV quality measurements,
  ``dyn:hasIdentifiabilityFlag_M``).

The ensemble-level companion lives in :mod:`ensemble_writer`.

QV BNode creation is delegated to
:func:`dynamat.gui.parsers.rdf_core.create_quantity_value` — the
canonical platform helper used by every other RDF-emitting module
(SHPB writers, calibration data, instance writers).  This writer
provides the JC-parameter-specific (property → unit, quantity-kind)
mapping and lets :mod:`rdf_core` handle every other concern
(numericValue + unit + standardUncertainty triples, NaN filtering).
The applicability corridors go through the sibling helper
:func:`dynamat.gui.parsers.rdf_core.create_bounds_quantity_value`
the same way, so this module emits no measurement triple itself.

Ontology Terms
--------------
Writes:

- ``rdf:type`` ``dyn:JCCalibrationActivity`` /
  ``dyn:JCParameterCard`` /
  ``dyn:CalibrationConfig`` /
  ``dyn:PINNHyperparameterConfig`` (BNodes) /
  ``owl:NamedIndividual``.
- ``dyn:hasMethod`` / ``dyn:isActive`` / ``dyn:forMaterial`` /
  ``dyn:hasIdentifiabilityFlag_M``.
- ``dyn:hasSeed`` — emitted on the parameter card (informational)
  and the PINNHyperparameterConfig BNode (reproducibility); not on
  the activity (was a redundant third copy).
- ``dyn:usedJCBounds`` / ``dyn:usedZABounds`` — the bounds card the run
  searched in (:meth:`CalibrationTTLWriter._write_bounds_links`), with a
  ``prov:qualifiedUsage`` carrying the checksum of its values as read.
- ``dyn:hasChecksum`` / ``dyn:hasChecksumAlgorithm``
  ``dyn:SHA256_ValueDigest`` — on every card, the checksum of its values
  (:func:`~dynamat.ontology.card_digest.stamp_card_digest`).
- ``prov:wasDerivedFrom`` / ``prov:qualifiedDerivation`` — a forked or
  continued card's parent, with the checksum of its values then.
- ``dyn:hasCalibrationConfig`` /
  ``dyn:hasHyperparameterConfig`` / ``dyn:hasMeasurementCriterion``
  / ``dyn:hasMetric`` / ``dyn:hasOperator`` / ``dyn:hasThreshold`` /
  ``dyn:hasSpecimenBatchFilter`` / ``dyn:hasExcludedTest`` (the two
  dataset-selection filters on the CalibrationConfig BNode) /
  ``dyn:hasValidationSet`` (the tests held out of training).
- ``dyn:ValidationSet`` / ``prov:hadMember`` — the named
  ``<run>_ValidationSet`` node and its tests.
- ``dyn:hasScoredFile`` — the set -> each file its card was scored on,
  with its checksum then (:meth:`_write_scored_files`).
- ``dyn:hasJCYieldStrength`` / ``dyn:hasHardeningConstant`` /
  ``dyn:hasJCHardeningExponent`` / ``dyn:hasStrainRateCoefficient``
  / ``dyn:hasThermalSofteningCoefficient`` (the 5 JC parameter
  properties; A and n are gray-zone subproperties of the shared
  material parents, see :data:`JC_PARAM_MAP`).
- ``dyn:hasReferenceStrainRate`` — QV BNode recording the
  ``edot_ref`` convention the fitted C is expressed against
  (emitted when the payload carries ``edot_ref``).
- ``dyn:hasApplicableStrainRange`` / ``dyn:hasApplicableStrainRateRange``
  / ``dyn:hasApplicableTstarRange`` (sub-properties of
  ``dyn:hasApplicabilityCondition``), as named by the payload's
  conditions (:func:`~dynamat.models.calibration.io.applicability.applicability_conditions`).
- ``dyn:hasAnalysisFile`` / ``dyn:hasFilePath``.
- ``dyn:DeterminedValue`` / ``dyn:SpecifiedValue`` — value roles: the
  fitted parameters and the applicability corridors are determined,
  the reference strain rate is specified.
- 33 ``dyn:has*`` PINN hyperparameter properties (full list in
  :meth:`CalibrationTTLWriter._load_hyperparameter_schema`).
- ``rdfs:label``.
- ``prov:startedAtTime`` / ``prov:endedAtTime`` / ``prov:generated`` /
  ``prov:wasGeneratedBy``.
- ``prov:wasInformedBy`` — each test the run rests on and the analysis
  whose file it read (payload ``test_uris`` / ``analyses``), and the
  parent run of a continued one.
- ``prov:used`` / ``prov:qualifiedUsage`` / ``prov:Usage`` /
  ``prov:entity`` with ``dyn:hasChecksum`` / ``dyn:hasChecksumAlgorithm``
  — each input file and its checksum as read (payload ``used_files``).
- ``qudt:QuantityValue`` / ``qudt:numericValue`` / ``qudt:unit``
  / ``qudt:hasQuantityKind`` / ``qudt:standardUncertainty`` (point
  values, via :mod:`rdf_core`).
- ``dyn:BoundsQuantityValue`` / ``qudt:lowerBound`` /
  ``qudt:upperBound`` — the applicability-condition corridor BNode
  (:meth:`CalibrationTTLWriter._write_applicability_condition`, via
  :mod:`rdf_core`).
- ``dqv:hasQualityMeasurement`` / ``dqv:isMeasurementOf`` /
  ``dqv:value``, and ``dqv:computedOn`` the run's ``dyn:ValidationSet``
  on a validation measurement.
- ``gui:hasVisualizationType``.
- ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` / ``dyn:hasAppVersion``
  / ``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate`` on the activity and
  the card, and ``dyn:hasUser`` (the operator) on the activity
  (:meth:`CalibrationTTLWriter._write_entity_metadata`). The creator is
  required: a payload without ``created_by`` raises ``ValueError``.
- ``dyn:hasSoftware`` / ``dyn:hasAppCommit`` / ``dyn:hasUncommittedChanges``
  on the activity only: the code the calibration ran with
  (:func:`dynamat.ontology.provenance.add_code_stamps`).

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` —
  :func:`create_quantity_value` for point-value BNodes and
  :func:`create_bounds_quantity_value` for the applicability corridors.
- :mod:`dynamat.ontology.core.namespace_manager` — namespace
  resolution + ``setup_graph_namespaces`` for prefix binding.
- :mod:`dynamat.models.calibration.io.ensemble_writer` — sister writer
  for the ensemble-level TTL artifacts; reuses
  :data:`JC_PARAM_MAP` and the ``_uri`` / ``_jc_param_qv`` patterns.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — primary consumer
  (per-seed calls).
- :mod:`dynamat.models.calibration.fit.io.writer` — sibling-package consumer
  (this writer's TTL schema is the de-facto shared calibration
  RDF schema).

Public API
----------
- :class:`CalibrationTTLWriter`
- :func:`uncertainty_source`, :data:`BASIS_TO_SOURCE` — the
  ``dyn:hasUncertaintySource`` value of a card's standard errors
  (moved here from the wizard's ``calibration_writer`` on 2026-10-19,
  when the ensemble snapshot retrofit became its second caller)

Notes
-----
The hyperparameter schema is driven by the ontology — every
property under a registered ``dyn:*HyperparameterConfig`` class
carrying a ``gui:hasFieldName`` annotation is picked up at write
time, along with its ``rdfs:range`` for typing.  Dispatch is by
``data["method"]`` against :data:`_SCHEMA_SPECS`: ``"PINN"`` →
:class:`dyn:PINNHyperparameterConfig`, ``"SimplifiedFit"`` →
:class:`dyn:SimplifiedFitHyperparameterConfig`.  Two code-side
adjuncts remain: :data:`_CONVERTER_OVERRIDES` for the four PINN
fields that need non-trivial value coercion, and the per-spec
``domain_free_fields`` tuple for properties reused across classes
(e.g. ``dyn:hasSeed``).  Adding a new hyperparameter to either
method requires only the dataclass field + the ontology property
(with ``gui:hasFieldName "<field_name>"``) — the writer needs no
edits unless the new field requires non-default coercion.  Adding
a third calibration method means a new ontology subclass plus a
new entry in :data:`_SCHEMA_SPECS`; everything else stays put.
"""

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, URIRef
from rdflib.plugins.sparql import prepareQuery

from dynamat.gui.parsers.rdf_core import (
    create_bounds_quantity_value,
    create_quantity_value,
)
from dynamat.models.constitutive import JOHNSON_COOK, ConstitutiveModel
from dynamat.ontology.card_digest import stamp_card_digest
from dynamat.ontology.payload_checksum import (
    write_derivation, write_scored_files, write_used_values,
)
from dynamat.ontology.run_inputs import write_run_inputs
from dynamat.ontology.provenance import add_code_stamps, running_code
from dynamat.ontology.query.binding_helpers import bind_literal, bind_uri, finalize
from dynamat.ontology.value_roles import DETERMINED, SPECIFIED

from .quality_metrics import validation_measurements
from .run_names import validation_set_uri

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.core.config import TrainingConfig
    from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _HyperparameterSchemaSpec:
    """Per-method schema spec consumed by :meth:`_load_hyperparameter_schema`.

    Attributes
    ----------
    class_local_name : str
        Ontology class local name (e.g. ``"PINNHyperparameterConfig"``).
        Used both as the SPARQL ``rdfs:domain`` filter and as the
        ``rdf:type`` triple object on the emitted BNode.
    domain_free_fields : tuple[str, ...]
        Ontology property local names whose ``rdfs:domain`` is not the
        config class but which logically belong to it (because they
        are reused across multiple classes, e.g. ``dyn:hasSeed``).
        Resolved by separate per-property lookups against the same
        ``gui:hasFieldName`` + ``rdfs:range`` annotations.
    """

    class_local_name: str
    domain_free_fields: tuple[str, ...] = ()


# Spec registry — keyed by the ``method`` string the activity carries
# in ``dyn:hasMethod``.  The key matches the local name of the
# ``dyn:CalibrationMethod`` individual the writer emits via
# ``DYN[method]``, so the dispatch label *is* the URI fragment.
# Adding a third calibration method means adding a new ontology
# subclass + a new ``_HyperparameterSchemaSpec`` here; the writer code
# stays unchanged.
_SCHEMA_SPECS: dict[str, _HyperparameterSchemaSpec] = {
    # ``PINN`` matches the ``dyn:PINN`` CalibrationMethod individual in
    # ``class_individuals/jc_calibration_individuals.ttl`` (renamed from
    # the old ``JCPINN`` individual 2026-06-25 — the PINN method is
    # model-agnostic).
    "PINN": _HyperparameterSchemaSpec(
        class_local_name="PINNHyperparameterConfig",
        # ``hasFixedParameters`` moved to the shared
        # ``dyn:HyperparameterConfig`` domain when the SimplifiedFit
        # branch gained fixed-parameter support, so this exact-domain
        # query no longer matches it — it has to be named here or the
        # PINN silently stops emitting it.  (The GUI form builder is
        # unaffected: its query walks ``rdfs:subClassOf*``.)
        domain_free_fields=("hasSeed", "hasFixedParameters"),
    ),
    "SimplifiedFit": _HyperparameterSchemaSpec(
        class_local_name="SimplifiedFitHyperparameterConfig",
        # JCFitConfig.verbose has no ontology counterpart (console-output
        # knob; not a tunable parameter that affects fit results) — so
        # the schema only carries the 5 direct properties that do, plus
        # the shared-domain fixed-parameter field.
        domain_free_fields=("hasFixedParameters",),
    ),
}


#: ``UncertaintyResult["uncertainty_basis"]`` -> the ``dyn:hasUncertaintySource``
#: vocabulary.  The estimator module names its own bases and knows nothing of
#: the ontology; the card writer is the layer that owns the translation.
BASIS_TO_SOURCE: dict[str, str] = {
    "cluster_robust": "cluster_robust",
    "iid_curvature": "hessian",
}


def uncertainty_source(unc: dict[str, Any]) -> str:
    """
    Resolve ``dyn:hasUncertaintySource`` for a card's published standard errors.

    The Fit path sets ``uncertainty_source`` outright (its ensemble
    runner picks between the analytic form and the cluster bootstrap).
    The PINN path instead reports which basis
    :class:`~dynamat.models.calibration.pinn.assessment.uncertainty.HessianUncertainty`
    fell back to, so map that.  ``""`` when neither is present — the
    writers omit the triple rather than guess, and a reader treats
    absence as "jacobian" on a fit card and "hessian" on a PINN card.

    Two callers build card payloads from an uncertainty dict: the
    wizard's export (``calibration_writer._build_card_data``) and the
    ensemble snapshot retrofit
    (:func:`dynamat.models.calibration.pinn.ensemble.snapshot.rewrite_seed_cards`).

    Parameters
    ----------
    unc : dict
        A Fit uncertainty dict or a PINN ``UncertaintyResult``.

    Returns
    -------
    str
        One of the ``dyn:hasUncertaintySource`` values, or ``""``.
    """
    explicit = unc.get("uncertainty_source")
    if explicit:
        return str(explicit)
    return BASIS_TO_SOURCE.get(unc.get("uncertainty_basis", ""), "")


class CalibrationTTLWriter:
    """Write :class:`dyn:JCCalibrationActivity` + :class:`dyn:JCParameterCard` as TTL.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Required.  The writer reads ``ontology_manager.namespace_manager``
        for namespace resolution + graph prefix binding.

    Attributes
    ----------
    om : OntologyManager
        Stored manager (alias for the constructor argument).
    _ns : NamespaceManager
        Cached ``om.namespace_manager`` for ergonomic
        ``self._ns.DYN[...]`` and ``self._ns.resolve_prefixed_uri(...)``
        access.
    _schema_cache : dict[str, list]
        Per-method hyperparameter schema cache keyed by class local
        name.  Populated lazily by :meth:`_load_hyperparameter_schema`
        on first use.
    _rule_evaluator : RuleEvaluator or None
        The ``gui:`` form rules, built on first use by
        :meth:`_drop_rule_hidden_fields`.
    """

    #: Datatype map for full-URI form-data keys emitted from the
    #: ``dyn:CalibrationConfig`` BNode.  See
    #: :meth:`_write_calibration_config` — only keys listed here are
    #: round-tripped, so adding a new ontology property to the
    #: CalibrationConfig schema also requires a one-line addition
    #: below to make the writer emit it.  Keep the mapping consistent
    #: with the ``rdfs:range`` declared in
    #: ``class_properties/jc_calibration_class.ttl``.
    _CFG_PROPERTY_TYPES: dict[str, URIRef] = {
        "https://dynamat.utep.edu/ontology#hasForwardEvalPoints": XSD.integer,
        # Which training snapshot the forward sweep / MAT_224 export
        # evaluated ("best_data", "final", ...).  Pinned by Page 10 at
        # Compute time; without it a re-export cannot know which
        # checkpoint produced the shipped tables (run 014's best_data
        # was degenerate while its final was the monotone surface).
        "https://dynamat.utep.edu/ontology#hasForwardCheckpoint": XSD.string,
        # Stage the run's derived artefacts (parameter-card head,
        # standard errors, assessment + surface CSVs) describe after a
        # snapshot rebuild on the Export page.  Absent → artefacts are
        # the as-trained final-epoch derivation.  Pairs with
        # hasForwardCheckpoint: that one names the tabulated
        # surrogate's network, this one names the card's.
        "https://dynamat.utep.edu/ontology#hasExportSnapshot": XSD.string,
        # Constant T* the OOD surface CSVs are sliced at — pinned by
        # the OOD page's T*_ref control, consumed by the snapshot
        # rebuild's surface regeneration.  Absent → the generator's
        # dataset-blind 0.15 default (pre-2026-08 exports).
        "https://dynamat.utep.edu/ontology#hasSurfaceTstarRef": XSD.double,
        # Data-window knobs — set by the DQV Setup page's auto-built
        # CalibrationConfig form, consumed by
        # :meth:`CalibrationExperimentLoader.load` to gate
        # ``w_point`` (min stress / min strain) and the loading-window
        # end (drop fraction).  Round-tripping these so a loaded run
        # can reproduce the exact data-window the user trained against.
        "https://dynamat.utep.edu/ontology#hasMinStressThreshold": XSD.double,
        "https://dynamat.utep.edu/ontology#hasMinStrainThreshold": XSD.double,
        "https://dynamat.utep.edu/ontology#hasStressDropFraction": XSD.double,
        # Window *start* policy: when true the training window opens at
        # each test's DQV science-window start rather than its detected
        # loading start.  Round-tripped alongside the thresholds because
        # it changes which points w_point marks, so a run cannot be
        # reproduced without it.
        "https://dynamat.utep.edu/ontology#hasEquilibriumGatedStart": XSD.boolean,
    }

    def __init__(self, ontology_manager: "OntologyManager") -> None:
        if ontology_manager is None:
            raise ValueError(
                "CalibrationTTLWriter requires an OntologyManager — "
                "the writer reads namespaces from "
                "ontology_manager.namespace_manager."
            )
        self.om = ontology_manager
        self._ns = ontology_manager.namespace_manager
        self._schema_cache: dict[str, list[tuple[str, str, URIRef]]] = {}
        self._rule_evaluator = None

    def write_activity(
        self,
        data: dict[str, Any],
        path: Path,
    ) -> Path:
        """Write a calibration-activity TTL file.

        The activity RDF class follows the resolved model:
        ``dyn:JCCalibrationActivity`` (default) or
        ``dyn:ZACalibrationActivity``.

        Parameters
        ----------
        data : dict[str, Any]
            Activity fields:

            - ``activity_id`` : str — local name (e.g. ``"JCCalib_A356_seed42"``).
            - ``method`` : str — typically ``"PINN"``.
            - ``seed`` : int.
            - ``model`` : ConstitutiveModel, optional — the resolved model
              (defaults to Johnson-Cook).  Drives the activity RDF class and
              the model-typed bounds link (``dyn:usedJCBounds`` /
              ``dyn:usedZABounds``).
            - ``material_uri`` : str — full or prefixed URI.
            - ``test_uris`` : list[str] — tests this activity rests on.
            - ``used_files`` : dict[str, str], optional — the processed
              CSV of each of those tests -> its checksum as read
              (``CalibrationDataset.used_files``).
            - ``analyses`` : dict[str, str], optional — each of those
              tests -> the analysis that made its file
              (``CalibrationDataset.used_analyses``).
            - ``card_uri`` : str — generated parameter card URI.
            - ``bounds_uri`` : str — bounds individual URI.
            - ``bounds_digests`` : dict[str, str], optional — that card ->
              the checksum of its values as the run read them
              (:meth:`ParameterBounds.used`).
            - ``config`` : dict — calibration config (thresholds + weighting).
            - ``training_config`` : TrainingConfig — full hyperparameter
              dataclass (serialised via the ontology-driven schema
              built by :meth:`CalibrationTTLWriter._load_hyperparameter_schema`).
            - ``analysis_files`` : list[dict] — ``{uri, label, path, vis_type}``.
            - ``timestamp`` : str (ISO 8601) — ``prov:startedAtTime``.
            - ``end_timestamp`` : str (optional) — ``prov:endedAtTime``.

        Returns
        -------
        pathlib.Path
            The same ``path`` argument.
        """
        ns = self._ns
        DYN, PROV = ns.DYN, ns.PROV

        g = Graph()
        ns.setup_graph_namespaces(g)

        # Resolved constitutive model drives the activity RDF class
        # (dyn:JCCalibrationActivity / dyn:ZACalibrationActivity) and the
        # model-typed bounds link, mirroring write_parameter_card.
        model: ConstitutiveModel = data.get("model") or JOHNSON_COOK

        activity_uri = DYN[data["activity_id"]]

        # Type — dyn:JCCalibrationActivity / dyn:ZACalibrationActivity.
        g.add((activity_uri, RDF.type, self._uri(model.activity_class)))
        g.add((activity_uri, RDF.type, OWL.NamedIndividual))

        # Core properties — dyn:hasMethod takes a dyn:CalibrationMethod
        # individual URI (sh:class constraint on the shape), not a
        # string literal.  The writer dispatches on the method *label*
        # (``"PINN"`` / ``"SimplifiedFit"``) which doubles as the
        # local name of the corresponding ``dyn:CalibrationMethod``
        # individual (``dyn:PINN`` / ``dyn:SimplifiedFit``) defined
        # in ``class_individuals/jc_calibration_individuals.ttl``.
        method = data.get("method", "PINN")
        g.add((activity_uri, DYN.hasMethod, DYN[method]))
        # ``dyn:hasSeed`` is intentionally NOT emitted on the activity.
        # The seed lives on the PINNHyperparameterConfig BNode (where
        # it's reproducibility-load-bearing — re-running the trainer
        # consumes it from there) and on the JCParameterCard (where
        # it's informational, marking which seed produced this card).
        # Repeating it on the activity was redundant — the activity's
        # role is provenance (used tests, generated card, started/ended
        # at), not config storage.

        # PROV-O timestamps (SHACL requires prov:startedAtTime)
        ts = data.get("timestamp", datetime.now().isoformat())
        g.add((activity_uri, PROV.startedAtTime,
               Literal(ts, datatype=XSD.dateTime)))
        if "end_timestamp" in data:
            g.add((activity_uri, PROV.endedAtTime,
                   Literal(data["end_timestamp"], datatype=XSD.dateTime)))

        # PROV-O: informed by the tests and their analyses, used the files
        write_run_inputs(
            g, activity_uri,
            tests=[self._uri(uri) for uri in data.get("test_uris", [])],
            files=data.get("used_files"),
            analyses=(data.get("analyses") or {}).values(),
        )

        # PROV-O: generated card
        if "card_uri" in data:
            g.add((activity_uri, PROV.generated, self._uri(data["card_uri"])))

        # PROV-O: wasInformedBy — populated by the wizard's launcher
        # Continue Training action so the warm-start activity links to
        # the parent run's activity (the "this session continues that
        # session" provenance).  Stays absent for fresh starts and Fork
        # (Fork uses prov:wasDerivedFrom on the card instead).
        parent_activity_uri = data.get("parent_activity_uri")
        if parent_activity_uri:
            g.add((activity_uri, PROV.wasInformedBy, self._uri(parent_activity_uri)))

        # Bounds — model-typed link (dyn:usedJCBounds / dyn:usedZABounds).
        self._write_bounds_links(
            g, activity_uri, model, [data.get("bounds_uri")], data.get("bounds_digests"),
        )

        # CalibrationConfig as BNode
        cfg = data.get("config", {})
        if cfg:
            self._write_calibration_config(g, activity_uri, cfg)
        self._write_scored_files(g, activity_uri, data.get("validation_files"))

        # HyperparameterConfig BNode (full training reproducibility).
        # Dispatch by ``data["method"]`` so PINN runs serialise a
        # ``dyn:PINNHyperparameterConfig`` BNode and SimplifiedFit runs
        # serialise a ``dyn:SimplifiedFitHyperparameterConfig`` BNode —
        # see :meth:`_write_hyperparameter_config` for the schema lookup.
        training_config = data.get("training_config")
        if training_config is not None:
            method = data.get("method", "PINN")
            self._write_hyperparameter_config(
                g, activity_uri, training_config, method,
            )

        # Analysis files (shared helper — same shape for ensemble path)
        self._write_analysis_files(g, activity_uri, data.get("analysis_files", []))

        # Canonical metadata stamps + operator (shared with ensemble writer).
        self._write_entity_metadata(g, activity_uri, data, is_activity=True)

        g.serialize(destination=str(path), format="turtle")
        logger.info("Wrote calibration activity TTL: %s", path)
        return path

    def write_parameter_card(
        self,
        data: dict[str, Any],
        path: Path,
    ) -> Path:
        """Write a :class:`dyn:JCParameterCard` TTL file.

        Parameters
        ----------
        data : dict[str, Any]
            Card fields:

            - ``card_id`` : str.
            - ``material_uri`` : str.
            - ``activity_uri`` : str — back-link to the generating activity.
            - ``seed`` : int.
            - ``is_active`` : bool — ``dyn:isActive`` flag.
            - ``model`` : ConstitutiveModel, optional — the resolved model
              (defaults to Johnson-Cook).  Drives the card RDF class
              (``dyn:JCParameterCard`` / ``dyn:ZAParameterCard``) and the
              per-parameter predicate/quantity-kind/unit map.
            - ``jc_params`` : ``dict[str, float]`` — fitted values keyed by
              ``model.param_names`` (JC ``{A, B, n, C, m}``; ZA ``{C1, …}``).
            - ``standard_errors`` : ``dict[str, float]`` — Hessian SE per param.
            - ``edot_ref`` : float, optional — JC reference strain
              rate (/s); emitted as a ``dyn:hasReferenceStrainRate``
              QV BNode so the C value travels with its convention.
            - ``applicability`` : list[dict] — bounds QV with
              ``{quantity_kind, lower, upper, unit}``.
            - ``dqv_metrics`` : list[dict] — ``{metric_uri, value}``.
            - ``validation_summary`` : dict, optional — the assessor's
              summary of the run's validation tests; its fit-quality
              values are stated ``dqv:computedOn`` the run's
              ``dyn:ValidationSet`` (:meth:`_write_validation_measurements`).
            - ``surface_profile_uri`` : str, optional — prefixed URI of
              the ``dyn:SurfacePhysicalityProfile`` individual whose
              thresholds produced the surface-gate measurements;
              emitted as ``dyn:usedSurfaceProfile``.  Empty/absent on
              fit cards and gate-unknown runs.
            - ``identifiability_flag_m`` : str.
            - ``parent_card_uri`` : str, optional — the card a Fork or a
              Continue Training started from (``prov:wasDerivedFrom``).
            - ``parent_card_digest`` : str, optional — the checksum of its
              values when it was read (``prov:qualifiedDerivation``).

        The card's own checksum (of its values) is stamped last.

        Returns
        -------
        pathlib.Path
            The same ``path`` argument.
        """
        ns = self._ns
        DYN, PROV = ns.DYN, ns.PROV

        g = Graph()
        ns.setup_graph_namespaces(g)

        # Resolved constitutive model (Johnson-Cook by default) drives the
        # card RDF class + the per-parameter predicate/unit map, so a ZA
        # calibration serialises a dyn:ZAParameterCard with ZA predicates.
        model: ConstitutiveModel = data.get("model") or JOHNSON_COOK

        card_uri = DYN[data["card_id"]]

        # Type — dyn:JCParameterCard / dyn:ZAParameterCard per the model.
        g.add((card_uri, RDF.type, self._uri(model.card_class)))
        g.add((card_uri, RDF.type, OWL.NamedIndividual))

        # Material link
        g.add((card_uri, DYN.forMaterial, self._uri(data["material_uri"])))

        # Seed
        g.add((card_uri, DYN.hasSeed,
               Literal(data.get("seed", 42), datatype=XSD.integer)))

        # isActive
        g.add((card_uri, DYN.isActive,
               Literal(data.get("is_active", True), datatype=XSD.boolean)))

        # PROV-O: wasGeneratedBy link back to activity
        if "activity_uri" in data:
            g.add((card_uri, PROV.wasGeneratedBy, self._uri(data["activity_uri"])))

        # PROV-O: wasDerivedFrom — populated by the wizard's launcher
        # Fork and Continue Training actions so the new card links back
        # to the parent run's card, with the checksum of its values then.
        # Stays absent for fresh starts.
        parent_card_uri = data.get("parent_card_uri")
        if parent_card_uri:
            write_derivation(g, card_uri, str(self._uri(parent_card_uri)),
                             data.get("parent_card_digest"))

        # Fitted parameters as QuantityValue BNodes with uncertainty, keyed
        # by the resolved model's writer-side param_map.  Each QV also carries
        # its per-parameter identifiability flag (dyn:hasIdentifiabilityFlag).
        jc_params = data.get("jc_params", {})
        se = data.get("standard_errors", {})
        flags = data.get("identifiability_flags", {}) or {}
        for param_name, (ont_prop, qk, unit) in model.param_map.items():
            if param_name in jc_params:
                bnode = self._jc_param_qv(
                    g, jc_params[param_name], unit, qk, se.get(param_name),
                    role=DETERMINED,
                )
                flag = flags.get(param_name)
                if flag:
                    g.add((bnode, DYN.hasIdentifiabilityFlag,
                           Literal(flag, datatype=XSD.string)))
                g.add((card_uri, DYN[ont_prop], bnode))

        # Reference strain rate — the convention C is expressed against
        self._write_reference_strain_rate(g, card_uri, data)

        # Applicability conditions (bounds QV)
        for cond in data.get("applicability", []):
            self._write_applicability_condition(g, card_uri, cond)

        # DQV quality measurements, then the same over the validation set
        for m in data.get("dqv_metrics", []):
            self._write_dqv_measurement(g, card_uri, m)
        self._write_validation_measurements(g, card_uri, data)

        # The Surface Physicality profile whose thresholds produced the
        # dyn:SurfaceGateMetric verdict above.  A gate value of 1.0 is
        # only interpretable together with its profile — the same
        # surface can pass one model's profile and fail another's.
        # Absent on fit cards (no surface gate) and on runs whose gate
        # could not evaluate.
        if data.get("surface_profile_uri"):
            g.add((card_uri, DYN.usedSurfaceProfile,
                   self._uri(data["surface_profile_uri"])))

        # Identifiability flag for the JC thermal-softening exponent.
        # Johnson-Cook family ONLY: dyn:hasIdentifiabilityFlag_M declares
        # rdfs:domain dyn:JCParameterCard and its comment scopes it to the
        # JC thermal exponent.  Emitting it unconditionally stamped a
        # JC-domain claim on every dyn:ZAParameterCard -- and since ZA-BCC
        # has no "m" at all, the value was the fabricated "unidentifiable"
        # default rather than a measured verdict.  ZA-FCC does carry an
        # "m", but it is the STRAIN exponent, so reusing this predicate
        # would assert the wrong quantity.  Per-parameter identifiability
        # travels on each QV BNode via dyn:hasIdentifiabilityFlag above,
        # which is model-agnostic and covers ZA properly.
        flag_m = data.get("identifiability_flag_m")
        if flag_m and model.family == "johnson_cook":
            g.add((card_uri, DYN.hasIdentifiabilityFlag_M,
                   Literal(flag_m, datatype=XSD.string)))

        # Which estimator produced the standardUncertainty values above.
        # A bare standard error is uninterpretable without this: the
        # analytic Jacobian form and the cluster bootstrap disagree by
        # 15-59x on the SS316 campaign, so a reader who assumes the
        # wrong one misreads the error bar by an order of magnitude.
        if data.get("uncertainty_source"):
            g.add((card_uri, DYN.hasUncertaintySource,
                   Literal(data["uncertainty_source"], datatype=XSD.string)))

        # MAT_224 typed links — one per emitted load-curve file.  Each
        # entry materialises a ``dyn:MAT224Table`` individual carrying
        # path + format triples, linked back to the card via
        # ``dyn:hasMAT224Table``.  Skipped when the caller didn't emit
        # MAT_224 (no forward predictions cached on Page 10).
        self._write_mat224_tables(g, card_uri, data.get("mat224_tables", []))

        # Canonical metadata stamps (shared with ensemble writer).
        self._write_entity_metadata(g, card_uri, data)
        stamp_card_digest(g, card_uri)

        g.serialize(destination=str(path), format="turtle")
        logger.info("Wrote parameter card TTL: %s", path)
        return path

    def _write_mat224_tables(
        self,
        graph: Graph,
        card_uri: URIRef,
        mat224_tables: list[dict[str, str]],
    ) -> None:
        """Attach ``dyn:MAT224Table`` individuals to a parameter card URI.

        Mirrors :meth:`_write_analysis_files`'s structure for
        :class:`dyn:AnalysisFile` — same path / format / label triple
        pattern — but uses the typed ``dyn:MAT224Table`` class +
        ``dyn:hasMAT224Table`` predicate so downstream LS-DYNA
        tooling can find the load curves by SPARQL on a single typed
        edge instead of regex-matching :meth:`_write_analysis_files`'s
        generic file list.

        Parameters
        ----------
        graph : rdflib.Graph
            Graph to mutate.
        card_uri : URIRef
            Parent :class:`dyn:JCParameterCard` URI.
        mat224_tables : list[dict[str, str]]
            One dict per emitted file with keys ``uri`` (local name;
            required), ``label`` (optional ``rdfs:label@en``), and
            ``path`` (optional ``dyn:hasFilePath``).  Format is
            auto-derived from the path extension via
            :attr:`_FORMAT_BY_EXT`; the property is required by
            :class:`dyn:AnalysisFileShape` (MAT224Table inherits the
            same minCount constraint).
        """
        DYN = self._ns.DYN
        for entry in mat224_tables:
            mat_uri = DYN[entry["uri"]]
            graph.add((card_uri, DYN.hasMAT224Table, mat_uri))
            graph.add((mat_uri, RDF.type, DYN.MAT224Table))
            graph.add((mat_uri, RDF.type, OWL.NamedIndividual))

            label = entry.get("label")
            if label:
                graph.add((mat_uri, RDFS.label, Literal(label, lang="en")))

            path_str = entry.get("path")
            if path_str:
                graph.add((mat_uri, DYN.hasFilePath,
                           Literal(path_str, datatype=XSD.string)))
                from pathlib import PurePosixPath
                ext = PurePosixPath(path_str.replace("\\", "/")).suffix.lower()
            else:
                ext = ""

            fmt = entry.get("format") or self._FORMAT_BY_EXT.get(ext, "unknown")
            graph.add((mat_uri, DYN.hasFileFormat,
                       Literal(fmt, datatype=XSD.string)))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _uri(self, uri_str: str) -> URIRef:
        """Resolve a ``dyn:Foo`` / full-URI / bare-name string to URIRef.

        Delegates to
        :meth:`NamespaceManager.resolve_prefixed_uri` for prefixed
        and full-URI cases; bare names (no scheme, no prefix) fall
        back to ``self._ns.DYN[uri_str]`` to preserve the legacy
        default-namespace convention.
        """
        if ":" in uri_str or uri_str.startswith("http"):
            return self._ns.resolve_prefixed_uri(uri_str)
        return self._ns.DYN[uri_str]

    def _jc_param_qv(
        self,
        graph: Graph,
        value: float,
        unit_uri: str | URIRef,
        quantity_kind_uri: str | URIRef | None,
        uncertainty: float | None,
        *,
        role: str,
    ) -> BNode:
        """Build a JC-parameter ``qudt:QuantityValue`` BNode.

        Thin wrapper around
        :func:`dynamat.gui.parsers.rdf_core.create_quantity_value`
        that filters NaN uncertainties (which would otherwise
        serialise as a ``"NaN"`` literal).  The writer passes no
        property, so the value role is given here: ``"Determined"`` for
        a fitted parameter, ``"Specified"`` for the reference strain
        rate the run was set to.
        """
        value_dict: dict[str, Any] = {
            "value": float(value),
            "unit": str(unit_uri),
            "role": role,
        }
        if quantity_kind_uri is not None:
            value_dict["quantity_kind"] = str(quantity_kind_uri)
        if uncertainty is not None and not (
            isinstance(uncertainty, float) and math.isnan(uncertainty)
        ):
            value_dict["uncertainty"] = float(uncertainty)
        return create_quantity_value(graph, value_dict, ns_manager=self._ns)

    def _write_reference_strain_rate(
        self,
        graph: Graph,
        card_uri: URIRef,
        data: dict[str, Any],
    ) -> None:
        """Attach a ``dyn:hasReferenceStrainRate`` QV BNode when present.

        The JC C parameter is only meaningful relative to its reference
        strain rate, so every parameter card records the ``edot_ref``
        the run trained against (mirroring the bounds card's
        declaration).  Shared by :meth:`write_parameter_card` and
        :meth:`EnsembleTTLWriter.write_ensemble_parameter_card`.
        Skipped silently when the payload carries no ``edot_ref`` key
        (legacy callers / partial test payloads).
        """
        edot_ref = data.get("edot_ref")
        if edot_ref is None:
            return
        bnode = self._jc_param_qv(
            graph, float(edot_ref), "unit:PER-SEC", "qkdv:StrainRate", None,
            role=SPECIFIED,
        )
        graph.add((card_uri, self._ns.DYN.hasReferenceStrainRate, bnode))

    def _write_scored_files(
        self, graph: Graph, activity_uri: URIRef, scored_files: Mapping[str, str] | None,
    ) -> None:
        """Link the files the card was scored on from the run's validation set (H34).

        *scored_files* maps each validation test's processed-file node to
        its checksum as read (``CalibrationDataset.validation_files``).
        Nothing is written when the config wrote no validation set.
        """
        set_uri = URIRef(validation_set_uri(str(activity_uri)))
        if scored_files and (set_uri, RDF.type, self._ns.DYN.ValidationSet) in graph:
            write_scored_files(graph, set_uri, scored_files)

    def _write_calibration_config(
        self,
        graph: Graph,
        activity_uri: URIRef,
        cfg: dict[str, Any],
    ) -> None:
        """Attach a :class:`dyn:CalibrationConfig` BNode to the activity.

        Emits the quality measurement / assessment criteria sub-dicts,
        the specimen-batch filter, the manual test-exclusion list and the
        validation set (each when present), plus the per-property triples for any keys
        in ``cfg`` that match a full ``dyn:`` URI in
        :attr:`_CFG_PROPERTY_TYPES`.
        Form-data values keyed by full URI flow through the typed
        emission path — this is how the wizard's Page 9
        ``dyn:hasForwardEvalPoints`` (Compute time) lands in the
        TTL so re-export can reproduce the MAT_224 row count.

        Datawindow properties (``hasMinStressThreshold`` /
        ``hasMinStrainThreshold`` / ``hasStressDropFraction``) flow
        through :attr:`_CFG_PROPERTY_TYPES` since they round-trip
        through the DQV Setup page's auto-built CalibrationConfig
        form on ``state.calibration_config_form_data`` — the Dataset
        Exploration page (Page 2) reads the same dict to thread the
        thresholds into :class:`DataLoaderWorker`, so the TTL value
        and the loader's actual effective window stay in sync.
        """
        DYN = self._ns.DYN

        config_bnode = BNode()
        graph.add((activity_uri, DYN.hasCalibrationConfig, config_bnode))
        graph.add((config_bnode, RDF.type, DYN.CalibrationConfig))

        # Measurement criteria: {metric_uri: (op, threshold)}
        for metric_uri, (op, threshold) in cfg.get("quality_measurement_criteria", {}).items():
            crit_bnode = BNode()
            graph.add((config_bnode, DYN.hasMeasurementCriterion, crit_bnode))
            graph.add((crit_bnode, DYN.hasMetric, self._uri(metric_uri)))
            graph.add((crit_bnode, DYN.hasOperator,
                       Literal(op, datatype=XSD.string)))
            graph.add((crit_bnode, DYN.hasThreshold,
                       Literal(float(threshold), datatype=XSD.double)))

        # Specimen-batch filter: [batch_uri, ...].  One triple per batch;
        # an empty / absent list writes nothing, which reads back as
        # "every batch for the material" — the loader's own default.
        for batch_uri in cfg.get("batch_uris") or ():
            graph.add((config_bnode, DYN.hasSpecimenBatchFilter, self._uri(batch_uri)))

        # Manually excluded tests: [test_uri, ...].  Gate-passing tests
        # the operator unchecked on Page 2.  Absent = none dropped.
        # Recorded separately from the batch filter because it narrows
        # the discovered set rather than the discovery query — replaying
        # the gates alone would re-admit every one of these.
        for test_uri in cfg.get("excluded_test_uris") or ():
            graph.add((config_bnode, DYN.hasExcludedTest, self._uri(test_uri)))

        # Validation set: [test_uri, ...].  Gate-passing tests held out of
        # training to score the card on.  A named node of this file,
        # <run>_ValidationSet, so the card's measurements on it can name
        # it (dqv:computedOn).  Absent = none held out.
        held_out = cfg.get("validation_test_uris") or ()
        if held_out:
            set_uri = URIRef(validation_set_uri(str(activity_uri)))
            graph.add((config_bnode, DYN.hasValidationSet, set_uri))
            graph.add((set_uri, RDF.type, OWL.NamedIndividual))
            graph.add((set_uri, RDF.type, DYN.ValidationSet))
            for test_uri in held_out:
                graph.add((set_uri, self._ns.PROV.hadMember, self._uri(test_uri)))

        # Per-property typed literals from the form-data dict.  The
        # dict is keyed by full URI; only entries listed in
        # _CFG_PROPERTY_TYPES are emitted so an unrecognised key
        # (caller mistake, future schema addition) is dropped with a
        # debug log rather than silently flying through with a bad
        # datatype.
        for cfg_key, cfg_value in cfg.items():
            if not isinstance(cfg_key, str) or not cfg_key.startswith(str(DYN)):
                continue
            datatype = self._CFG_PROPERTY_TYPES.get(cfg_key)
            if datatype is None:
                logger.debug(
                    "CalibrationConfig form-data key %r has no datatype "
                    "in _CFG_PROPERTY_TYPES; skipping emission.",
                    cfg_key,
                )
                continue
            graph.add((
                config_bnode,
                self._uri(cfg_key),
                Literal(cfg_value, datatype=datatype),
            ))

    def _write_hyperparameter_config(
        self,
        graph: Graph,
        activity_uri: URIRef,
        training_config: Any,
        method: str = "PINN",
    ) -> None:
        """Attach a method-specific hyperparameter-config BNode to the activity.

        Dispatches on ``method`` to pick the right
        :class:`dyn:*HyperparameterConfig` subclass + ontology schema:

        - ``"PINN"`` → :class:`dyn:PINNHyperparameterConfig` driven by
          ``_SCHEMA_SPECS["PINN"]`` (41 properties; 40 domain-bound +
          the ``hasSeed`` addendum).
        - ``"SimplifiedFit"`` → :class:`dyn:SimplifiedFitHyperparameterConfig`
          driven by ``_SCHEMA_SPECS["SimplifiedFit"]`` (5 properties).

        For each schema row, reads the dataclass field via ``getattr``
        and writes a typed literal using the ontology's ``rdfs:range``
        as the datatype.  Coercion is the natural Python type implied
        by the range (:data:`_XSD_DEFAULT_PY`) unless a
        :data:`_CONVERTER_OVERRIDES` entry replaces it.  Fields with
        ``None`` values are skipped (the ``getattr(..., None)``
        fallback lets callers pass partial configs without raising) —
        except ``hasCouplingDims``, whose ``None`` is an authored
        value (pure separable) serialized as the ``"none"`` sentinel.
        """
        spec = _SCHEMA_SPECS.get(method)
        if spec is None:
            logger.warning(
                "No hyperparameter schema registered for method %r — "
                "skipping HyperparameterConfig BNode emission.", method,
            )
            return

        DYN = self._ns.DYN
        hp_bnode = BNode()
        graph.add((activity_uri, DYN.hasHyperparameterConfig, hp_bnode))
        graph.add((hp_bnode, RDF.type, DYN[spec.class_local_name]))

        for prop_local, field_name, range_uri in self._load_hyperparameter_schema(spec):
            value = getattr(training_config, field_name, None)
            if value is None and prop_local != "hasCouplingDims":
                # None normally means "field absent" (partial configs).
                # coupling_dims is the one field where None is an
                # *authored* value (pure separable); it must serialize
                # (as the "none" sentinel) or Fork/Continue silently
                # restores the (16, 16) default.
                continue
            # Enumerated-choice properties (range is a class outside the
            # XSD namespace, e.g. dyn:ActivationFunction) — the
            # dataclass holds the torch-name string ("silu", "sgd"); we
            # look up the matching individual URI via dyn:hasTorchName
            # and emit a URI ref so the activity graph carries
            # ``prov:used dyn:Activation_SiLU`` rather than an opaque
            # literal.
            if range_uri not in _XSD_DEFAULT_PY:
                ind_uri = self._resolve_choice_individual(
                    range_uri, str(value),
                )
                if ind_uri is None:
                    logger.warning(
                        "No individual of class %s with dyn:hasTorchName=%r; "
                        "skipping %s on the hyperparameter BNode.",
                        range_uri, value, prop_local,
                    )
                    continue
                graph.add((hp_bnode, DYN[prop_local], ind_uri))
                continue
            converter = _CONVERTER_OVERRIDES.get(prop_local) \
                        or _XSD_DEFAULT_PY.get(range_uri)
            if converter is None:
                logger.warning(
                    "No converter for ontology property %s (range %s); skipping",
                    prop_local, range_uri,
                )
                continue
            graph.add((hp_bnode, DYN[prop_local],
                       Literal(converter(value), datatype=range_uri)))

        self._drop_rule_hidden_fields(graph, hp_bnode, DYN[spec.class_local_name])

    def _drop_rule_hidden_fields(
        self,
        graph: Graph,
        node: BNode,
        class_uri: URIRef,
    ) -> None:
        """Remove the fields the ``gui:`` form rules hide for this record.

        The config is written from the dataclass, which holds every field
        whatever the rules say.  A single-seed PINN run still carries a
        campaign size, a Discard flag and a Phase-1 stop flag, all of
        which ``gui:calibration_c001`` / ``c002`` hide while the campaign
        toggle is off.  The form never saves a hidden field, and the save
        gate's rule-conformance check (:mod:`dynamat.ontology.rule_conformance`)
        reports a stored one as a violation, so every single-seed export
        was refused.  This evaluates the same rules on the values just
        written, through the same :func:`record_values` reading the gate
        uses, and drops what they hide, so the writer and the gate agree
        by construction and no field list is kept here.

        A rule that cannot be evaluated leaves the record as written: the
        gate then reports the failure, which is better than a writer that
        silently drops fields.
        """
        from dynamat.ontology.rules.rule_evaluator import (  # lazy: form metadata
            RuleEvaluator, record_values,
        )

        try:
            if self._rule_evaluator is None:
                self._rule_evaluator = RuleEvaluator(self.om)
            outcome = self._rule_evaluator.evaluate(
                str(class_uri), record_values(graph, node),
            )
        except Exception:  # noqa: BLE001 — the gate reports it instead
            logger.warning(
                "Form rules for %s could not be evaluated; the "
                "hyperparameter config is written with every field.",
                class_uri, exc_info=True,
            )
            return
        for prop in set(graph.predicates(node)):
            if outcome.is_hidden(str(prop)):
                graph.remove((node, prop, None))

    def _resolve_choice_individual(
        self,
        range_class_uri: URIRef,
        torch_name: str,
    ) -> URIRef | None:
        """Find the individual of class ``range_class_uri`` whose
        ``dyn:hasTorchName`` literal matches ``torch_name``.

        Used by :meth:`_write_hyperparameter_config` to translate the
        ``TrainingConfig`` dataclass's string fields (``"silu"`` etc.)
        back into URI references on emission — keeping the ontology
        as the single source of truth for the URI ↔ torch-name
        mapping.

        Returns
        -------
        URIRef or None
            The matching individual URI, or ``None`` when no
            individual satisfies the query.  Callers should warn +
            skip rather than raise to keep TTL emission robust
            against a future torch-name addition without an ontology
            update.
        """
        bindings: dict = {}
        cls_ref = bind_uri(bindings, range_class_uri)
        name_ref = bind_literal(bindings, torch_name)
        q = f"""
        SELECT ?ind WHERE {{
            ?ind a {cls_ref} ;
                 <{self._ns.DYN.hasTorchName}> ?name .
            FILTER (STR(?name) = STR({name_ref}))
        }} LIMIT 1
        """
        rows = self.om.sparql_executor.execute_query(q, bindings=finalize(bindings))
        for row in rows:
            return URIRef(str(row["ind"]))
        return None

    def _load_hyperparameter_schema(
        self,
        spec: "_HyperparameterSchemaSpec",
    ) -> list[tuple[str, str, URIRef]]:
        """Resolve a method-specific hyperparameter schema from the ontology.

        SPARQL-queries every property with
        ``rdfs:domain <spec.class_uri>`` carrying a ``gui:hasFieldName``
        annotation, then appends the spec's ``domain_free_fields``
        (e.g. ``hasSeed`` for PINN, which is reused across two classes
        and thus can't carry a single ``rdfs:domain``).  Result cached
        on the writer instance keyed by class local name so each
        ``write_activity`` call costs at most one SPARQL execution per
        method.

        Parameters
        ----------
        spec : _HyperparameterSchemaSpec
            Carries the class local name + the list of domain-free
            property local names to include alongside the domain-bound
            query results.

        Returns
        -------
        list of (str, str, URIRef)
            Tuples of ``(ontology_property_local_name,
            dataclass_field_name, xsd_range_uri)`` sorted by property
            local name for deterministic TTL output.
        """
        cache_key = spec.class_local_name
        cached = self._schema_cache.get(cache_key)
        if cached is not None:
            return cached

        # SPARQL Bindings (local):
        #   - spec.class_local_name → resolved to a full dyn: URI via
        #     self._ns.DYN[...] and bound as URIRef in rdfs:domain
        #     object position.  Direct-graph call uses prepareQuery +
        #     initBindings since this bypasses SPARQLExecutor.
        bindings: dict = {}
        class_ref = bind_uri(bindings, self._ns.DYN[spec.class_local_name])

        q = f"""
        PREFIX gui: <https://dynamat.utep.edu/ontology/gui#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?prop ?field ?range WHERE {{
            ?prop rdfs:domain {class_ref} ;
                  gui:hasFieldName ?field ;
                  rdfs:range ?range .
        }}
        """
        rows: list[tuple[str, str, URIRef]] = []
        for prop_uri, field_lit, range_uri in self.om.graph.query(
            prepareQuery(q), initBindings=finalize(bindings)
        ):
            local = self._ns.extract_local_name(str(prop_uri))
            rows.append((local, str(field_lit), URIRef(str(range_uri))))

        # Domain-free addenda (e.g. hasSeed for PINN — reused on
        # JCParameterCard + JCCalibrationActivity, so it can't carry a
        # single rdfs:domain without overloading the semantics).
        DYN = self._ns.DYN
        GUI = self._ns.GUI
        for prop_local in spec.domain_free_fields:
            prop = DYN[prop_local]
            field = self.om.graph.value(prop, GUI.hasFieldName)
            rng = self.om.graph.value(prop, RDFS.range)
            if field is None or rng is None:
                logger.warning(
                    "Domain-free field %s missing gui:hasFieldName "
                    "or rdfs:range — skipping", prop_local,
                )
                continue
            rows.append((prop_local, str(field), URIRef(str(rng))))

        rows.sort(key=lambda r: r[0])
        self._schema_cache[cache_key] = rows
        return rows

    def _write_bounds_links(
        self,
        graph: Graph,
        activity_uri: URIRef,
        model: "ConstitutiveModel",
        bounds_uris: Iterable[str | None],
        digests: Mapping[str, str] | None = None,
    ) -> None:
        """Link *activity_uri* to each bounds card its parameters were searched in.

        The predicate is the model's (``dyn:usedJCBounds`` /
        ``dyn:usedZABounds``).  An empty entry (a run without a dataset)
        writes nothing.  Single runs have one card; an ensemble merged
        over members with different cards has several.  A card in
        *digests* (card URI -> the checksum of its values as read) also
        gets a ``prov:qualifiedUsage`` with that checksum.
        """
        digests = {str(self._uri(uri)): digest for uri, digest in (digests or {}).items()}
        for uri in bounds_uris:
            if uri:
                card = self._uri(uri)
                graph.add((activity_uri, self._uri(model.bounds_link_prop), card))
                if str(card) in digests:
                    write_used_values(graph, activity_uri, {str(card): digests[str(card)]})

    def _write_applicability_condition(
        self,
        graph: Graph,
        card_uri: URIRef,
        cond: dict[str, str | float],
    ) -> None:
        """Write one applicability corridor through the shared corridor writer.

        Maps the calibration payload's ``lower`` / ``upper`` keys onto
        the ``lower_bound`` / ``upper_bound`` contract of
        :func:`dynamat.gui.parsers.rdf_core.create_bounds_quantity_value`
        (the same writer the bounds widget and the bounds-derivation
        card use) and links the returned BNode to *card_uri* with the
        property the condition names, which says what the range is of.
        The node is typed ``dyn:BoundsQuantityValue``, the property's
        range, and never ``qudt:QuantityValue``.

        Parameters
        ----------
        graph : rdflib.Graph
            Graph receiving the triples.
        card_uri : rdflib.URIRef
            Parameter card the condition is attached to.
        cond : dict
            ``'property'``, ``'lower'`` and ``'upper'`` (required,
            ``lower < upper``); optional ``'quantity_kind'`` and
            ``'unit'``.  URIs are prefixed.
            :func:`~dynamat.models.calibration.io.applicability.applicability_conditions`
            supplies all five.

        Raises
        ------
        KeyError
            If ``'property'``, ``'lower'`` or ``'upper'`` is missing.
        ValueError
            If ``lower >= upper`` (raised by the shared writer);
            ``dyn:BoundsQuantityValueShape`` would reject the corridor
            on export anyway, so the write fails first.
        """
        property_uri = self._uri(cond["property"])
        value_dict: dict[str, Any] = {
            "lower_bound": cond["lower"],
            "upper_bound": cond["upper"],
            # The span of the data the run was calibrated on.
            "role": DETERMINED,
        }
        if "quantity_kind" in cond:
            value_dict["quantity_kind"] = cond["quantity_kind"]
        if "unit" in cond:
            value_dict["unit"] = cond["unit"]
        bnode = create_bounds_quantity_value(
            graph, value_dict,
            property_uri=str(property_uri),
            ns_manager=self._ns,
        )
        graph.add((card_uri, property_uri, bnode))

    def _write_dqv_measurement(
        self,
        graph: Graph,
        card_uri: URIRef,
        m: dict[str, str | float],
    ) -> None:
        """Write a single DQV ``hasQualityMeasurement`` BNode.

        A validation measurement (``computed_on`` set, see
        :func:`~.quality_metrics.validation_measurements`) also names the
        tests it was computed on, as ``dqv:computedOn``.
        """
        DQV = self._ns.DQV
        meas_bnode = BNode()
        graph.add((card_uri, DQV.hasQualityMeasurement, meas_bnode))
        graph.add((meas_bnode, DQV.isMeasurementOf, self._uri(m["metric_uri"])))
        graph.add((meas_bnode, DQV.value,
                   Literal(float(m["value"]), datatype=XSD.double)))
        if m.get("computed_on"):
            graph.add((meas_bnode, DQV.computedOn, self._uri(m["computed_on"])))

    def _write_validation_measurements(
        self,
        graph: Graph,
        card_uri: URIRef,
        data: Mapping[str, Any],
    ) -> None:
        """Write the card's fit-quality values over its run's validation set.

        ``data["validation_summary"]`` is the assessor's summary of the
        tests the run held out; each value is ``dqv:computedOn`` the set
        the run's activity names: :func:`~.run_names.validation_set_uri`
        of ``data["activity_uri"]``, the node
        :meth:`_write_calibration_config` writes.  Nothing when the run
        held nothing out or the card names no activity.
        """
        activity = data.get("activity_uri")
        if not activity:
            return
        for m in validation_measurements(
            data.get("validation_summary"), validation_set_uri(str(activity)),
        ):
            self._write_dqv_measurement(graph, card_uri, m)

    #: File-extension → ``dyn:hasFileFormat`` literal mapping.  The
    #: ``dyn:AnalysisFileShape`` requires exactly one ``xsd:string``
    #: format per :class:`dyn:AnalysisFile`; the SHACL doesn't enum
    #: the allowed values so we use a free-text token matching the
    #: convention in the SHPB fixture TTLs ("csv", "parquet").
    _FORMAT_BY_EXT: dict[str, str] = {
        ".ttl":     "turtle",
        ".json":    "json",
        ".csv":     "csv",
        ".parquet": "parquet",
        ".pt":      "pytorch",
        ".npz":     "npz",
        ".png":     "png",
        ".jpg":     "jpg",
        ".jpeg":    "jpeg",
        ".pdf":     "pdf",
    }

    #: vis_type tag → ``gui:VisualizationType_*`` individual local
    #: name.  Tags are normalised to lower-case before lookup.
    #: Unknown tags fall back to ``Binary`` (the safest "show
    #: metadata only" individual).  The five canonical individuals
    #: live in ``class_individuals/data_series_individuals.ttl``.
    _VIS_TYPE_BY_TAG: dict[str, str] = {
        "curve":    "VisualizationType_Curve",
        "table":    "VisualizationType_Table",
        "log":      "VisualizationType_Log",
        "binary":   "VisualizationType_Binary",
        "json":     "VisualizationType_JSON",
    }

    #: Extension → default vis_type when the caller doesn't supply
    #: one.  TTL and JSON both render best as the JSON tree viewer;
    #: CSV is tabular; checkpoints / parquet are binary.  Anything
    #: not listed falls through to ``Binary``.
    _DEFAULT_VIS_BY_EXT: dict[str, str] = {
        ".ttl":     "json",
        ".json":    "json",
        ".csv":     "table",
        ".parquet": "binary",
        ".pt":      "binary",
        ".npz":     "binary",
    }

    def _write_entity_metadata(
        self,
        graph: Graph,
        subject_uri: URIRef,
        data: dict[str, Any],
        *,
        is_activity: bool = False,
    ) -> None:
        """Emit the provenance stamps (and, on an activity, the operator).

        Mirrors the specimen-form pattern: every calibration record the
        platform writes carries ``dyn:hasCreatedBy`` /
        ``dyn:hasCreatedDate`` / ``dyn:hasAppVersion`` (required by
        ``dyn:ProvenanceStampRequiredShape``) plus ``dyn:hasModifiedBy`` /
        ``dyn:hasModifiedDate``, and every calibration activity names
        its operator with ``dyn:hasUser`` (required by
        ``dyn:ActivityShape``), set to the creator. Shared by every
        calibration writer entry-point (activity + parameter card,
        single-seed + ensemble) so the same triples land regardless of
        which class produced the file.

        Parameters
        ----------
        graph : rdflib.Graph
            Graph being built for the file.
        subject_uri : rdflib.URIRef
            The activity or card node.
        data : dict[str, Any]
            Writer payload. Keys read:

            - ``created_by`` (str URI) — required; ``hasCreatedBy`` and,
              on an activity, ``hasUser``.
            - ``created_date`` (str ISO-8601) — ``hasCreatedDate``;
              defaults to ``timestamp``, else the write moment.
            - ``modified_by`` (str URI) — ``hasModifiedBy``; defaults
              to ``created_by`` (new run = creator is also the
              modifier).
            - ``modified_date`` (str ISO-8601) — ``hasModifiedDate``;
              defaults to the created date.
            - ``app_version`` (str) — ``hasAppVersion``; defaults to
              :data:`dynamat.config.Config.VERSION`.
        is_activity : bool, optional
            ``True`` for an activity node, which also gets
            ``dyn:hasUser`` and the code stamps. Default ``False`` (card).

        Raises
        ------
        ValueError
            If ``data`` has no ``created_by``: a calibration record
            without a creator would fail the platform shapes, so the
            writer refuses to produce one (ruled 2026-09-30, review
            finding H8).
        """
        from dynamat.config import Config

        DYN = self._ns.DYN

        created_by = data.get("created_by")
        if not created_by:
            raise ValueError(
                f"Cannot write calibration record {subject_uri}: the payload "
                "has no 'created_by'. Every calibration activity and card "
                "records the dyn:User who created it (dyn:hasCreatedBy, and "
                "dyn:hasUser on the activity); pass that user's URI."
            )
        creator = self._uri(created_by)
        graph.add((subject_uri, DYN.hasCreatedBy, creator))
        if is_activity:
            graph.add((subject_uri, DYN.hasUser, creator))
            add_code_stamps(graph, subject_uri, running_code())

        created_date = (
            data.get("created_date")
            or data.get("timestamp")
            or datetime.now().isoformat()
        )
        graph.add((subject_uri, DYN.hasCreatedDate,
                   Literal(created_date, datatype=XSD.dateTime)))

        modified_by = data.get("modified_by") or created_by
        graph.add((subject_uri, DYN.hasModifiedBy, self._uri(modified_by)))

        modified_date = data.get("modified_date") or created_date
        graph.add((subject_uri, DYN.hasModifiedDate,
                   Literal(modified_date, datatype=XSD.dateTime)))

        app_version = data.get("app_version") or Config.VERSION
        graph.add((subject_uri, DYN.hasAppVersion,
                   Literal(app_version, datatype=XSD.string)))

    def _write_analysis_files(
        self,
        graph: Graph,
        activity_uri: URIRef,
        analysis_files: list[dict[str, str]],
    ) -> None:
        """Attach :class:`dyn:AnalysisFile` BNodes to an activity URI.

        Shared between :meth:`write_activity` (per-seed activities)
        and :meth:`EnsembleTTLWriter.write_ensemble_activity`
        (ensemble activities) — the analysis-files block is identical
        across both writer paths.

        Each file gets:

        - ``rdf:type dyn:AnalysisFile`` — class type per the shape.
        - ``rdfs:label`` (optional, when ``label`` is present).
        - ``dyn:hasFilePath`` (optional, when ``path`` is present).
        - ``dyn:hasFileFormat`` — derived from the file extension via
          :attr:`_FORMAT_BY_EXT` when not supplied explicitly.
          Required by ``dyn:AnalysisFileShape`` (``sh:minCount 1``).
        - ``gui:hasVisualizationType`` — resolved to a
          :class:`gui:VisualizationType` individual URI via
          :attr:`_VIS_TYPE_BY_TAG`, defaulting per
          :attr:`_DEFAULT_VIS_BY_EXT` for the extension.  The shape
          requires ``sh:nodeKind sh:IRI`` here, so an inline string
          literal would fail validation.

        Parameters
        ----------
        graph : rdflib.Graph
            Graph to mutate.
        activity_uri : URIRef
            Parent activity URI; each ``dyn:AnalysisFile`` is linked
            via ``dyn:hasAnalysisFile``.
        analysis_files : list[dict[str, str]]
            One dict per file with keys ``uri`` (local name;
            required), ``label`` (optional ``rdfs:label@en``),
            ``path`` (optional ``dyn:hasFilePath``), ``vis_type``
            (optional tag — one of curve / table / log / binary /
            json — case-insensitive; falls back to a default based
            on extension), and ``format`` (optional; auto-derived
            from extension when omitted).
        """
        DYN, GUI = self._ns.DYN, self._ns.GUI
        for af in analysis_files:
            af_uri = DYN[af["uri"]]
            graph.add((activity_uri, DYN.hasAnalysisFile, af_uri))
            graph.add((af_uri, RDF.type, DYN.AnalysisFile))
            if "label" in af:
                graph.add((af_uri, RDFS.label, Literal(af["label"], lang="en")))

            path_str = af.get("path")
            if path_str:
                graph.add((af_uri, DYN.hasFilePath,
                           Literal(path_str, datatype=XSD.string)))

            ext = ""
            if path_str:
                from pathlib import PurePosixPath
                ext = PurePosixPath(path_str.replace("\\", "/")).suffix.lower()

            # Required: dyn:hasFileFormat
            fmt = af.get("format") or self._FORMAT_BY_EXT.get(ext, "unknown")
            graph.add((af_uri, DYN.hasFileFormat,
                       Literal(fmt, datatype=XSD.string)))

            # Optional: gui:hasVisualizationType, resolved to a URI
            vis_tag = (af.get("vis_type") or "").strip().lower()
            if vis_tag and vis_tag in self._VIS_TYPE_BY_TAG:
                vis_local = self._VIS_TYPE_BY_TAG[vis_tag]
            else:
                # Fall back to the extension default; ext-less paths
                # land on Binary so the IRI is always populated when
                # an extension is recognised.  When neither tag nor
                # default matches, skip the triple — the property is
                # optional (sh:maxCount 1, no minCount).
                default = self._DEFAULT_VIS_BY_EXT.get(ext)
                vis_local = (
                    self._VIS_TYPE_BY_TAG[default] if default else None
                )
            if vis_local is not None:
                graph.add((af_uri, GUI.hasVisualizationType, GUI[vis_local]))


# ----------------------------------------------------------------------
# Module-level constants — shared with ensemble_writer
# ----------------------------------------------------------------------

# JC parameter → (ontology property, quantity-kind URI, unit URI).
# Now the canonical single source on the Johnson-Cook model descriptor;
# aliased here so :class:`EnsembleTTLWriter` + existing importers keep the
# ``JC_PARAM_MAP`` name.  Model-agnostic writers read ``model.param_map``
# (the resolved model arrives on ``data["model"]``); this alias is the JC
# default.  A and n use JC-specific gray-zone subproperties so consensus
# never pools JC and ZA values — see material_class.ttl.
JC_PARAM_MAP: dict[str, tuple[str, str, str]] = JOHNSON_COOK.param_map


# --- PINNHyperparameterConfig coupling ---------------------------------
#
# The writer drives :class:`dyn:PINNHyperparameterConfig` serialisation
# from the ontology: properties with ``rdfs:domain
# dyn:PINNHyperparameterConfig`` or ``dyn:SimplifiedFitHyperparameterConfig``
# carrying a ``gui:hasFieldName`` annotation are picked up at write
# time + the corresponding dataclass attribute is emitted with the
# datatype declared by ``rdfs:range``.  See
# :meth:`CalibrationTTLWriter._load_hyperparameter_schema` and the
# :data:`_SCHEMA_SPECS` registry above.
#
# Two code-side tables carry what cannot live in the ontology:
#
#  * ``_CONVERTER_OVERRIDES`` — value coercion for the 5 fields that
#    aren't a direct ``getattr``-then-cast (the two tuple-valued
#    architecture sizes, the two ends of ``sigmoid_corridor``, and the
#    dict-valued ``fixed_params``).
#  * ``_XSD_DEFAULT_PY`` — natural Python type implied by each XSD
#    range URI, used when no override applies.
_CONVERTER_OVERRIDES: dict[str, Any] = {
    "hasBranchDims":          lambda v: ",".join(str(x) for x in v),
    # coupling_dims=None (pure separable) serializes as the literal "none"
    # so the Fork/Continue round-trip can restore it; absence would silently
    # restore the (16, 16) default instead.
    "hasCouplingDims":        lambda v: "none" if v is None
                                        else ",".join(str(x) for x in v),
    "hasSigmoidCorridorLow":  lambda v: float(v[0]),
    "hasSigmoidCorridorHigh": lambda v: float(v[1]),
    # fixed_params dict → "A=575.0;m=1.0" (None is skipped upstream —
    # absence means all trainable, matching the parse side's None).
    "hasFixedParameters":     lambda v: _format_fixed_params(v),
}


def _format_fixed_params(v: Any) -> str:
    """Lazy delegator to :func:`pinn.core.config.format_fixed_params`.

    The import must stay function-local: ``pinn/__init__`` imports this
    module, so a top-level import back into ``pinn.core.config`` is a
    circular-import trap when ``ttl_writer`` loads first.
    """
    from dynamat.models.calibration.pinn.core.config import format_fixed_params
    return format_fixed_params(v)

_XSD_DEFAULT_PY: dict[URIRef, Any] = {
    XSD.integer: int,
    XSD.double:  float,
    XSD.string:  str,
    XSD.boolean: bool,
}
