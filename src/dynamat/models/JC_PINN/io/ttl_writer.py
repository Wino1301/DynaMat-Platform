"""CalibrationTTLWriter: serialises JCCalibrationActivity + JCParameterCard.

Role
----
Writes two TTL artifacts per single-seed JC-PINN calibration run:

- :class:`dyn:JCCalibrationActivity` — the PROV-O activity recording
  the run (method, seed, timestamps, used tests, generated card,
  bounds, calibration config + hyperparameter config blank nodes,
  associated analysis files).
- :class:`dyn:JCParameterCard` — the fitted-parameters output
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

Ontology Terms
--------------
Writes:

- ``rdf:type`` ``dyn:JCCalibrationActivity`` /
  ``dyn:JCParameterCard`` /
  ``dyn:CalibrationConfig`` /
  ``dyn:PINNHyperparameterConfig`` (BNodes) /
  ``owl:NamedIndividual``.
- ``dyn:hasMethod`` / ``dyn:hasSeed`` / ``dyn:isActive`` /
  ``dyn:forMaterial`` / ``dyn:hasIdentifiabilityFlag_M``.
- ``dyn:usedJCBounds`` / ``dyn:hasCalibrationConfig`` /
  ``dyn:hasHyperparameterConfig`` / ``dyn:hasMeasurementCriterion``
  / ``dyn:hasAssessmentCriterion`` / ``dyn:hasMetric`` /
  ``dyn:hasOperator`` / ``dyn:hasThreshold`` /
  ``dyn:hasAnnotation`` / ``dyn:hasRequired``.
- ``dyn:hasScienceWindowLower`` / ``dyn:hasScienceWindowUpper`` /
  ``dyn:hasFBCSigmoidCenter`` / ``dyn:hasFBCSigmoidWidth``
  (calibration weighting scalars).
- ``dyn:hasYieldStrength`` / ``dyn:hasHardeningConstant`` /
  ``dyn:hasHardeningExponent`` / ``dyn:hasStrainRateCoefficient``
  / ``dyn:hasThermalSofteningCoefficient`` (the 5 JC parameter
  properties).
- ``dyn:hasApplicabilityCondition`` / ``dyn:hasAnalysisFile`` /
  ``dyn:hasFilePath``.
- 33 ``dyn:has*`` PINN hyperparameter properties (full list in
  :data:`_PINN_HYPERPARAMETER_MAP`).
- ``rdfs:label``.
- ``prov:startedAtTime`` / ``prov:endedAtTime`` / ``prov:used`` /
  ``prov:generated`` / ``prov:wasGeneratedBy``.
- ``qudt:QuantityValue`` / ``qudt:numericValue`` / ``qudt:unit``
  / ``qudt:hasQuantityKind`` / ``qudt:standardUncertainty`` /
  ``qudt:lowerBound`` / ``qudt:upperBound`` (via :mod:`rdf_core`).
- ``dqv:hasQualityMeasurement`` / ``dqv:isMeasurementOf`` /
  ``dqv:value``.
- ``gui:hasVisualizationType``.

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` —
  :func:`create_quantity_value` for QV BNode creation.
- :mod:`dynamat.ontology.core.namespace_manager` — namespace
  resolution + ``setup_graph_namespaces`` for prefix binding.
- :mod:`dynamat.models.JC_PINN.io.ensemble_writer` — sister writer
  for the ensemble-level TTL artifacts; reuses
  :data:`JC_PARAM_MAP` and the ``_uri`` / ``_jc_param_qv`` patterns.
- :mod:`dynamat.models.JC_PINN.ensemble.runner` — primary consumer
  (per-seed calls).
- :mod:`dynamat.models.JC_fit.writer` — sibling-package consumer
  (this writer's TTL schema is the de-facto shared calibration
  RDF schema).

Public API
----------
- :class:`CalibrationTTLWriter`

Notes
-----
The :data:`_PINN_HYPERPARAMETER_MAP` literal table is a
three-source-of-truth coupling between ``TrainingConfig`` fields,
ontology ``dyn:has*`` property URIs, and the writer's serialization
logic.  Adding a new training hyperparameter requires updating all
three.  Future GUI-driven form auto-generation will collapse this
to a single ontology-driven source — see the doc-pass plan's
"Hyperparameter map → ontology-driven (option I2)" deferred item.
"""

import logging
import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdflib import OWL, RDF, RDFS, XSD, BNode, Graph, Literal, URIRef

from dynamat.gui.parsers.rdf_core import create_quantity_value

if TYPE_CHECKING:
    from dynamat.models.JC_PINN.core.config import TrainingConfig
    from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Calibration-config helper constants
# ----------------------------------------------------------------------

# Mapping from ontology property local-name to ``cfg`` dict key for
# the four flat-scalar calibration weighting parameters.  Module-level
# so the dict isn't rebuilt on every ``_write_calibration_config``
# call.  Order is the canonical insertion order for the TTL output.
_WEIGHTING_PROPS: dict[str, str] = {
    "hasScienceWindowLower": "science_window_lower",
    "hasScienceWindowUpper": "science_window_upper",
    "hasFBCSigmoidCenter": "fbc_sigmoid_center",
    "hasFBCSigmoidWidth": "fbc_sigmoid_width",
}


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
    """

    def __init__(self, ontology_manager: "OntologyManager") -> None:
        if ontology_manager is None:
            raise ValueError(
                "CalibrationTTLWriter requires an OntologyManager — "
                "the writer reads namespaces from "
                "ontology_manager.namespace_manager."
            )
        self.om = ontology_manager
        self._ns = ontology_manager.namespace_manager

    def write_activity(
        self,
        data: dict[str, Any],
        path: Path,
    ) -> Path:
        """Write a :class:`dyn:JCCalibrationActivity` TTL file.

        Parameters
        ----------
        data : dict[str, Any]
            Activity fields:

            - ``activity_id`` : str — local name (e.g. ``"JCCalib_A356_seed42"``).
            - ``method`` : str — typically ``"PINN"``.
            - ``seed`` : int.
            - ``material_uri`` : str — full or prefixed URI.
            - ``test_uris`` : list[str] — tests used by this activity.
            - ``card_uri`` : str — generated parameter card URI.
            - ``bounds_uri`` : str — JC bounds individual URI.
            - ``config`` : dict — calibration config (thresholds + weighting).
            - ``training_config`` : TrainingConfig — full hyperparameter
              dataclass (serialized via :data:`_PINN_HYPERPARAMETER_MAP`).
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

        activity_uri = DYN[data["activity_id"]]

        # Type
        g.add((activity_uri, RDF.type, DYN.JCCalibrationActivity))
        g.add((activity_uri, RDF.type, OWL.NamedIndividual))

        # Core properties
        g.add((activity_uri, DYN.hasMethod,
               Literal(data.get("method", "PINN"), datatype=XSD.string)))
        g.add((activity_uri, DYN.hasSeed,
               Literal(data.get("seed", 42), datatype=XSD.integer)))

        # PROV-O timestamps (SHACL requires prov:startedAtTime)
        ts = data.get("timestamp", datetime.now().isoformat())
        g.add((activity_uri, PROV.startedAtTime,
               Literal(ts, datatype=XSD.dateTime)))
        if "end_timestamp" in data:
            g.add((activity_uri, PROV.endedAtTime,
                   Literal(data["end_timestamp"], datatype=XSD.dateTime)))

        # PROV-O: used tests
        for test_uri in data.get("test_uris", []):
            g.add((activity_uri, PROV.used, self._uri(test_uri)))

        # PROV-O: generated card
        if "card_uri" in data:
            g.add((activity_uri, PROV.generated, self._uri(data["card_uri"])))

        # Bounds
        if "bounds_uri" in data:
            g.add((activity_uri, DYN.usedJCBounds, self._uri(data["bounds_uri"])))

        # CalibrationConfig as BNode
        cfg = data.get("config", {})
        if cfg:
            self._write_calibration_config(g, activity_uri, cfg)

        # HyperparameterConfig BNode (full training reproducibility)
        training_config = data.get("training_config")
        if training_config is not None:
            self._write_hyperparameter_config(g, activity_uri, training_config)

        # Analysis files (shared helper — same shape for ensemble path)
        self._write_analysis_files(g, activity_uri, data.get("analysis_files", []))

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
            - ``jc_params`` : ``dict[str, float]`` — ``{A, B, n, C, m}``.
            - ``standard_errors`` : ``dict[str, float]`` — Hessian SE per param.
            - ``applicability`` : list[dict] — bounds QV with
              ``{quantity_kind, lower, upper, unit}``.
            - ``dqv_metrics`` : list[dict] — ``{metric_uri, value}``.
            - ``identifiability_flag_m`` : str.

        Returns
        -------
        pathlib.Path
            The same ``path`` argument.
        """
        ns = self._ns
        DYN, PROV = ns.DYN, ns.PROV

        g = Graph()
        ns.setup_graph_namespaces(g)

        card_uri = DYN[data["card_id"]]

        # Type
        g.add((card_uri, RDF.type, DYN.JCParameterCard))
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

        # JC parameters as QuantityValue BNodes with uncertainty
        jc_params = data.get("jc_params", {})
        se = data.get("standard_errors", {})
        for param_name, (ont_prop, qk, unit) in JC_PARAM_MAP.items():
            if param_name in jc_params:
                bnode = self._jc_param_qv(
                    g, jc_params[param_name], unit, qk, se.get(param_name),
                )
                g.add((card_uri, DYN[ont_prop], bnode))

        # Applicability conditions (bounds QV)
        for cond in data.get("applicability", []):
            self._write_applicability_condition(g, card_uri, cond)

        # DQV quality measurements
        for m in data.get("dqv_metrics", []):
            self._write_dqv_measurement(g, card_uri, m)

        # Identifiability flag
        if "identifiability_flag_m" in data:
            g.add((card_uri, DYN.hasIdentifiabilityFlag_M,
                   Literal(data["identifiability_flag_m"], datatype=XSD.string)))

        g.serialize(destination=str(path), format="turtle")
        logger.info("Wrote parameter card TTL: %s", path)
        return path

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
    ) -> BNode:
        """Build a JC-parameter ``qudt:QuantityValue`` BNode.

        Thin wrapper around
        :func:`dynamat.gui.parsers.rdf_core.create_quantity_value`
        that filters NaN uncertainties (which would otherwise
        serialise as a ``"NaN"`` literal).
        """
        value_dict: dict[str, Any] = {
            "value": float(value),
            "unit": str(unit_uri),
        }
        if quantity_kind_uri is not None:
            value_dict["quantity_kind"] = str(quantity_kind_uri)
        if uncertainty is not None and not (
            isinstance(uncertainty, float) and math.isnan(uncertainty)
        ):
            value_dict["uncertainty"] = float(uncertainty)
        return create_quantity_value(graph, value_dict, ns_manager=self._ns)

    def _write_calibration_config(
        self,
        graph: Graph,
        activity_uri: URIRef,
        cfg: dict[str, Any],
    ) -> None:
        """Attach a :class:`dyn:CalibrationConfig` BNode to the activity."""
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

        # Assessment criteria: {annotation_uri: True/False}
        for ann_uri, required in cfg.get("quality_assessment_criteria", {}).items():
            crit_bnode = BNode()
            graph.add((config_bnode, DYN.hasAssessmentCriterion, crit_bnode))
            graph.add((crit_bnode, DYN.hasAnnotation, self._uri(ann_uri)))
            graph.add((crit_bnode, DYN.hasRequired,
                       Literal(bool(required), datatype=XSD.boolean)))

        # Weighting parameters (flat scalars).  Mapping at module
        # scope: :data:`_WEIGHTING_PROPS`.
        for ont_prop, cfg_key in _WEIGHTING_PROPS.items():
            if cfg_key in cfg:
                graph.add((config_bnode, DYN[ont_prop],
                           Literal(float(cfg[cfg_key]), datatype=XSD.double)))

    def _write_hyperparameter_config(
        self,
        graph: Graph,
        activity_uri: URIRef,
        training_config: "TrainingConfig",
    ) -> None:
        """Attach a :class:`dyn:PINNHyperparameterConfig` BNode to the activity.

        Iterates :data:`_PINN_HYPERPARAMETER_MAP`; for each
        ``ontology_property → (dataclass_field, xsd_key, converter)``
        entry, reads the dataclass field via ``getattr`` and writes a
        typed literal via :data:`_XSD_TYPE_MAP`.  Fields with ``None``
        values are skipped (the ``getattr(..., None)`` fallback lets
        callers pass partial configs without raising).
        """
        DYN = self._ns.DYN
        hp_bnode = BNode()
        graph.add((activity_uri, DYN.hasHyperparameterConfig, hp_bnode))
        graph.add((hp_bnode, RDF.type, DYN.PINNHyperparameterConfig))

        for ont_name, (field_name, xsd_key, converter) in _PINN_HYPERPARAMETER_MAP.items():
            value = getattr(training_config, field_name, None)
            if value is not None:
                xsd_type = _XSD_TYPE_MAP[xsd_key]
                graph.add((hp_bnode, DYN[ont_name],
                           Literal(converter(value), datatype=xsd_type)))

    def _write_applicability_condition(
        self,
        graph: Graph,
        card_uri: URIRef,
        cond: dict[str, str | float],
    ) -> None:
        """Write a single applicability-bounds QV BNode.

        Uses bounds-QV semantics (``qudt:lowerBound`` /
        ``qudt:upperBound``) rather than ``qudt:numericValue``, so
        this does NOT route through
        :func:`rdf_core.create_quantity_value` (which expects a
        single point value).
        """
        DYN, QUDT = self._ns.DYN, self._ns.QUDT
        bnode = BNode()
        graph.add((card_uri, DYN.hasApplicabilityCondition, bnode))
        graph.add((bnode, RDF.type, QUDT.QuantityValue))
        if "quantity_kind" in cond:
            graph.add((bnode, QUDT.hasQuantityKind,
                       self._uri(cond["quantity_kind"])))
        if "lower" in cond:
            graph.add((bnode, QUDT.lowerBound,
                       Literal(float(cond["lower"]), datatype=XSD.double)))
        if "upper" in cond:
            graph.add((bnode, QUDT.upperBound,
                       Literal(float(cond["upper"]), datatype=XSD.double)))
        if "unit" in cond:
            graph.add((bnode, QUDT.unit, self._uri(cond["unit"])))

    def _write_dqv_measurement(
        self,
        graph: Graph,
        card_uri: URIRef,
        m: dict[str, str | float],
    ) -> None:
        """Write a single DQV ``hasQualityMeasurement`` BNode."""
        DQV = self._ns.DQV
        meas_bnode = BNode()
        graph.add((card_uri, DQV.hasQualityMeasurement, meas_bnode))
        graph.add((meas_bnode, DQV.isMeasurementOf, self._uri(m["metric_uri"])))
        graph.add((meas_bnode, DQV.value,
                   Literal(float(m["value"]), datatype=XSD.double)))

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

        Parameters
        ----------
        graph : rdflib.Graph
            Graph to mutate.
        activity_uri : URIRef
            Parent activity URI; each ``dyn:AnalysisFile`` is linked
            via ``dyn:hasAnalysisFile``.
        analysis_files : list[dict[str, str]]
            One dict per file with keys ``uri`` (local name; required),
            ``label`` (optional, written as ``rdfs:label`` with
            language tag ``en``), ``path`` (optional, written as
            ``dyn:hasFilePath`` xsd:string), and ``vis_type``
            (optional, written as ``gui:hasVisualizationType``
            xsd:string).
        """
        DYN, GUI = self._ns.DYN, self._ns.GUI
        for af in analysis_files:
            af_uri = DYN[af["uri"]]
            graph.add((activity_uri, DYN.hasAnalysisFile, af_uri))
            graph.add((af_uri, RDF.type, DYN.AnalysisFile))
            if "label" in af:
                graph.add((af_uri, RDFS.label, Literal(af["label"], lang="en")))
            if "path" in af:
                graph.add((af_uri, DYN.hasFilePath,
                           Literal(af["path"], datatype=XSD.string)))
            if "vis_type" in af:
                graph.add((af_uri, GUI.hasVisualizationType,
                           Literal(af["vis_type"], datatype=XSD.string)))


# ----------------------------------------------------------------------
# Module-level constants — shared with ensemble_writer
# ----------------------------------------------------------------------

# JC parameter → (ontology property, quantity-kind URI, unit URI).
# Module-level so :class:`EnsembleTTLWriter` can reuse the same mapping
# without duplicating the table.  Quantity-kind + unit URIs are stored
# as prefixed strings; the writer resolves them via
# :meth:`NamespaceManager.resolve_prefixed_uri` at write time.
JC_PARAM_MAP: dict[str, tuple[str, str, str]] = {
    "A": ("hasYieldStrength",                "qkdv:ForcePerArea",        "unit:MegaPA"),
    "B": ("hasHardeningConstant",            "qkdv:ForcePerArea",        "unit:MegaPA"),
    "n": ("hasHardeningExponent",            "qkdv:DimensionlessRatio",  "unit:UNITLESS"),
    "C": ("hasStrainRateCoefficient",        "qkdv:DimensionlessRatio",  "unit:UNITLESS"),
    "m": ("hasThermalSofteningCoefficient",  "qkdv:DimensionlessRatio",  "unit:UNITLESS"),
}


# Ontology local name → (TrainingConfig field, XSD datatype key, converter).
# The 3-source-of-truth coupling flagged in the module docstring's Notes
# section: every entry here shadows a TrainingConfig dataclass field AND
# a dyn:has* property on dyn:PINNHyperparameterConfig in the ontology.
_PINN_HYPERPARAMETER_MAP: dict[str, tuple[str, str, Any]] = {
    "hasBranchDims":               ("branch_dims", "string", lambda t: ",".join(str(x) for x in t)),
    "hasCouplingDims":             ("coupling_dims", "string", lambda t: ",".join(str(x) for x in t)),
    "hasActivation":               ("activation", "string", str),
    "hasOutputActivation":         ("output_activation", "string", str),
    "hasPhase1Epochs":             ("phase1_epochs", "integer", int),
    "hasPhase2Start":              ("phase2_start", "integer", int),
    "hasPhase3Start":              ("phase3_start", "integer", int),
    "hasMaxEpochs":                ("max_epochs", "integer", int),
    "hasLearningRateInitial":      ("lr_initial", "double", float),
    "hasLearningRateFinal":        ("lr_final", "double", float),
    "hasJCOptimizer":              ("jc_optimizer", "string", str),
    "hasJCLearningRate":           ("jc_lr", "double", float),
    "hasJCLearningRateFinal":      ("jc_lr_final", "double", float),
    "hasJCMomentum":               ("jc_momentum", "double", float),
    "hasJCGradientClip":           ("jc_grad_clip", "double", float),
    "hasEMAAlpha":                 ("ema_alpha", "double", float),
    "hasLambdaPhysics":            ("lambda_phys", "double", float),
    "hasLambdaJCDirect":           ("lambda_jc_direct", "double", float),
    "hasLambdaPhysicsOff":         ("lambda_phys_off", "double", float),
    "hasLambdaBound":              ("lambda_bound", "double", float),
    "hasCollocationRatio":         ("collocation_ratio", "double", float),
    "hasCollocationEarlyStrain":   ("collocation_early_strain", "double", float),
    "hasCollocationEarlyFraction": ("collocation_early_frac", "double", float),
    "hasOffTrajectoryNPoints":     ("off_trajectory_n_points", "integer", int),
    "hasConvergenceCheckInterval": ("convergence_check_interval", "integer", int),
    "hasDataLossRelTol":           ("data_loss_rel_tol", "double", float),
    "hasPhysicsLossRelTol":        ("phys_loss_rel_tol", "double", float),
    "hasParamRelTol":              ("param_rel_tol", "double", float),
    "hasSigmoidCorridorLow":       ("sigmoid_corridor", "double", lambda t: float(t[0])),
    "hasSigmoidCorridorHigh":      ("sigmoid_corridor", "double", lambda t: float(t[1])),
    "hasLogInterval":              ("log_interval", "integer", int),
    "hasRandomJCInit":             ("random_jc_init", "boolean", bool),
    "hasSeed":                     ("seed", "integer", int),
}

_XSD_TYPE_MAP = {
    "string": XSD.string,
    "integer": XSD.integer,
    "double": XSD.double,
    "boolean": XSD.boolean,
}
