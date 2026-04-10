"""CalibrationTTLWriter: writes JCCalibrationActivity and JCParameterCard TTL files."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from rdflib import BNode, Graph, Literal, RDF, RDFS, URIRef, XSD

from .namespaces import (
    DYN, GUI, QUDT, UNIT, QKDV, PROV, DQV, DC, OWL, bind_namespaces,
)

logger = logging.getLogger(__name__)


class CalibrationTTLWriter:
    """Write JCCalibrationActivity and JCParameterCard as TTL files.

    Follows the InstanceWriter._create_quantity_value() BNode pattern.

    Args:
        ontology_manager: OntologyManager (used for namespace resolution).
    """

    def __init__(self, ontology_manager=None):
        self.om = ontology_manager

    def write_activity(
        self,
        data: Dict[str, Any],
        path: Path,
    ) -> Path:
        """Write a JCCalibrationActivity TTL file.

        Args:
            data: Dict with keys:
                - activity_id: str (e.g. 'JCCalib_A356_seed42')
                - method: str ('PINN')
                - seed: int
                - material_uri: str
                - test_uris: list[str] — tests used
                - card_uri: str — generated card URI
                - bounds_uri: str
                - config: dict with threshold/window params
                - analysis_files: list[dict] with {uri, label, path, vis_type}
                - timestamp: str (ISO)
            path: Output TTL file path.
        """
        g = Graph()
        self._bind_namespaces(g)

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
            config_bnode = BNode()
            g.add((activity_uri, DYN.hasCalibrationConfig, config_bnode))
            g.add((config_bnode, RDF.type, DYN.CalibrationConfig))

            # Measurement criteria: {metric_uri: (op, threshold)}
            meas = cfg.get("quality_measurement_criteria", {})
            for metric_uri, (op, threshold) in meas.items():
                crit_bnode = BNode()
                g.add((config_bnode, DYN.hasMeasurementCriterion, crit_bnode))
                g.add((crit_bnode, DYN.hasMetric, self._uri(metric_uri)))
                g.add((crit_bnode, DYN.hasOperator,
                       Literal(op, datatype=XSD.string)))
                g.add((crit_bnode, DYN.hasThreshold,
                       Literal(float(threshold), datatype=XSD.double)))

            # Assessment criteria: {annotation_uri: True/False}
            assess = cfg.get("quality_assessment_criteria", {})
            for ann_uri, required in assess.items():
                crit_bnode = BNode()
                g.add((config_bnode, DYN.hasAssessmentCriterion, crit_bnode))
                g.add((crit_bnode, DYN.hasAnnotation, self._uri(ann_uri)))
                g.add((crit_bnode, DYN.hasRequired,
                       Literal(bool(required), datatype=XSD.boolean)))

            # Weighting parameters (flat scalars)
            weighting_props = {
                "hasScienceWindowLower": "science_window_lower",
                "hasScienceWindowUpper": "science_window_upper",
                "hasFBCSigmoidCenter": "fbc_sigmoid_center",
                "hasFBCSigmoidWidth": "fbc_sigmoid_width",
            }
            for ont_prop, cfg_key in weighting_props.items():
                if cfg_key in cfg:
                    g.add((config_bnode, DYN[ont_prop],
                           Literal(float(cfg[cfg_key]), datatype=XSD.double)))

        # HyperparameterConfig BNode (full training reproducibility)
        training_config = data.get("training_config")
        if training_config is not None:
            self._write_hyperparameter_config(g, activity_uri, training_config)

        # Analysis files
        for af in data.get("analysis_files", []):
            af_uri = DYN[af["uri"]]
            g.add((activity_uri, DYN.hasAnalysisFile, af_uri))
            g.add((af_uri, RDF.type, DYN.AnalysisFile))
            if "label" in af:
                g.add((af_uri, RDFS.label, Literal(af["label"], lang="en")))
            if "path" in af:
                g.add((af_uri, DYN.hasFilePath,
                       Literal(af["path"], datatype=XSD.string)))
            if "vis_type" in af:
                g.add((af_uri, GUI.hasVisualizationType,
                       Literal(af["vis_type"], datatype=XSD.string)))

        # Serialize
        g.serialize(destination=str(path), format="turtle")
        logger.info(f"Wrote calibration activity TTL: {path}")
        return path

    def write_parameter_card(
        self,
        data: Dict[str, Any],
        path: Path,
    ) -> Path:
        """Write a JCParameterCard TTL file.

        Args:
            data: Dict with keys:
                - card_id: str
                - material_uri: str
                - seed: int
                - is_active: bool
                - jc_params: dict {A, B, n, C, m} — float values
                - standard_errors: dict {A, B, n, C, m} — float SE values
                - applicability: list[dict] with {quantity_kind, lower, upper, unit}
                - dqv_metrics: list[dict] with {metric_uri, value}
                - identifiability_flag_m: str
            path: Output TTL file path.
        """
        g = Graph()
        self._bind_namespaces(g)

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

        param_map = {
            "A": ("hasYieldStrength", QKDV.ForcePerArea, UNIT.MegaPA),
            "B": ("hasHardeningConstant", QKDV.ForcePerArea, UNIT.MegaPA),
            "n": ("hasHardeningExponent", QKDV.DimensionlessRatio, UNIT.UNITLESS),
            "C": ("hasStrainRateCoefficient", QKDV.DimensionlessRatio, UNIT.UNITLESS),
            "m": ("hasThermalSofteningCoefficient", QKDV.DimensionlessRatio, UNIT.UNITLESS),
        }

        for param_name, (ont_prop, qk, unit) in param_map.items():
            if param_name in jc_params:
                bnode = self._create_quantity_value(
                    g,
                    value=jc_params[param_name],
                    unit_uri=unit,
                    quantity_kind_uri=qk,
                    uncertainty=se.get(param_name),
                )
                g.add((card_uri, DYN[ont_prop], bnode))

        # Applicability conditions (bounds QV)
        for cond in data.get("applicability", []):
            bnode = BNode()
            g.add((card_uri, DYN.hasApplicabilityCondition, bnode))
            g.add((bnode, RDF.type, QUDT.QuantityValue))
            if "quantity_kind" in cond:
                g.add((bnode, QUDT.hasQuantityKind, self._uri(cond["quantity_kind"])))
            if "lower" in cond:
                g.add((bnode, QUDT.lowerBound,
                       Literal(float(cond["lower"]), datatype=XSD.double)))
            if "upper" in cond:
                g.add((bnode, QUDT.upperBound,
                       Literal(float(cond["upper"]), datatype=XSD.double)))
            if "unit" in cond:
                g.add((bnode, QUDT.unit, self._uri(cond["unit"])))

        # DQV quality measurements
        for m in data.get("dqv_metrics", []):
            meas_bnode = BNode()
            g.add((card_uri, DQV.hasQualityMeasurement, meas_bnode))
            g.add((meas_bnode, DQV.isMeasurementOf, self._uri(m["metric_uri"])))
            g.add((meas_bnode, DQV.value,
                   Literal(float(m["value"]), datatype=XSD.double)))

        # Identifiability flag
        if "identifiability_flag_m" in data:
            g.add((card_uri, DYN.hasIdentifiabilityFlag_M,
                   Literal(data["identifiability_flag_m"], datatype=XSD.string)))

        # Serialize
        g.serialize(destination=str(path), format="turtle")
        logger.info(f"Wrote parameter card TTL: {path}")
        return path

    # ------------------------------------------------------------------
    # Hyperparameter config serialization
    # ------------------------------------------------------------------

    # Mapping: ontology local name → (config field, XSD datatype, converter)
    _PINN_HYPERPARAMETER_MAP = {
        "hasNetworkType":              ("network_type", "string", str),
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
        "hasSigmoidHealthyMin":        ("sigmoid_healthy_min", "double", float),
        "hasSigmoidHealthyMax":        ("sigmoid_healthy_max", "double", float),
        "hasLogInterval":              ("log_interval", "integer", int),
        "hasSeed":                     ("seed", "integer", int),
    }

    _XSD_TYPE_MAP = {"string": XSD.string, "integer": XSD.integer, "double": XSD.double}

    def _write_hyperparameter_config(self, g, activity_uri, training_config):
        """Create a PINNHyperparameterConfig BNode and attach to activity."""
        hp_bnode = BNode()
        g.add((activity_uri, DYN.hasHyperparameterConfig, hp_bnode))
        g.add((hp_bnode, RDF.type, DYN.PINNHyperparameterConfig))

        for ont_name, (field_name, xsd_key, converter) in self._PINN_HYPERPARAMETER_MAP.items():
            value = getattr(training_config, field_name, None)
            if value is not None:
                xsd_type = self._XSD_TYPE_MAP[xsd_key]
                g.add((hp_bnode, DYN[ont_name],
                       Literal(converter(value), datatype=xsd_type)))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _bind_namespaces(g: Graph):
        bind_namespaces(g)

    @staticmethod
    def _uri(uri_str: str) -> URIRef:
        """Convert string to URIRef, expanding dyn: prefix."""
        if uri_str.startswith("dyn:"):
            return DYN[uri_str.replace("dyn:", "")]
        if uri_str.startswith("http"):
            return URIRef(uri_str)
        # Assume DYN namespace
        return DYN[uri_str]

    @staticmethod
    def _create_quantity_value(
        g: Graph,
        value: float,
        unit_uri,
        quantity_kind_uri=None,
        uncertainty: float = None,
    ) -> BNode:
        """Create a qudt:QuantityValue BNode (mirrors InstanceWriter pattern)."""
        bnode = BNode()
        g.add((bnode, RDF.type, QUDT.QuantityValue))
        g.add((bnode, QUDT.numericValue, Literal(float(value), datatype=XSD.double)))
        g.add((bnode, QUDT.unit, unit_uri))
        if quantity_kind_uri:
            g.add((bnode, QUDT.hasQuantityKind, quantity_kind_uri))
        if uncertainty is not None and not (isinstance(uncertainty, float) and uncertainty != uncertainty):
            g.add((bnode, QUDT.standardUncertainty,
                   Literal(float(uncertainty), datatype=XSD.double)))
        return bnode
