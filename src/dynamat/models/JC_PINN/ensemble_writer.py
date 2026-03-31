"""EnsembleTTLWriter: writes EnsembleCalibrationActivity and EnsembleParameterCard TTL."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, URIRef, XSD

from .ttl_writer import CalibrationTTLWriter

logger = logging.getLogger(__name__)

# Namespaces (mirrored from CalibrationTTLWriter)
DYN = Namespace("https://dynamat.utep.edu/ontology#")
GUI = Namespace("https://dynamat.utep.edu/ontology/gui#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
QKDV = Namespace("http://qudt.org/vocab/quantitykind/")
PROV = Namespace("http://www.w3.org/ns/prov#")
DQV = Namespace("http://www.w3.org/ns/dqv#")
DC = Namespace("http://purl.org/dc/terms/")
OWL = Namespace("http://www.w3.org/2002/07/owl#")


class EnsembleTTLWriter:
    """Write EnsembleCalibrationActivity and EnsembleParameterCard as TTL.

    Mirrors CalibrationTTLWriter patterns; reuses _create_quantity_value
    and adds ensemble-specific triples (prov:hadMember, dyn:hasEnsembleIQR,
    prov:wasInformedBy, dyn:hasEnsembleSize).

    Args:
        ontology_manager: Optional OntologyManager.
    """

    def __init__(self, ontology_manager=None):
        self.om = ontology_manager

    @staticmethod
    def _uri(uri_str: str) -> URIRef:
        """Convert string to URIRef, expanding dyn: prefix."""
        if uri_str.startswith("dyn:"):
            return DYN[uri_str.replace("dyn:", "")]
        if uri_str.startswith("http"):
            return URIRef(uri_str)
        return DYN[uri_str]

    def write_ensemble_activity(
        self,
        data: Dict[str, Any],
        path: Path,
    ) -> Path:
        """Write an EnsembleCalibrationActivity TTL file.

        Args:
            data: Dict with keys:
                - activity_id: str
                - ensemble_size: int
                - seed_activity_uris: list[str]
                - card_uri: str
                - material_uri: str
                - test_uris: list[str]
                - config: dict with calibration config params
                - analysis_files: list[dict]
                - timestamp: str (ISO)
            path: Output file path.
        """
        g = Graph()
        CalibrationTTLWriter._bind_namespaces(g)

        activity_uri = DYN[data["activity_id"]]

        # Types
        g.add((activity_uri, RDF.type, DYN.EnsembleCalibrationActivity))
        g.add((activity_uri, RDF.type, OWL.NamedIndividual))

        # Ensemble size
        g.add((activity_uri, DYN.hasEnsembleSize,
               Literal(data["ensemble_size"], datatype=XSD.integer)))

        # PROV-O timestamps (SHACL requires prov:startedAtTime)
        ts = data.get("timestamp", datetime.now().isoformat())
        g.add((activity_uri, PROV.startedAtTime,
               Literal(ts, datatype=XSD.dateTime)))
        if "end_timestamp" in data:
            g.add((activity_uri, PROV.endedAtTime,
                   Literal(data["end_timestamp"], datatype=XSD.dateTime)))

        # PROV-O: wasInformedBy each seed activity
        for seed_uri in data.get("seed_activity_uris", []):
            g.add((activity_uri, PROV.wasInformedBy, CalibrationTTLWriter._uri(seed_uri)))

        # PROV-O: generated ensemble card
        if "card_uri" in data:
            g.add((activity_uri, PROV.generated, CalibrationTTLWriter._uri(data["card_uri"])))

        # PROV-O: used tests
        for test_uri in data.get("test_uris", []):
            g.add((activity_uri, PROV.used, CalibrationTTLWriter._uri(test_uri)))

        # CalibrationConfig BNode (same structure as single-run)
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

        g.serialize(destination=str(path), format="turtle")
        logger.info(f"Wrote ensemble activity TTL: {path}")
        return path

    def write_ensemble_parameter_card(
        self,
        data: Dict[str, Any],
        path: Path,
    ) -> Path:
        """Write an EnsembleParameterCard TTL file.

        Args:
            data: Dict with keys:
                - card_id: str
                - material_uri: str
                - activity_uri: str
                - is_active: bool
                - seed_card_uris: list[str]
                - jc_params: dict {A, B, n, C, m}
                - standard_errors: dict {A, B, n, C, m}
                - ensemble_iqr: dict {A, B, n, C, m}
                - dqv_metrics: list[dict] with {metric_uri, value}
                - identifiability_flag_m: str
                - applicability: list[dict]
            path: Output file path.
        """
        g = Graph()
        CalibrationTTLWriter._bind_namespaces(g)

        card_uri = DYN[data["card_id"]]

        # Types
        g.add((card_uri, RDF.type, DYN.EnsembleParameterCard))
        g.add((card_uri, RDF.type, OWL.NamedIndividual))

        # Material
        g.add((card_uri, DYN.forMaterial, CalibrationTTLWriter._uri(data["material_uri"])))

        # isActive
        g.add((card_uri, DYN.isActive,
               Literal(data.get("is_active", True), datatype=XSD.boolean)))

        # PROV-O: wasGeneratedBy
        if "activity_uri" in data:
            g.add((card_uri, PROV.wasGeneratedBy, CalibrationTTLWriter._uri(data["activity_uri"])))

        # prov:hadMember for each seed card
        for seed_card_uri in data.get("seed_card_uris", []):
            g.add((card_uri, PROV.hadMember, CalibrationTTLWriter._uri(seed_card_uri)))

        # JC parameters as QV BNodes with both standardUncertainty and ensembleIQR
        jc_params = data.get("jc_params", {})
        se = data.get("standard_errors", {})
        iqr = data.get("ensemble_iqr", {})

        param_map = {
            "A": ("hasYieldStrength", QKDV.ForcePerArea, UNIT.MegaPA),
            "B": ("hasHardeningConstant", QKDV.ForcePerArea, UNIT.MegaPA),
            "n": ("hasHardeningExponent", QKDV.DimensionlessRatio, UNIT.UNITLESS),
            "C": ("hasStrainRateCoefficient", QKDV.DimensionlessRatio, UNIT.UNITLESS),
            "m": ("hasThermalSofteningCoefficient", QKDV.DimensionlessRatio, UNIT.UNITLESS),
        }

        for param_name, (ont_prop, qk, unit) in param_map.items():
            if param_name in jc_params:
                bnode = CalibrationTTLWriter._create_quantity_value(
                    g,
                    value=jc_params[param_name],
                    unit_uri=unit,
                    quantity_kind_uri=qk,
                    uncertainty=se.get(param_name),
                )
                # Add ensemble IQR on the same BNode
                if param_name in iqr:
                    iqr_val = iqr[param_name]
                    if iqr_val is not None and not (isinstance(iqr_val, float) and iqr_val != iqr_val):
                        g.add((bnode, DYN.hasEnsembleIQR,
                               Literal(float(iqr_val), datatype=XSD.double)))
                g.add((card_uri, DYN[ont_prop], bnode))

        # Applicability conditions (bounds QV)
        for cond in data.get("applicability", []):
            bnode = BNode()
            g.add((card_uri, DYN.hasApplicabilityCondition, bnode))
            g.add((bnode, RDF.type, QUDT.QuantityValue))
            if "quantity_kind" in cond:
                g.add((bnode, QUDT.hasQuantityKind,
                       CalibrationTTLWriter._uri(cond["quantity_kind"])))
            if "lower" in cond:
                g.add((bnode, QUDT.lowerBound,
                       Literal(float(cond["lower"]), datatype=XSD.double)))
            if "upper" in cond:
                g.add((bnode, QUDT.upperBound,
                       Literal(float(cond["upper"]), datatype=XSD.double)))
            if "unit" in cond:
                g.add((bnode, QUDT.unit, CalibrationTTLWriter._uri(cond["unit"])))

        # DQV quality measurements (3 ensemble metrics)
        for m in data.get("dqv_metrics", []):
            meas_bnode = BNode()
            g.add((card_uri, DQV.hasQualityMeasurement, meas_bnode))
            g.add((meas_bnode, DQV.isMeasurementOf, CalibrationTTLWriter._uri(m["metric_uri"])))
            g.add((meas_bnode, DQV.value,
                   Literal(float(m["value"]), datatype=XSD.double)))

        # Identifiability flag
        if "identifiability_flag_m" in data:
            g.add((card_uri, DYN.hasIdentifiabilityFlag_M,
                   Literal(data["identifiability_flag_m"], datatype=XSD.string)))

        g.serialize(destination=str(path), format="turtle")
        logger.info(f"Wrote ensemble parameter card TTL: {path}")
        return path
