"""Tests for dynamat.models.calibration.io.ttl_writer.

``CalibrationTTLWriter`` is the canonical RDF emitter for
:class:`dyn:JCCalibrationActivity` + :class:`dyn:JCParameterCard`.
Pure-RDFLib + the shared :func:`rdf_core.create_quantity_value`
helper — no torch.  Tests cover:

- Constructor contract (ValueError when ``ontology_manager`` is
  None — the writer needs the namespace manager for prefix bindings
  + the graph for the SPARQL-driven hyperparameter schema lookup).
- ``_uri`` resolver: prefixed URIs / full URIs / bare names.
- ``_jc_param_qv`` QV BNode builder including NaN-uncertainty filter.
- ``_write_calibration_config`` measurement + assessment criteria.
- ``_write_bounds_links`` — an empty card URI writes no link.
- ``_write_applicability_condition`` — the condition's own property is
  the predicate; routes through
  ``rdf_core.create_bounds_quantity_value``: the bounds BNode is typed
  ``dyn:BoundsQuantityValue`` (the property's range, targeted by
  ``dyn:BoundsQuantityValueShape``) and never ``qudt:QuantityValue``
  (whose shape would demand a ``qudt:numericValue``); both endpoints
  are required and an inverted corridor raises.
- ``_write_dqv_measurement`` DQV BNode shape.
- ``_write_analysis_files``: extension → format / vis_type tables,
  caller overrides, and the unknown-extension fallback.
- ``_load_hyperparameter_schema`` schema cache: each method's schema
  is loaded once and reused.
- ``_resolve_choice_individual`` returns the matching URI or ``None``.
- Method dispatch in ``_write_hyperparameter_config``: unknown
  method warns + skips emission (graceful degradation contract).
- ``write_activity`` / ``write_parameter_card`` produce valid TTL
  with the documented type + property triples.
- ``edot_ref`` payload key emits a ``dyn:hasReferenceStrainRate``
  QV BNode on the card; absent key emits nothing (legacy payloads).
- ``JC_PARAM_MAP`` constant has the documented 5 JC parameters with
  ontology-property + quantity-kind + unit triples.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdflib import OWL, RDF, RDFS, XSD, Graph, Literal, Namespace, URIRef

from dynamat.ontology.card_digest import card_value_digest
from dynamat.ontology.payload_checksum import (
    VALUE_DIGEST, read_checksums, read_derivations, read_used_files, read_used_values,
)
from dynamat.models.calibration.io.ttl_writer import (
    JC_PARAM_MAP,
    CalibrationTTLWriter,
    _CONVERTER_OVERRIDES,
    _SCHEMA_SPECS,
    _XSD_DEFAULT_PY,
)


# ============================================================================
# Module-level constants
# ============================================================================

#: A commit for the tests that pin the code a run records.
TEST_COMMIT = "0123456789abcdef0123456789abcdef01234567"


class TestJCParamMap:
    """JC_PARAM_MAP: 5 JC parameters with ontology metadata."""

    def test_has_five_entries(self):
        assert len(JC_PARAM_MAP) == 5

    def test_keys_are_a_b_n_c_m(self):
        assert set(JC_PARAM_MAP.keys()) == {"A", "B", "n", "C", "m"}

    @pytest.mark.parametrize("param_name", list(JC_PARAM_MAP.keys()))
    def test_value_is_triple(self, param_name):
        value = JC_PARAM_MAP[param_name]
        assert isinstance(value, tuple)
        assert len(value) == 3

    def test_a_param_maps_to_yield_strength(self):
        prop, qk, unit = JC_PARAM_MAP["A"]
        assert prop == "hasJCYieldStrength"  # gray-zone JC subproperty
        assert unit == "unit:MegaPA"

    def test_b_param_maps_to_hardening_constant(self):
        prop, qk, unit = JC_PARAM_MAP["B"]
        assert prop == "hasHardeningConstant"

    def test_n_param_is_dimensionless(self):
        prop, qk, unit = JC_PARAM_MAP["n"]
        assert prop == "hasJCHardeningExponent"  # gray-zone JC subproperty
        assert unit == "unit:UNITLESS"


class TestSchemaSpecs:
    """_SCHEMA_SPECS registry: method label → schema spec."""

    def test_pinn_spec_present(self):
        assert "PINN" in _SCHEMA_SPECS

    def test_simplified_fit_spec_present(self):
        assert "SimplifiedFit" in _SCHEMA_SPECS

    def test_pinn_spec_has_has_seed_addendum(self):
        # PINN reuses hasSeed across two classes; can't carry a single
        # rdfs:domain so the spec lists it as a domain-free addendum.
        spec = _SCHEMA_SPECS["PINN"]
        assert "hasSeed" in spec.domain_free_fields


class TestXsdDefaultPy:

    def test_integer_maps_to_int(self):
        assert _XSD_DEFAULT_PY[XSD.integer] is int

    def test_double_maps_to_float(self):
        assert _XSD_DEFAULT_PY[XSD.double] is float

    def test_string_maps_to_str(self):
        assert _XSD_DEFAULT_PY[XSD.string] is str

    def test_boolean_maps_to_bool(self):
        assert _XSD_DEFAULT_PY[XSD.boolean] is bool


class TestConverterOverrides:
    """4 fields with non-default coercion."""

    def test_branch_dims_csv_joins(self):
        assert _CONVERTER_OVERRIDES["hasBranchDims"]([8, 16, 32]) == "8,16,32"

    def test_coupling_dims_csv_joins(self):
        assert _CONVERTER_OVERRIDES["hasCouplingDims"]([4, 8]) == "4,8"

    def test_coupling_dims_none_serializes_sentinel(self):
        # coupling_dims=None (pure separable) must write the literal
        # "none" so Fork/Continue restores None instead of the default.
        assert _CONVERTER_OVERRIDES["hasCouplingDims"](None) == "none"

    def test_sigmoid_corridor_low_picks_first(self):
        assert _CONVERTER_OVERRIDES["hasSigmoidCorridorLow"]([0.2, 0.8]) == 0.2

    def test_sigmoid_corridor_high_picks_second(self):
        assert _CONVERTER_OVERRIDES["hasSigmoidCorridorHigh"]([0.2, 0.8]) == 0.8


# ============================================================================
# Constructor
# ============================================================================

class TestConstruction:

    def test_requires_ontology_manager(self):
        with pytest.raises(ValueError):
            CalibrationTTLWriter(None)

    def test_stores_manager(self, ontology_manager):
        w = CalibrationTTLWriter(ontology_manager)
        assert w.om is ontology_manager

    def test_caches_namespace_manager(self, ontology_manager):
        w = CalibrationTTLWriter(ontology_manager)
        assert w._ns is ontology_manager.namespace_manager

    def test_schema_cache_starts_empty(self, ontology_manager):
        w = CalibrationTTLWriter(ontology_manager)
        assert w._schema_cache == {}


# Every calibration activity and card names its creator; the writer
# raises without one (review finding H8). ``dyn:User_Test`` is a
# placeholder URI: these tests read the TTL back, they do not validate it.
_CREATOR = "dyn:User_Test"


@pytest.fixture
def writer(ontology_manager):
    return CalibrationTTLWriter(ontology_manager)


# ============================================================================
# _uri resolver
# ============================================================================

class TestUriResolver:

    def test_prefixed_uri_resolves_to_full(self, writer):
        result = writer._uri("dyn:A356")
        assert isinstance(result, URIRef)
        assert str(result).endswith("#A356")

    def test_full_http_uri_passes_through(self, writer):
        full = "https://dynamat.utep.edu/ontology#A356"
        result = writer._uri(full)
        assert isinstance(result, URIRef)
        assert str(result) == full

    def test_bare_name_falls_back_to_dyn_namespace(self, writer):
        result = writer._uri("MyLocalName")
        assert isinstance(result, URIRef)
        # Bare names fall back to the default DYN namespace.
        assert str(result).endswith("#MyLocalName")


# ============================================================================
# _jc_param_qv
# ============================================================================

class TestJCParamQV:

    def test_emits_quantity_value_bnode(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        bnode = writer._jc_param_qv(g, 250.0, "unit:MegaPA",
                                     "qkdv:ForcePerArea", 5.0, role="Determined")
        # qudt:QuantityValue type triple is added by create_quantity_value,
        # with the value role the caller names.
        QUDT = writer._ns.QUDT
        types = list(g.objects(bnode, RDF.type))
        assert QUDT.QuantityValue in types
        assert writer._ns.DYN.DeterminedValue in types

    def test_role_is_required(self, writer):
        # The writer passes no property, so no entry role can stand in.
        g = Graph()
        with pytest.raises(TypeError):
            writer._jc_param_qv(g, 250.0, "unit:MegaPA", "qkdv:ForcePerArea", None)

    def test_numeric_value_triple_present(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        bnode = writer._jc_param_qv(g, 250.0, "unit:MegaPA",
                                     "qkdv:ForcePerArea", None, role="Determined")
        QUDT = writer._ns.QUDT
        values = list(g.objects(bnode, QUDT.numericValue))
        assert len(values) == 1
        assert float(values[0]) == pytest.approx(250.0, rel=1e-9)

    def test_uncertainty_emitted_when_supplied(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        bnode = writer._jc_param_qv(g, 250.0, "unit:MegaPA",
                                     "qkdv:ForcePerArea", 5.0, role="Determined")
        QUDT = writer._ns.QUDT
        unc = list(g.objects(bnode, QUDT.standardUncertainty))
        assert len(unc) == 1
        assert float(unc[0]) == pytest.approx(5.0, rel=1e-9)

    def test_nan_uncertainty_is_filtered(self, writer):
        # Documented: NaN would serialise as the literal "NaN" — filter it.
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        bnode = writer._jc_param_qv(g, 250.0, "unit:MegaPA",
                                     "qkdv:ForcePerArea", math.nan, role="Determined")
        QUDT = writer._ns.QUDT
        unc = list(g.objects(bnode, QUDT.standardUncertainty))
        assert unc == []

    def test_none_uncertainty_omitted(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        bnode = writer._jc_param_qv(g, 250.0, "unit:MegaPA",
                                     "qkdv:ForcePerArea", None, role="Determined")
        QUDT = writer._ns.QUDT
        unc = list(g.objects(bnode, QUDT.standardUncertainty))
        assert unc == []


# ============================================================================
# _write_calibration_config
# ============================================================================

class TestWriteCalibrationConfig:

    def test_emits_measurement_criteria(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = {
            "quality_measurement_criteria": {
                "dyn:Metric_FBC_Plateau": (">=", 0.9),
            },
        }
        writer._write_calibration_config(g, activity, cfg)

        # Activity should have one hasCalibrationConfig BNode.
        config_bnodes = list(g.objects(activity, DYN.hasCalibrationConfig))
        assert len(config_bnodes) == 1
        # Config BNode should have one hasMeasurementCriterion BNode.
        crits = list(g.objects(config_bnodes[0], DYN.hasMeasurementCriterion))
        assert len(crits) == 1
        # Criterion should have a hasMetric URI and hasThreshold literal.
        metric = list(g.objects(crits[0], DYN.hasMetric))[0]
        threshold = list(g.objects(crits[0], DYN.hasThreshold))[0]
        assert str(metric).endswith("Metric_FBC_Plateau")
        assert float(threshold) == pytest.approx(0.9, rel=1e-9)

    def test_emits_specimen_batch_filter(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = {"batch_uris": ["dyn:BatchA", "dyn:BatchB"]}
        writer._write_calibration_config(g, activity, cfg)

        config_bnode = list(g.objects(activity, DYN.hasCalibrationConfig))[0]
        batches = list(g.objects(config_bnode, DYN.hasSpecimenBatchFilter))
        assert {str(b) for b in batches} == {str(DYN.BatchA), str(DYN.BatchB)}

    def test_absent_batch_filter_emits_no_triple(self, writer):
        # No filter is how "every batch for this material" is recorded —
        # the loader reads a missing predicate and an empty list the same
        # way, so the writer must not emit a placeholder.
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        writer._write_calibration_config(g, activity, {"batch_uris": []})

        config_bnode = list(g.objects(activity, DYN.hasCalibrationConfig))[0]
        assert list(g.objects(config_bnode, DYN.hasSpecimenBatchFilter)) == []

    def test_emits_forward_checkpoint_tag(self, writer):
        """dyn:hasForwardCheckpoint round-trips through the generic
        _CFG_PROPERTY_TYPES loop — Page 10 pins the short tag of the
        checkpoint the MAT_224 export evaluated (run 014's best_data
        was degenerate while final was the monotone surface, so the
        card must record which one shipped)."""
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = {f"{DYN}hasForwardCheckpoint": "final"}
        writer._write_calibration_config(g, activity, cfg)

        config_bnode = list(g.objects(activity, DYN.hasCalibrationConfig))[0]
        vals = list(g.objects(config_bnode, DYN.hasForwardCheckpoint))
        assert [str(v) for v in vals] == ["final"]

    def test_emits_export_snapshot_tag(self, writer):
        """dyn:hasExportSnapshot round-trips through the generic
        _CFG_PROPERTY_TYPES loop — the Export page pins the stage the
        run's derived artefacts (card head, SE, assessment, surfaces)
        were re-derived from, closing the 058/059 split where a
        best_clean surrogate shipped beside a final-epoch card."""
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = {f"{DYN}hasExportSnapshot": "best_clean"}
        writer._write_calibration_config(g, activity, cfg)

        config_bnode = list(g.objects(activity, DYN.hasCalibrationConfig))[0]
        vals = list(g.objects(config_bnode, DYN.hasExportSnapshot))
        assert [str(v) for v in vals] == ["best_clean"]

    def test_emits_surface_tstar_ref(self, writer):
        """dyn:hasSurfaceTstarRef round-trips through the generic
        _CFG_PROPERTY_TYPES loop — the OOD page pins the T* the
        surface CSVs are sliced at, so a reloaded run reopens on it
        and the export records which temperature its surfaces mean."""
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = {f"{DYN}hasSurfaceTstarRef": 0.04}
        writer._write_calibration_config(g, activity, cfg)

        config_bnode = list(g.objects(activity, DYN.hasCalibrationConfig))[0]
        vals = list(g.objects(config_bnode, DYN.hasSurfaceTstarRef))
        assert [float(v) for v in vals] == [0.04]

    def test_empty_config_still_emits_bnode(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        writer._write_calibration_config(g, activity, {})

        # Empty config still produces a typed BNode with no children.
        config_bnodes = list(g.objects(activity, DYN.hasCalibrationConfig))
        assert len(config_bnodes) == 1
        assert (config_bnodes[0], RDF.type, DYN.CalibrationConfig) in g


# ============================================================================
# _write_applicability_condition
# ============================================================================

class TestWriteApplicabilityCondition:

    def test_bnode_is_typed_bounds_quantity_value(self, writer):
        # The corridor carries rdf:type dyn:BoundsQuantityValue (a sibling
        # of qudt:QuantityValue) and NOT qudt:QuantityValue: that type
        # would trigger dyn:QuantityValueShape and produce a
        # "QuantityValue must have exactly one qudt:numericValue" violation.
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        card = DYN["TestCard"]
        cond = {
            "property": "dyn:hasApplicableStrainRange",
            "quantity_kind": "qkdv:DimensionlessRatio",
            "lower": 0.0,
            "upper": 0.5,
            "unit": "unit:UNITLESS",
        }
        writer._write_applicability_condition(g, card, cond)

        bnodes = list(g.objects(card, DYN.hasApplicableStrainRange))
        # The sub-property only: it says what the range is of.
        assert not list(g.objects(card, DYN.hasApplicabilityCondition))
        assert len(bnodes) == 1
        types = set(g.objects(bnodes[0], RDF.type))
        # The span of the calibration data: a determined value.
        assert types == {DYN.BoundsQuantityValue, DYN.DeterminedValue}
        assert writer._ns.QUDT.QuantityValue not in types

    def test_bounds_triples_emitted(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        QUDT = writer._ns.QUDT
        card = DYN["TestCard"]
        cond = {"property": "dyn:hasApplicableTstarRange", "lower": 0.0, "upper": 0.5}
        writer._write_applicability_condition(g, card, cond)

        bnode = list(g.objects(card, DYN.hasApplicableTstarRange))[0]
        lower = list(g.objects(bnode, QUDT.lowerBound))[0]
        upper = list(g.objects(bnode, QUDT.upperBound))[0]
        assert float(lower) == 0.0
        assert float(upper) == pytest.approx(0.5, rel=1e-9)

    def test_unit_and_quantity_kind_resolved(self, writer):
        """Prefixed unit / kind strings land as URIs via the shared writer."""
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        QUDT = writer._ns.QUDT
        card = DYN["TestCard"]
        cond = {
            "property": "dyn:hasApplicableStrainRange",
            "quantity_kind": "qkdv:DimensionlessRatio",
            "lower": 0.0,
            "upper": 0.5,
            "unit": "unit:UNITLESS",
        }
        writer._write_applicability_condition(g, card, cond)
        bnode = list(g.objects(card, DYN.hasApplicableStrainRange))[0]
        assert g.value(bnode, QUDT.unit) == writer._ns.resolve_prefixed_uri("unit:UNITLESS")
        assert g.value(bnode, QUDT.hasQuantityKind) == writer._ns.resolve_prefixed_uri("qkdv:DimensionlessRatio")

    def test_inverted_corridor_raises(self, writer):
        """The shared writer's ``lower < upper`` guard applies here too."""
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        card = writer._ns.DYN["TestCard"]
        with pytest.raises(ValueError):
            writer._write_applicability_condition(
                g, card, {"property": "dyn:hasApplicableStrainRange", "lower": 0.5, "upper": 0.5})
        assert len(g) == 0

    @pytest.mark.parametrize("cond", [
        {"property": "dyn:hasApplicableStrainRange", "lower": 0.0},
        {"lower": 0.0, "upper": 0.5},
    ])
    def test_missing_endpoint_or_property_raises(self, writer, cond):
        """A caller bug: the shape requires both ends, a reader the quantity."""
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        card = writer._ns.DYN["TestCard"]
        with pytest.raises(KeyError):
            writer._write_applicability_condition(g, card, cond)


# ============================================================================
# _write_dqv_measurement
# ============================================================================

class TestWriteDqvMeasurement:

    def test_emits_dqv_measurement_bnode(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        DQV = writer._ns.DQV
        card = DYN["TestCard"]
        m = {"metric_uri": "dyn:RMSEMetric", "value": 12.5}
        writer._write_dqv_measurement(g, card, m)

        bnodes = list(g.objects(card, DQV.hasQualityMeasurement))
        assert len(bnodes) == 1
        # isMeasurementOf points at the metric URI.
        metric = list(g.objects(bnodes[0], DQV.isMeasurementOf))[0]
        assert str(metric).endswith("RMSEMetric")
        # value carries the numeric value.
        value = list(g.objects(bnodes[0], DQV.value))[0]
        assert float(value) == pytest.approx(12.5, rel=1e-9)
        # A fit measurement names no tests: it is over the training set.
        assert g.value(bnodes[0], DQV.computedOn) is None

    def test_a_validation_measurement_names_its_set(self, writer):
        g = Graph()
        DYN, DQV = writer._ns.DYN, writer._ns.DQV
        writer._write_dqv_measurement(g, DYN["TestCard"], {
            "metric_uri": "dyn:RMSEMetric", "value": 9.0,
            "computed_on": "dyn:Run_001_ValidationSet",
        })
        meas = g.value(DYN["TestCard"], DQV.hasQualityMeasurement)
        assert g.value(meas, DQV.computedOn) == DYN["Run_001_ValidationSet"]


class TestWriteValidationMeasurements:
    """The card's values over its run's validation set (H34)."""

    @staticmethod
    def _card(writer, tmp_path, **extra):
        out = tmp_path / "card.ttl"
        writer.write_parameter_card({
            "created_by": _CREATOR, "card_id": "JCPINN_SS316_001_CalibCard",
            "material_uri": "dyn:SS316",
            "dqv_metrics": [{"metric_uri": "dyn:RMSEMetric", "value": 20.0}],
            **extra,
        }, out)
        return Graph().parse(str(out), format="turtle")

    def test_each_value_is_computed_on_the_runs_set(self, writer, tmp_path):
        g = self._card(
            writer, tmp_path, activity_uri="dyn:JCPINN_SS316_001_CalibActivity",
            validation_summary={"RMSE_median": 35.0, "RMSE_iqr": 4.0, "n_tests": 3},
        )
        DYN, DQV = writer._ns.DYN, writer._ns.DQV
        by_set = {
            g.value(m, DQV.computedOn): float(g.value(m, DQV.value))
            for m in g.objects(DYN["JCPINN_SS316_001_CalibCard"], DQV.hasQualityMeasurement)
        }
        assert by_set == {None: 20.0, DYN["JCPINN_SS316_001_ValidationSet"]: 35.0}

    def test_nothing_held_out_nothing_written(self, writer, tmp_path):
        g = self._card(writer, tmp_path, activity_uri="dyn:JCPINN_SS316_001_CalibActivity")
        DQV = writer._ns.DQV
        assert not list(g.subjects(DQV.computedOn, None))

    def test_no_activity_no_set_to_name(self, writer, tmp_path):
        g = self._card(writer, tmp_path, validation_summary={"RMSE_median": 35.0})
        DQV = writer._ns.DQV
        assert not list(g.subjects(DQV.computedOn, None))


# ============================================================================
# _write_analysis_files
# ============================================================================

class TestWriteAnalysisFiles:

    def test_emits_analysis_file_bnode(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        files = [{"uri": "TestFile_A", "label": "Test A", "path": "/tmp/a.ttl"}]
        writer._write_analysis_files(g, activity, files)

        # Should attach via dyn:hasAnalysisFile to a typed AnalysisFile URI.
        attached = list(g.objects(activity, DYN.hasAnalysisFile))
        assert len(attached) == 1
        assert (attached[0], RDF.type, DYN.AnalysisFile) in g

    def test_format_derived_from_ttl_extension(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        files = [{"uri": "F1", "path": "/x/y.ttl"}]
        writer._write_analysis_files(g, activity, files)

        af = list(g.objects(activity, DYN.hasAnalysisFile))[0]
        fmt = list(g.objects(af, DYN.hasFileFormat))[0]
        assert str(fmt) == "turtle"

    def test_format_derived_from_json_extension(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        files = [{"uri": "F1", "path": "/x/y.json"}]
        writer._write_analysis_files(g, activity, files)

        af = list(g.objects(activity, DYN.hasAnalysisFile))[0]
        fmt = list(g.objects(af, DYN.hasFileFormat))[0]
        assert str(fmt) == "json"

    def test_unknown_extension_falls_back_to_unknown(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        files = [{"uri": "F1", "path": "/x/y.xyz"}]
        writer._write_analysis_files(g, activity, files)

        af = list(g.objects(activity, DYN.hasAnalysisFile))[0]
        fmt = list(g.objects(af, DYN.hasFileFormat))[0]
        # Required SHACL property (sh:minCount 1) — never omitted.
        assert str(fmt) == "unknown"

    def test_caller_format_overrides_extension_derivation(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        files = [{"uri": "F1", "path": "/x/y.ttl", "format": "custom-tag"}]
        writer._write_analysis_files(g, activity, files)

        af = list(g.objects(activity, DYN.hasAnalysisFile))[0]
        fmt = list(g.objects(af, DYN.hasFileFormat))[0]
        assert str(fmt) == "custom-tag"

    def test_vis_type_resolves_to_iri_not_literal(self, writer):
        # Documented SHACL constraint: gui:hasVisualizationType requires
        # sh:nodeKind sh:IRI; inline string literal would fail validation.
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        GUI = writer._ns.GUI
        activity = DYN["TestActivity"]
        files = [{"uri": "F1", "path": "/x/y.csv", "vis_type": "table"}]
        writer._write_analysis_files(g, activity, files)

        af = list(g.objects(activity, DYN.hasAnalysisFile))[0]
        vis = list(g.objects(af, GUI.hasVisualizationType))[0]
        assert isinstance(vis, URIRef)
        assert str(vis).endswith("VisualizationType_Table")

    def test_vis_type_defaults_from_extension(self, writer):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        GUI = writer._ns.GUI
        activity = DYN["TestActivity"]
        # CSV path with no explicit vis_type → defaults to "table" → Table individual.
        files = [{"uri": "F1", "path": "/x/y.csv"}]
        writer._write_analysis_files(g, activity, files)

        af = list(g.objects(activity, DYN.hasAnalysisFile))[0]
        vis = list(g.objects(af, GUI.hasVisualizationType))[0]
        assert str(vis).endswith("VisualizationType_Table")

    def test_path_label_optional(self, writer):
        # Without 'label' or 'path', neither triple is emitted.
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        files = [{"uri": "F1"}]
        writer._write_analysis_files(g, activity, files)

        af = list(g.objects(activity, DYN.hasAnalysisFile))[0]
        assert list(g.objects(af, RDFS.label)) == []
        assert list(g.objects(af, DYN.hasFilePath)) == []


# ============================================================================
# _load_hyperparameter_schema — caching
# ============================================================================

class TestSchemaCache:

    def test_pinn_schema_loads_non_empty(self, writer):
        rows = writer._load_hyperparameter_schema(_SCHEMA_SPECS["PINN"])
        assert len(rows) > 0

    def test_each_row_is_three_tuple(self, writer):
        rows = writer._load_hyperparameter_schema(_SCHEMA_SPECS["PINN"])
        for row in rows:
            assert len(row) == 3
            local, field, rng = row
            assert isinstance(local, str)
            assert isinstance(field, str)
            assert isinstance(rng, URIRef)

    def test_rows_are_sorted_by_local_name(self, writer):
        rows = writer._load_hyperparameter_schema(_SCHEMA_SPECS["PINN"])
        locals_ = [r[0] for r in rows]
        assert locals_ == sorted(locals_)

    def test_pinn_schema_includes_has_seed_addendum(self, writer):
        # spec.domain_free_fields = ("hasSeed",)
        rows = writer._load_hyperparameter_schema(_SCHEMA_SPECS["PINN"])
        local_names = [r[0] for r in rows]
        assert "hasSeed" in local_names

    def test_cache_reused_on_second_call(self, writer):
        first = writer._load_hyperparameter_schema(_SCHEMA_SPECS["PINN"])
        second = writer._load_hyperparameter_schema(_SCHEMA_SPECS["PINN"])
        # Same list object — cache returned the cached reference.
        assert first is second


# ============================================================================
# _write_hyperparameter_config dispatch
# ============================================================================

class TestHyperparameterConfigDispatch:

    def test_unknown_method_warns_and_skips(self, writer, caplog):
        import logging
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        with caplog.at_level(logging.WARNING):
            writer._write_hyperparameter_config(
                g, activity, SimpleNamespace(), method="UnknownMethod",
            )
        # No BNode emitted for unknown method.
        attached = list(g.objects(activity, DYN.hasHyperparameterConfig))
        assert attached == []
        # Warning logged about missing schema.
        assert any(
            "UnknownMethod" in r.message for r in caplog.records
        )

    def test_elastic_cap_training_emits_boolean_via_schema(self, writer):
        """dyn:hasElasticCapTraining rides the ontology-driven schema as a
        typed boolean literal — same generic path as hasAnchorBranches."""
        from rdflib import Literal

        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = TrainingConfig(elastic_cap_training=True)
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        bnode = next(g.objects(activity, DYN.hasHyperparameterConfig))
        vals = list(g.objects(bnode, DYN.hasElasticCapTraining))
        assert vals == [Literal(True)]

    def test_fixed_params_emit_as_string_via_schema(self, writer):
        """dyn:hasFixedParameters rides the ontology-driven schema —
        the dict serializes through the _CONVERTER_OVERRIDES entry as
        the semicolon-separated string the loader's parse side reads.
        None (default) is skipped: absence = all trainable."""
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = TrainingConfig(fixed_params={"A": 575.0, "m": 1.0})
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        bnode = next(g.objects(activity, DYN.hasHyperparameterConfig))
        vals = [str(v) for v in g.objects(bnode, DYN.hasFixedParameters)]
        assert vals == ["A=575.0;m=1.0"]

    def test_fixed_params_none_is_skipped(self, writer):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        writer._write_hyperparameter_config(
            g, activity, TrainingConfig(), method="PINN",
        )
        bnode = next(g.objects(activity, DYN.hasHyperparameterConfig))
        assert list(g.objects(bnode, DYN.hasFixedParameters)) == []

    def test_coupling_dims_none_survives_none_skip(self, writer):
        """coupling_dims=None is an authored value (pure separable) and
        must emit the "none" sentinel — the generic None-skip for
        partial configs dropped it on run 014's activity card, breaking
        the Fork restore (absence re-defaults to (16, 16))."""
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = TrainingConfig(coupling_dims=None)
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        bnode = next(g.objects(activity, DYN.hasHyperparameterConfig))
        vals = list(g.objects(bnode, DYN.hasCouplingDims))
        assert [str(v) for v in vals] == ["none"]


# ============================================================================
# write_parameter_card — end-to-end
# ============================================================================

class TestWriteParameterCard:

    def test_returns_same_path(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_A356_seed42",
            "material_uri": "dyn:A356",
            "seed": 42,
        }
        result = writer.write_parameter_card(data, out)
        assert result is out
        assert out.exists()

    def test_card_is_typed(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "TestCard_1", "material_uri": "dyn:A356"}
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["TestCard_1"]
        assert (card_uri, RDF.type, DYN.JCParameterCard) in g
        assert (card_uri, RDF.type, OWL.NamedIndividual) in g

    def test_jc_params_emit_as_qv_bnodes(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_2",
            "material_uri": "dyn:A356",
            "jc_params": {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
            "standard_errors": {"A": 5.0, "B": 2.0, "n": 0.01, "C": 0.001, "m": 0.02},
        }
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        QUDT = writer._ns.QUDT
        card_uri = DYN["TestCard_2"]
        # All five JC params point at QV BNodes.
        for param_name, (ont_prop, _qk, _unit) in JC_PARAM_MAP.items():
            qv = list(g.objects(card_uri, DYN[ont_prop]))
            assert len(qv) == 1, f"Missing QV for {param_name}"

    def test_is_active_defaults_to_true(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "TestCard_3", "material_uri": "dyn:A356"}
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["TestCard_3"]
        is_active = list(g.objects(card_uri, DYN.isActive))[0]
        assert bool(is_active) is True

    def test_identifiability_flag_emitted_when_supplied(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_4",
            "material_uri": "dyn:A356",
            "identifiability_flag_m": "High",
        }
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["TestCard_4"]
        flag = list(g.objects(card_uri, DYN.hasIdentifiabilityFlag_M))[0]
        assert str(flag) == "High"

    def test_per_param_identifiability_flag_on_qv(self, writer, tmp_path):
        # Each fitted parameter's QV BNode carries dyn:hasIdentifiabilityFlag.
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_ident",
            "material_uri": "dyn:A356",
            "jc_params": {"A": 350.0, "C": 0.02},
            "identifiability_flags": {"A": "identified", "C": "unidentifiable"},
        }
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        QUDT = Namespace("http://qudt.org/schema/qudt/")
        card_uri = DYN["TestCard_ident"]
        # A -> hasJCYieldStrength QV; C -> hasStrainRateCoefficient QV.
        a_qv = list(g.objects(card_uri, DYN.hasJCYieldStrength))[0]
        c_qv = list(g.objects(card_uri, DYN.hasStrainRateCoefficient))[0]
        assert str(list(g.objects(a_qv, DYN.hasIdentifiabilityFlag))[0]) == "identified"
        assert str(list(g.objects(c_qv, DYN.hasIdentifiabilityFlag))[0]) == "unidentifiable"
        # The QV still carries its numeric value (flag is additive).
        assert list(g.objects(a_qv, QUDT.numericValue))

    def test_surface_profile_link_emitted_when_supplied(self, writer, tmp_path):
        # The card names the profile whose thresholds produced its
        # surface-gate verdict (dyn:usedSurfaceProfile).
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_profile",
            "material_uri": "dyn:SS316",
            "surface_profile_uri": "dyn:ZASurfaceProfile_2026_08_14",
        }
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["TestCard_profile"]
        assert list(g.objects(card_uri, DYN.usedSurfaceProfile)) == [
            DYN["ZASurfaceProfile_2026_08_14"]
        ]

    def test_absent_surface_profile_emits_no_link(self, writer, tmp_path):
        # Fit cards and gate-unknown runs carry no profile claim: both
        # the missing key and the writer-side empty-string default must
        # stay silent.
        DYN = writer._ns.DYN
        for suffix, data in (
            ("missing", {"created_by": _CREATOR, "card_id": "TestCard_noprof1",
                         "material_uri": "dyn:SS316"}),
            ("empty", {"created_by": _CREATOR, "card_id": "TestCard_noprof2",
                       "material_uri": "dyn:SS316",
                       "surface_profile_uri": ""}),
        ):
            out = tmp_path / f"card_{suffix}.ttl"
            writer.write_parameter_card(data, out)
            g = Graph()
            g.parse(str(out), format="turtle")
            assert not list(g.objects(DYN[data["card_id"]],
                                      DYN.usedSurfaceProfile))


class TestWriteZAParameterCard:
    """P6: a ZA model on the payload makes the writer emit a
    dyn:ZAParameterCard with the ZA per-parameter predicates."""

    def test_za_card_type_and_predicates(self, writer, tmp_path):
        from dynamat.models.constitutive import get_model

        out = tmp_path / "za_card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestZACard_1",
            "material_uri": "dyn:SS316",
            "model": get_model("zerilli_armstrong_fcc"),
            "jc_params": {"C1": 120.0, "C2": 400.0, "C3": 0.002,
                          "C4": 0.0003, "C5": 80.0, "m": 0.45},
        }
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["TestZACard_1"]
        # ZA card RDF class (not JC).
        assert (card_uri, RDF.type, DYN.ZAParameterCard) in g
        assert (card_uri, RDF.type, DYN.JCParameterCard) not in g
        # Each ZA param emits a QV BNode under its ZA predicate.
        assert len(list(g.objects(card_uri, DYN.hasZAYieldStrength))) == 1  # C1
        assert len(list(g.objects(card_uri, DYN.hasZA_C2))) == 1
        assert len(list(g.objects(card_uri, DYN.hasZA_C3))) == 1
        assert len(list(g.objects(card_uri, DYN.hasZAHardeningExponent))) == 1  # m
        # No JC-only predicates leaked in.
        assert len(list(g.objects(card_uri, DYN.hasJCYieldStrength))) == 0

    def test_mat224_tables_emit_typed_link(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_M",
            "material_uri": "dyn:A356",
            "mat224_tables": [
                {
                    "uri": "TestCard_M_MAT224_1000s",
                    "label": "MAT_224 load curve at 1000/s",
                    "path": "mat224/load_curve_1000s.csv",
                },
                {
                    "uri": "TestCard_M_MAT224_Table1",
                    "label": "MAT_224 consolidated table",
                    "path": "mat224/mat224_table1.csv",
                },
            ],
        }
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["TestCard_M"]

        # Card → MAT224Table individuals via dyn:hasMAT224Table.
        mat_uris = sorted(str(u) for u in g.objects(card_uri, DYN.hasMAT224Table))
        assert len(mat_uris) == 2

        # Each is typed as dyn:MAT224Table + owl:NamedIndividual.
        for uri_str in mat_uris:
            mat = type(card_uri)(uri_str)
            assert (mat, RDF.type, DYN.MAT224Table) in g
            assert (mat, RDF.type, OWL.NamedIndividual) in g
            # File path triple present.
            paths = list(g.objects(mat, DYN.hasFilePath))
            assert len(paths) == 1
            # File format auto-derived from extension.
            fmts = list(g.objects(mat, DYN.hasFileFormat))
            assert len(fmts) == 1
            assert str(fmts[0]) == "csv"

    def test_mat224_tables_empty_emits_no_triples(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_NoMat",
            "material_uri": "dyn:A356",
            "mat224_tables": [],
        }
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["TestCard_NoMat"]
        # No hasMAT224Table edges when the list is empty.
        assert list(g.objects(card_uri, DYN.hasMAT224Table)) == []

    def test_mat224_tables_default_to_empty_when_omitted(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        # No "mat224_tables" key at all — writer must default to empty.
        data = {"created_by": _CREATOR, "card_id": "TestCard_Default", "material_uri": "dyn:A356"}
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card_uri = DYN["TestCard_Default"]
        assert list(g.objects(card_uri, DYN.hasMAT224Table)) == []


class TestWriteParameterCardReferenceStrainRate:
    """``edot_ref`` in the payload emits a ``dyn:hasReferenceStrainRate``
    QV BNode (numericValue + unit:PER-SEC + qkdv:StrainRate) so the
    fitted C travels with its reference-rate convention."""

    def test_edot_ref_emits_qv_bnode(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_EdotRef",
            "material_uri": "dyn:SS316",
            "jc_params": {"A": 622.0, "B": 1457.0, "n": 0.82, "C": 0.062, "m": 1.0},
            "edot_ref": 2000.0,
        }
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        QUDT = writer._ns.QUDT
        card_uri = DYN["TestCard_EdotRef"]
        qvs = list(g.objects(card_uri, DYN.hasReferenceStrainRate))
        assert len(qvs) == 1
        value = list(g.objects(qvs[0], QUDT.numericValue))[0]
        assert float(value) == pytest.approx(2000.0, rel=1e-9)
        unit = list(g.objects(qvs[0], QUDT.unit))[0]
        assert str(unit).endswith("PER-SEC")
        qk = list(g.objects(qvs[0], QUDT.hasQuantityKind))[0]
        assert str(qk).endswith("StrainRate")

    def test_absent_edot_ref_emits_nothing(self, writer, tmp_path):
        # Legacy payloads without the key stay valid — no triple.
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "TestCard_NoEdotRef", "material_uri": "dyn:A356"}
        writer.write_parameter_card(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        assert list(
            g.objects(DYN["TestCard_NoEdotRef"], DYN.hasReferenceStrainRate)
        ) == []


class TestWriteParameterCardParentLink:

    def test_parent_card_uri_emits_was_derived_from(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR,
            "card_id": "TestCard_Fork",
            "material_uri": "dyn:A356",
            "parent_card_uri": "dyn:TestCard_Parent",
        }
        writer.write_parameter_card(data, out)
        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        card = DYN["TestCard_Fork"]
        parents = list(g.objects(card, PROV.wasDerivedFrom))
        assert len(parents) == 1
        assert str(parents[0]) == str(DYN["TestCard_Parent"])

    def test_no_parent_card_uri_no_was_derived_from(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        data = {"created_by": _CREATOR, "card_id": "TestCard_Fresh", "material_uri": "dyn:A356"}
        writer.write_parameter_card(data, out)
        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        assert list(g.objects(DYN["TestCard_Fresh"], PROV.wasDerivedFrom)) == []

    def test_parent_checksum_qualifies_the_derivation(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        writer.write_parameter_card(
            {"created_by": _CREATOR, "card_id": "TestCard_Fork", "material_uri": "dyn:A356",
             "parent_card_uri": "dyn:TestCard_Parent", "parent_card_digest": "ab" * 32}, out)
        g = Graph().parse(out, format="turtle")
        DYN, PROV = writer._ns.DYN, writer._ns.PROV
        card = DYN["TestCard_Fork"]
        assert (card, PROV.wasDerivedFrom, DYN["TestCard_Parent"]) in g
        assert read_derivations(g, card) == {str(DYN["TestCard_Parent"]): "ab" * 32}

    def test_parent_without_checksum_is_derived_from_only(self, writer, tmp_path):
        # A parent read before cards had checksums: the link, no claim on its values.
        out = tmp_path / "card.ttl"
        writer.write_parameter_card(
            {"created_by": _CREATOR, "card_id": "TestCard_Fork", "material_uri": "dyn:A356",
             "parent_card_uri": "dyn:TestCard_Parent", "parent_card_digest": None}, out)
        g = Graph().parse(out, format="turtle")
        DYN, PROV = writer._ns.DYN, writer._ns.PROV
        card = DYN["TestCard_Fork"]
        assert (card, PROV.wasDerivedFrom, DYN["TestCard_Parent"]) in g
        assert read_derivations(g, card) == {}
        assert not list(g.objects(card, PROV.qualifiedDerivation))


class TestWriteParameterCardValueChecksum:
    """Every card carries the checksum of its values (``dyn:SHA256_ValueDigest``)."""

    def test_card_carries_the_checksum_of_its_values(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        writer.write_parameter_card(
            {"created_by": _CREATOR, "card_id": "TestCard_Sum", "material_uri": "dyn:A356",
             "jc_params": {"A": 250.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
             "standard_errors": {"A": 5.0}, "edot_ref": 1.0}, out)
        g = Graph().parse(out, format="turtle")
        card = writer._ns.DYN["TestCard_Sum"]
        digest = card_value_digest(g, card)
        assert digest is not None
        assert read_checksums(g, card, VALUE_DIGEST) == {digest}

    def test_a_card_without_values_has_none(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        writer.write_parameter_card(
            {"created_by": _CREATOR, "card_id": "TestCard_Empty", "material_uri": "dyn:A356"}, out)
        g = Graph().parse(out, format="turtle")
        assert read_checksums(g, writer._ns.DYN["TestCard_Empty"], VALUE_DIGEST) == frozenset()


# ============================================================================
# write_activity — end-to-end (no training_config to stay torch-free)
# ============================================================================

class TestWriteActivity:

    def test_files_used_tests_and_analyses_informed_by(self, writer, ontology_manager, tmp_path):
        """The file is an input, the test and its analysis are activities; the gate takes it."""
        from dynamat.ontology.input_contract import get_cached_contract
        from dynamat.ontology.payload_checksum import read_used_files

        files = {
            "https://dynamat.utep.edu/ontology#DYNML_A356_0001_SHPBTest_processed_csv_aaaaaaaa": "a" * 64}
        test, analysis = "DYNML_A356_0001_SHPBTest", "DYNML_A356_0001_SHPBTest_Analysis_20261219T101500"
        out = tmp_path / "activity.ttl"
        writer.write_activity({
            "created_by": _CREATOR, "activity_id": "TestActivity_Files", "method": "PINN",
            "test_uris": [f"dyn:{test}"], "used_files": files,
            "analyses": {str(writer._ns.DYN[test]): str(writer._ns.DYN[analysis])}}, out)
        g = Graph().parse(out, format="turtle")
        DYN, PROV = writer._ns.DYN, writer._ns.PROV
        activity = DYN["TestActivity_Files"]
        assert [str(o) for o in g.objects(activity, PROV.used)] == list(files)
        assert set(g.objects(activity, PROV.wasInformedBy)) == {DYN[test], DYN[analysis]}
        assert read_used_files(g, activity) == files
        report = get_cached_contract(ontology_manager).validate_graph(g, merge_ontology=False)
        assert not [v for v in report.violations
                    if any(word in str(v.message) for word in ("hecksum", "Usage", "names at least one SHPB test"))]

    def test_run_without_a_test_is_refused(self, writer, ontology_manager, tmp_path):
        from dynamat.ontology.input_contract import get_cached_contract

        out = tmp_path / "activity.ttl"
        writer.write_activity({
            "created_by": _CREATOR, "activity_id": "TestActivity_NoTest", "method": "PINN",
            "test_uris": []}, out)
        report = get_cached_contract(ontology_manager).validate_graph(
            Graph().parse(out, format="turtle"), merge_ontology=False)
        assert [v for v in report.violations if "names at least one SHPB test" in str(v.message)]

    def test_returns_same_path(self, writer, tmp_path):
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "TestActivity_1",
            "method": "PINN",
            "seed": 42,
            "timestamp": "2026-05-19T00:00:00",
        }
        result = writer.write_activity(data, out)
        assert result is out
        assert out.exists()

    def test_activity_is_typed(self, writer, tmp_path):
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR, "activity_id": "TestActivity_2", "method": "PINN"}
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["TestActivity_2"]
        assert (act, RDF.type, DYN.JCCalibrationActivity) in g

    def test_method_emits_individual_uri_not_literal(self, writer, tmp_path):
        # Documented: dyn:hasMethod takes a CalibrationMethod individual URI
        # (sh:class constraint), not a string literal.
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR, "activity_id": "TestActivity_3", "method": "PINN"}
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["TestActivity_3"]
        method = list(g.objects(act, DYN.hasMethod))[0]
        assert isinstance(method, URIRef)
        assert str(method) == str(DYN.PINN)

    def test_seed_NOT_emitted_on_activity(self, writer, tmp_path):
        """dyn:hasSeed lives on card + hyperparameter config, never on activity.

        Three-place repetition was redundant — the activity's role is
        provenance, not config storage.  Card carries the seed
        informationally (which seed produced this card) and the
        PINNHyperparameterConfig BNode carries it for reproducibility
        (the trainer reads it back from there).
        """
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR, "activity_id": "TestActivity_4", "method": "PINN", "seed": 17}
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["TestActivity_4"]
        assert list(g.objects(act, DYN.hasSeed)) == []

    def test_test_uris_emit_as_informed_by(self, writer, tmp_path):
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "TestActivity_5",
            "method": "PINN",
            "test_uris": ["dyn:Test_001", "dyn:Test_002"],
        }
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        act = DYN["TestActivity_5"]
        assert set(g.objects(act, PROV.wasInformedBy)) == {DYN.Test_001, DYN.Test_002}
        assert list(g.objects(act, PROV.used)) == []

    def test_start_time_required(self, writer, tmp_path):
        # SHACL requires prov:startedAtTime; the writer auto-supplies
        # datetime.now().isoformat() when the caller omits it.
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR, "activity_id": "TestActivity_6", "method": "PINN"}
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        act = DYN["TestActivity_6"]
        starts = list(g.objects(act, PROV.startedAtTime))
        assert len(starts) == 1

    def test_end_time_emitted_when_supplied(self, writer, tmp_path):
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "TestActivity_7",
            "method": "PINN",
            "timestamp": "2026-05-19T00:00:00",
            "end_timestamp": "2026-05-19T01:00:00",
        }
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        act = DYN["TestActivity_7"]
        ends = list(g.objects(act, PROV.endedAtTime))
        assert len(ends) == 1
        assert str(ends[0]) == "2026-05-19T01:00:00"

    def test_bounds_link_emitted_when_supplied(self, writer, tmp_path):
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "TestActivity_8",
            "method": "PINN",
            "bounds_uri": "dyn:Bounds_A356_L2",
        }
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["TestActivity_8"]
        bounds = list(g.objects(act, DYN.usedJCBounds))[0]
        assert str(bounds).endswith("Bounds_A356_L2")

    def test_no_bounds_link_for_an_empty_uri(self, writer, tmp_path):
        # What a dataset without a card passes; it must not become a link
        # to the bare namespace.
        out = tmp_path / "activity.ttl"
        writer.write_activity(
            {"created_by": _CREATOR, "activity_id": "TestActivity_9",
             "method": "PINN", "bounds_uri": ""}, out)
        graph = Graph().parse(out, format="turtle")
        assert not list(graph.subject_objects(writer._ns.DYN.usedJCBounds))

    def test_bounds_checksum_qualifies_the_usage(self, writer, tmp_path):
        # The dataset's ParameterBounds.used(): a full URI as the key.
        DYN = writer._ns.DYN
        out = tmp_path / "activity.ttl"
        writer.write_activity(
            {"created_by": _CREATOR, "activity_id": "TestActivity_10", "method": "PINN",
             "bounds_uri": str(DYN["Bounds_A356_L2"]),
             "bounds_digests": {str(DYN["Bounds_A356_L2"]): "cd" * 32}}, out)
        g = Graph().parse(out, format="turtle")
        act = DYN["TestActivity_10"]
        assert (act, DYN.usedJCBounds, DYN["Bounds_A356_L2"]) in g
        assert read_used_values(g, act) == {str(DYN["Bounds_A356_L2"]): "cd" * 32}
        assert read_used_files(g, act) == {}

    def test_bounds_without_checksum_has_no_usage(self, writer, tmp_path):
        DYN = writer._ns.DYN
        out = tmp_path / "activity.ttl"
        writer.write_activity(
            {"created_by": _CREATOR, "activity_id": "TestActivity_11", "method": "PINN",
             "bounds_uri": "dyn:Bounds_A356_L2", "bounds_digests": {}}, out)
        g = Graph().parse(out, format="turtle")
        assert (DYN["TestActivity_11"], DYN.usedJCBounds, DYN["Bounds_A356_L2"]) in g
        assert read_used_values(g, DYN["TestActivity_11"]) == {}


class TestWriteActivityModelDriven:
    """The activity RDF class + bounds link follow the resolved model."""

    def test_za_activity_typed_and_bounds_link(self, writer, tmp_path):
        from dynamat.models.constitutive import get_model

        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "ZAActivity_1",
            "method": "PINN",
            "model": get_model("zerilli_armstrong_fcc"),
            "bounds_uri": "dyn:FCCMetalZABounds",
        }
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["ZAActivity_1"]
        # ZA sibling activity class, not the JC one.
        assert (act, RDF.type, DYN.ZACalibrationActivity) in g
        assert (act, RDF.type, DYN.JCCalibrationActivity) not in g
        # Bounds link is the ZA-typed property.
        assert list(g.objects(act, DYN.usedZABounds))
        assert not list(g.objects(act, DYN.usedJCBounds))

    def test_default_model_is_johnson_cook(self, writer, tmp_path):
        # No model key → JC activity class + usedJCBounds (back-compat).
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "JCActivity_default",
            "method": "PINN",
            "bounds_uri": "dyn:MetalJCBounds",
        }
        writer.write_activity(data, out)

        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["JCActivity_default"]
        assert (act, RDF.type, DYN.JCCalibrationActivity) in g
        assert list(g.objects(act, DYN.usedJCBounds))


class TestWriteActivityParentLink:

    def test_parent_activity_uri_emits_was_informed_by(self, writer, tmp_path):
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "TestActivity_Continue",
            "method": "PINN",
            "parent_activity_uri": "dyn:TestActivity_Parent",
        }
        writer.write_activity(data, out)
        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        act = DYN["TestActivity_Continue"]
        parents = list(g.objects(act, PROV.wasInformedBy))
        assert len(parents) == 1
        assert str(parents[0]) == str(DYN["TestActivity_Parent"])

    def test_no_parent_activity_uri_no_was_informed_by(self, writer, tmp_path):
        out = tmp_path / "activity.ttl"
        data = {"created_by": _CREATOR,
            "activity_id": "TestActivity_Fresh",
            "method": "PINN",
        }
        writer.write_activity(data, out)
        g = Graph()
        g.parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        PROV = writer._ns.PROV
        assert list(g.objects(DYN["TestActivity_Fresh"], PROV.wasInformedBy)) == []


class TestMetricsIntervalSerialization:
    """``dyn:hasMetricsInterval`` rides the ontology-driven schema.

    The field is ``int | None`` where ``None`` means "follow
    ``log_interval``".  ``None`` is skipped by the writer's generic
    None-handling, so absence is the on-disk spelling of the default and
    the loader's ``0``/absent → ``None`` rule closes the round-trip.
    """

    def test_explicit_interval_emits_integer(self, writer):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = TrainingConfig(metrics_interval=20)
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        bnode = next(g.objects(activity, DYN.hasHyperparameterConfig))
        vals = list(g.objects(bnode, DYN.hasMetricsInterval))
        assert len(vals) == 1 and int(vals[0]) == 20

    def test_none_is_skipped(self, writer):
        """An explicit None (follow log_interval) has no on-disk spelling."""
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = TrainingConfig(metrics_interval=None)
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        bnode = next(g.objects(activity, DYN.hasHyperparameterConfig))
        assert list(g.objects(bnode, DYN.hasMetricsInterval)) == []

    def test_default_is_recorded(self, writer):
        """The default is a real value (20), so every new run records it."""
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = TrainingConfig()
        assert cfg.metrics_interval == 20
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        bnode = next(g.objects(activity, DYN.hasHyperparameterConfig))
        vals = list(g.objects(bnode, DYN.hasMetricsInterval))
        assert len(vals) == 1 and int(vals[0]) == 20


class TestOnTrajectoryPoints:
    """The on-trajectory budget is written as a count, next to the off-trajectory one."""

    def test_both_counts_are_written_as_integers(self, writer):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        cfg = TrainingConfig(on_trajectory_n_points=120_000, off_trajectory_n_points=25_000)
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        bnode = next(g.objects(activity, DYN.hasHyperparameterConfig))
        for prop, value in ((DYN.hasOnTrajectoryNPoints, 120_000), (DYN.hasOffTrajectoryNPoints, 25_000)):
            assert list(g.objects(bnode, prop)) == [Literal(value, datatype=XSD.integer)]
        assert not list(g.objects(bnode, DYN.hasCollocationRatio))


# ============================================================================
# Provenance stamps + operator (review finding H8)
# ============================================================================

class TestEntityMetadata:
    """Every calibration record names its creator; activities name the operator.

    ``dyn:ProvenanceStampRequiredShape`` requires creator, date and version on
    the card and the activity; ``dyn:ActivityShape`` requires
    ``dyn:hasUser`` on the activity. The writer refuses a payload with
    no ``created_by`` instead of producing a record that fails them.
    """

    def test_activity_without_creator_raises(self, writer, tmp_path):
        out = tmp_path / "activity.ttl"
        with pytest.raises(ValueError, match="created_by"):
            writer.write_activity({"activity_id": "NoUser_Act", "method": "PINN"}, out)
        assert not out.exists()

    def test_card_without_creator_raises(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        with pytest.raises(ValueError, match="created_by"):
            writer.write_parameter_card(
                {"card_id": "NoUser_Card", "material_uri": "dyn:A356"}, out,
            )
        assert not out.exists()

    def test_activity_carries_operator_and_stamps(self, writer, tmp_path):
        from dynamat.config import Config

        out = tmp_path / "activity.ttl"
        writer.write_activity({
            "created_by": _CREATOR, "activity_id": "Stamp_Act",
            "method": "PINN", "timestamp": "2026-09-30T09:00:00",
        }, out)
        g = Graph().parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act, user = DYN["Stamp_Act"], DYN["User_Test"]
        assert list(g.objects(act, DYN.hasUser)) == [user]
        assert list(g.objects(act, DYN.hasCreatedBy)) == [user]
        # created_date defaults to the activity timestamp, version to Config.
        assert str(g.value(act, DYN.hasCreatedDate)) == "2026-09-30T09:00:00"
        assert str(g.value(act, DYN.hasAppVersion)) == Config.VERSION
        assert list(g.triples((None, DYN.hasOperator, None))) == []

    @pytest.mark.parametrize("uncommitted", [False, True, None])
    def test_activity_names_the_code_it_ran_with(
        self, writer, tmp_path, pin_code, uncommitted,
    ):
        from dynamat.code_version import CodeState

        known = uncommitted is not None
        pin_code(CodeState(TEST_COMMIT, uncommitted) if known else None)
        out = tmp_path / "activity.ttl"
        writer.write_activity({
            "created_by": _CREATOR, "activity_id": "Code_Act",
            "method": "PINN", "timestamp": "2026-12-17T09:00:00",
        }, out)
        g = Graph().parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        act = DYN["Code_Act"]
        assert [str(o) for o in g.objects(act, DYN.hasAppCommit)] == (
            [TEST_COMMIT] if known else [])
        assert [str(o) for o in g.objects(act, DYN.hasUncommittedChanges)] == (
            ["true"] if uncommitted else [])
        assert list(g.objects(act, DYN.hasSoftware)) == [DYN.DynaMat_Platform]

    def test_card_carries_no_code_stamps(self, writer, tmp_path, pin_code):
        from dynamat.code_version import CodeState

        pin_code(CodeState(TEST_COMMIT, uncommitted=True))
        out = tmp_path / "card.ttl"
        writer.write_parameter_card({
            "created_by": _CREATOR, "card_id": "Code_Card",
            "material_uri": "dyn:A356",
        }, out)
        g = Graph().parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        for pred in (DYN.hasAppCommit, DYN.hasUncommittedChanges, DYN.hasSoftware):
            assert list(g.triples((None, pred, None))) == []

    def test_card_carries_stamps_but_no_operator(self, writer, tmp_path):
        out = tmp_path / "card.ttl"
        writer.write_parameter_card({
            "created_by": _CREATOR, "card_id": "Stamp_Card",
            "material_uri": "dyn:A356",
        }, out)
        g = Graph().parse(str(out), format="turtle")
        DYN = writer._ns.DYN
        card = DYN["Stamp_Card"]
        for pred in (DYN.hasCreatedBy, DYN.hasCreatedDate, DYN.hasAppVersion):
            assert len(list(g.objects(card, pred))) == 1, pred
        assert list(g.objects(card, DYN.hasUser)) == []


class TestCheckpointSelectionRules:
    """The rules a run was judged by ride the ontology-driven schema."""

    _RULES = {
        "hasPhase1ThermalRatioLimit": 3.0,
        "hasCleanProbeStrainCount": 6,
        "hasCleanProbeRateCount": 8,
        "hasCleanProbeStrainFloor": 0.02,
        "hasCleanMonotoneTolerance": 1e-3,
        "hasCleanMinimumRateSpread": 0.02,
        "hasCleanSpreadStrain": 0.10,
    }

    def _bnode(self, writer, cfg):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        return g, DYN, next(g.objects(activity, DYN.hasHyperparameterConfig))

    def test_every_new_run_records_the_defaults(self, writer):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g, DYN, bnode = self._bnode(writer, TrainingConfig())
        for prop, value in self._RULES.items():
            vals = list(g.objects(bnode, DYN[prop]))
            assert len(vals) == 1 and vals[0].toPython() == value, prop
        # The stop flag is a campaign field: TestRuleHiddenFieldsAreNotWritten.

    def test_no_limit_writes_nothing(self, writer):
        """``None`` (not checked) has no on-disk spelling, like a pre-check run."""
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g, DYN, bnode = self._bnode(
            writer, TrainingConfig(phase1_thermal_ratio_limit=None),
        )
        assert list(g.objects(bnode, DYN.hasPhase1ThermalRatioLimit)) == []


class TestRuleHiddenFieldsAreNotWritten:
    """The writer stores what the form would: no field a ``gui:`` rule hides.

    ``gui:calibration_c001`` / ``c002`` hide the campaign size, Discard
    and the Phase-1 stop while the campaign toggle is off.  The config
    is written from the dataclass, which always holds all three, and the
    save gate refused every single-seed export over them (found
    2026-12-17; the gate has enforced the rules since 2026-10-09).
    """

    _CAMPAIGN = ("hasEnsembleMemberCount", "hasDiscardFailingMembers",
                 "hasStopAtPhase1Swap")

    def _bnode(self, writer, cfg):
        g = Graph()
        writer._ns.setup_graph_namespaces(g)
        DYN = writer._ns.DYN
        activity = DYN["TestActivity"]
        writer._write_hyperparameter_config(g, activity, cfg, method="PINN")
        return g, DYN, next(g.objects(activity, DYN.hasHyperparameterConfig))

    def test_single_seed_drops_the_campaign_fields(self, writer):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        g, DYN, bnode = self._bnode(writer, TrainingConfig(ensemble_enabled=False))
        for prop in self._CAMPAIGN:
            assert list(g.objects(bnode, DYN[prop])) == [], prop
        # The toggle itself, and everything else, stays.
        assert [v.toPython() for v in g.objects(bnode, DYN.hasEnsembleEnabled)] == [False]
        assert list(g.objects(bnode, DYN.hasMaxEpochs))
        assert list(g.objects(bnode, DYN.hasPhase1ThermalRatioLimit))

    def test_campaign_keeps_them(self, writer):
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        cfg = TrainingConfig(ensemble_enabled=True, ensemble_size=7,
                             discard_failing_members=True, stop_at_phase1_swap=True)
        g, DYN, bnode = self._bnode(writer, cfg)
        got = {p: [v.toPython() for v in g.objects(bnode, DYN[p])] for p in self._CAMPAIGN}
        assert got == {"hasEnsembleMemberCount": [7],
                       "hasDiscardFailingMembers": [True],
                       "hasStopAtPhase1Swap": [True]}

    def test_unevaluable_rules_leave_the_record_as_written(self, writer, monkeypatch):
        """The gate reports a rule failure; the writer never guesses."""
        from dynamat.models.calibration.pinn.core.config import TrainingConfig
        from dynamat.ontology.rules import rule_evaluator as re_mod

        def _boom(self, class_uri, values):
            raise RuntimeError("rules unavailable")

        monkeypatch.setattr(re_mod.RuleEvaluator, "evaluate", _boom)
        writer._rule_evaluator = None
        g, DYN, bnode = self._bnode(writer, TrainingConfig(ensemble_enabled=False))
        assert list(g.objects(bnode, DYN.hasEnsembleMemberCount))
