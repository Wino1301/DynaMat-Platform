"""
Tests for :mod:`dynamat.ontology.record_stages` and the stage-shape gate.

An SHPB test may be saved at its setup stage (conditions and equipment
from the lab log, no analysis).  At write time the setup shape replaces
the analysis-stage shapes; on the stored tree the full shapes still
apply, and the tree pass labels the record incomplete.

Ontology Terms
--------------
- ``dyn:SHPBCompressionSetupShape`` / ``dyn:replacesShape``
- ``dyn:SHPBCompressionAnalysisShape`` /
  ``dyn:ReflectedDetectionRequiredConstraint`` -- the replaced shapes
- ``dyn:performedOn`` / ``dyn:hasAlignmentParams`` -- required /
  forbidden on a setup record
- ``dyn:ElasticTest`` -- an elastic bar-on-bar setup record names no
  specimen
- ``dyn:StrikerVelocityRequiredConstraint`` /
  ``dyn:ElasticStrikerVelocityConstraint`` -- the striker velocity is
  required of a specimen test, a warning on an elastic one; the one the
  analysis determines from the incident pulse does not stand in for it
"""

from __future__ import annotations

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, SH, XSD

from dynamat.ontology.input_contract import InputContract, augment_with_external_types
from dynamat.ontology.record_stages import (
    SHPB_SETUP_SHAPE,
    build_stage_shapes_graph,
    incomplete_records,
    replaced_shapes,
    stage_forbidden_paths,
    stage_label,
    stage_target_classes,
)

DYN = Namespace("https://dynamat.utep.edu/ontology#")
_INCIDENT_MSG = "Incident pulse detection parameters required"
_REFLECTED_MSG = "Reflected pulse detection parameters required for non-elastic SHPB tests"
_SETUP_OUTPUT_MSG = "A setup record carries no analysis output (alignment); the analysis stage writes it"
_SETUP_SPECIMEN_MSG = "A setup record names the specimen the test is performed on"
_VELOCITY_MSG = "Striker velocity is required: enter the gate reading (needed for strain rate characterization)"
_ELASTIC_VELOCITY_MSG = ("Striker velocity not recorded: the elastic test's wave speed does not need it, "
                         "but its pulse amplitudes are not derived")


def _setup_record(*, specimen: bool = True, elastic: bool = False) -> Graph:
    g = Graph()
    test = DYN.TST_0001_SHPBTest
    g.add((test, RDF.type, DYN.SHPBCompression))
    g.add((test, DYN.hasTestID, Literal("TST_0001_SHPBTest")))
    g.add((test, DYN.hasTestDate, Literal("2026-10-01", datatype=XSD.date)))
    g.add((test, DYN.hasTestType, DYN.ElasticTest if elastic else DYN.SpecimenTest))
    if specimen:
        g.add((test, DYN.performedOn, DYN.TST_0001))
    return g


def _report(contract: InputContract, ontology_manager, graph: Graph, **kw):
    scope = {str(s) for s in graph.subjects()}
    return contract.validate_graph(
        augment_with_external_types(graph, ontology_manager.graph),
        merge_ontology=False, scope_subjects=scope, **kw,
    )


def _messages(contract: InputContract, ontology_manager, graph: Graph, **kw) -> set[str]:
    return {v.message for v in _report(contract, ontology_manager, graph, **kw).violations}


@pytest.fixture(scope="module")
def contract(ontology_manager) -> InputContract:
    return InputContract(ontology_manager.graph)


class TestDeclarations:
    def test_setup_shape_replaces_the_analysis_shapes(self, ontology_manager):
        assert replaced_shapes(ontology_manager.graph, SHPB_SETUP_SHAPE) == {
            DYN.SHPBCompressionAnalysisShape, DYN.ReflectedDetectionRequiredConstraint,
        }

    def test_setup_shape_is_untargeted(self, ontology_manager):
        assert (SHPB_SETUP_SHAPE, SH.targetClass, None) not in ontology_manager.graph

    def test_targets_and_forbidden_paths(self, ontology_manager):
        g = ontology_manager.graph
        assert stage_target_classes(g, SHPB_SETUP_SHAPE) == {DYN.SHPBCompression}
        forbidden = stage_forbidden_paths(g, SHPB_SETUP_SHAPE)
        assert DYN.hasAlignmentParams in forbidden
        assert DYN.hasIncidentDetectionParams in forbidden
        assert DYN.performedOn not in forbidden
        assert stage_label(g, SHPB_SETUP_SHAPE) == "SHPB test setup stage"


class TestVariantGraph:
    def test_replaced_shapes_deactivated_stage_targeted(self, ontology_manager):
        base = ontology_manager.graph
        variant = build_stage_shapes_graph(base, [SHPB_SETUP_SHAPE])
        for shape in replaced_shapes(base, SHPB_SETUP_SHAPE):
            assert (shape, SH.deactivated, Literal(True, datatype=XSD.boolean)) in variant
        assert (SHPB_SETUP_SHAPE, SH.targetClass, DYN.SHPBCompression) in variant
        assert (SHPB_SETUP_SHAPE, SH.targetClass, None) not in base   # input untouched

    def test_non_stage_shape_is_refused(self, ontology_manager):
        with pytest.raises(ValueError, match="not a stage shape"):
            build_stage_shapes_graph(ontology_manager.graph, [DYN.SHPBCompressionShape])


class TestGate:
    """The full shapes flag a setup record; the stage shape lets it pass."""

    def test_full_shapes_report_missing_analysis(self, contract, ontology_manager):
        messages = _messages(contract, ontology_manager, _setup_record())
        assert _INCIDENT_MSG in messages
        assert _REFLECTED_MSG in messages

    def test_setup_stage_drops_the_analysis_requirements(self, contract, ontology_manager):
        messages = _messages(contract, ontology_manager, _setup_record(),
                             stage_shapes=[str(SHPB_SETUP_SHAPE)])
        assert _INCIDENT_MSG not in messages
        assert _REFLECTED_MSG not in messages
        assert not any(m.startswith("A setup record") for m in messages)

    def test_setup_stage_refuses_an_analysis_output(self, contract, ontology_manager):
        g = _setup_record()
        g.add((DYN.TST_0001_SHPBTest, DYN.hasAlignmentParams, DYN.TST_0001_SHPBTest_alignment))
        g.add((DYN.TST_0001_SHPBTest_alignment, RDF.type, DYN.AlignmentParams))
        messages = _messages(contract, ontology_manager, g, stage_shapes=[str(SHPB_SETUP_SHAPE)])
        assert _SETUP_OUTPUT_MSG in messages

    def test_setup_stage_requires_the_specimen(self, contract, ontology_manager):
        messages = _messages(contract, ontology_manager, _setup_record(specimen=False),
                             stage_shapes=[str(SHPB_SETUP_SHAPE)])
        assert _SETUP_SPECIMEN_MSG in messages

    def test_elastic_setup_names_no_specimen(self, contract, ontology_manager):
        messages = _messages(contract, ontology_manager, _setup_record(specimen=False, elastic=True),
                             stage_shapes=[str(SHPB_SETUP_SHAPE)])
        assert not any(m.startswith("A setup record") for m in messages), messages

    def test_specimen_setup_requires_the_striker_velocity(self, contract, ontology_manager):
        messages = _messages(contract, ontology_manager, _setup_record(),
                             stage_shapes=[str(SHPB_SETUP_SHAPE)])
        assert _VELOCITY_MSG in messages

    def test_elastic_setup_without_a_velocity_is_a_warning(self, contract, ontology_manager):
        # A bar-on-bar shot's wave speed needs no striker velocity (shot 122 of 2026-10-06 has none).
        report = _report(contract, ontology_manager, _setup_record(specimen=False, elastic=True),
                         stage_shapes=[str(SHPB_SETUP_SHAPE)])
        assert _VELOCITY_MSG not in {v.message for v in report.violations}
        assert _ELASTIC_VELOCITY_MSG in {v.message for v in report.warnings}
        assert _ELASTIC_VELOCITY_MSG not in {v.message for v in report.errors}

    @pytest.mark.parametrize("elastic", [False, True])
    def test_the_pulses_velocity_is_not_the_reading(self, contract, ontology_manager, elastic):
        record = _setup_record(specimen=not elastic, elastic=elastic)
        node = BNode()
        record.add((DYN.TST_0001_SHPBTest, DYN.hasStrikerVelocity, node))
        record.add((node, RDF.type, DYN.DeterminedValue))
        report = _report(contract, ontology_manager, record, stage_shapes=[str(SHPB_SETUP_SHAPE)])
        missing = _ELASTIC_VELOCITY_MSG if elastic else _VELOCITY_MSG
        assert missing in {v.message for v in (report.warnings if elastic else report.violations)}
        record.remove((node, RDF.type, DYN.DeterminedValue))
        record.add((node, RDF.type, DYN.MeasuredValue))
        report = _report(contract, ontology_manager, record, stage_shapes=[str(SHPB_SETUP_SHAPE)])
        assert missing not in {v.message for v in (*report.warnings, *report.violations)}

    def test_variant_is_cached_per_stage_set(self, contract):
        first = contract._get_shapes_graph([str(SHPB_SETUP_SHAPE)])
        assert contract._get_shapes_graph([str(SHPB_SETUP_SHAPE)]) is first
        assert contract._get_shapes_graph() is not first


class TestIncompleteRecords:
    def test_setup_record_is_incomplete(self, ontology_manager):
        found = incomplete_records(_setup_record(), ontology_manager.graph)
        assert found == {str(DYN.TST_0001_SHPBTest): SHPB_SETUP_SHAPE}

    def test_analysed_record_is_complete(self, ontology_manager):
        g = _setup_record()
        g.add((DYN.TST_0001_SHPBTest, DYN.hasAlignmentParams, URIRef(DYN + "x")))
        assert incomplete_records(g, ontology_manager.graph) == {}
