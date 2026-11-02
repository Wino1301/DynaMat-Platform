"""
Tests for :mod:`dynamat.ontology.catalog` -- the catalog editor's save rules, Qt-free.

Pins the rules lifted out of ``IndividualManagerWidget`` (2026-10-14) on
their own, without a widget: the URI strategy chain per class family,
the file name and export-control routing, the stored-entry lookup, the
data-shape strip and the source-required check, the label / comment
triples, the stamp bootstrap exception, and that importing the module
loads no Qt.  The editor's own tests
(``tests/gui/widgets/forms/test_individual_manager.py``) pin the same
behaviour through the widget's delegating methods.

Fixtures used:
  - ``ontology_manager`` (session; T-Box, QUDT units and namespaces only)
  - ``tmp_path`` / ``monkeypatch`` -- an isolated individuals tree
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from datetime import datetime
from types import SimpleNamespace

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS

import dynamat.config as _cfg
from dynamat.ontology import catalog
from dynamat.ontology.provenance import HAS_CREATED_BY, HAS_MODIFIED_BY

DYN = "https://dynamat.utep.edu/ontology#"
MM = "http://qudt.org/vocab/unit/MilliM"
IN = "http://qudt.org/vocab/unit/IN"

_CATALOG = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
dyn:CatSteel a owl:NamedIndividual, dyn:SteelAlloy ;
    dyn:hasMaterialCode "CST" ; dyn:isExportControlled false .
dyn:CatSecret a owl:NamedIndividual, dyn:SteelAlloy ;
    dyn:hasMaterialCode "CSX" ; dyn:isExportControlled true .
dyn:CatSteel_JCBounds a owl:NamedIndividual, dyn:JCParameterBounds ;
    dyn:hasTargetMaterial dyn:CatSteel .
dyn:CatSteel_ZABounds a owl:NamedIndividual, dyn:ZAParameterBounds ;
    dyn:hasTargetMaterial dyn:CatSteel .
"""


@pytest.fixture
def om(ontology_manager):
    """The session ontology's T-Box and units over a small synthetic catalog."""
    graph = Graph()
    graph.parse(data=_CATALOG, format="turtle")
    for triple in ontology_manager.graph.triples((None, RDFS.subClassOf, None)):
        graph.add(triple)
    for triple in ontology_manager.graph.triples((None, RDFS.label, None)):
        if isinstance(triple[0], URIRef) and str(triple[0]).startswith(DYN):
            graph.add(triple)
    return SimpleNamespace(graph=graph, namespace_manager=ontology_manager.namespace_manager,
                           qudt_manager=ontology_manager.qudt_manager)


def _qv(value: float, unit: str = MM) -> dict:
    return {"pattern": "quantity_value", "value": value, "unit": unit}


class TestGenerateIndividualUri:
    def test_user_first_last(self, om):
        uri = catalog.generate_individual_uri(
            om, "dyn:User", {DYN + "hasFirstName": "Ada", DYN + "hasLastName": "Lovelace"})
        assert uri == "dyn:User_AdaLovelace"

    def test_material_code_without_class_prefix(self, om):
        assert catalog.generate_individual_uri(
            om, "dyn:Material", {"dyn:hasMaterialCode": "Ti 64"}) == "dyn:Ti_64"

    def test_pulse_shaper_disc_from_code_and_dimensions(self, om):
        uri = catalog.generate_individual_uri(om, "dyn:PulseShaperDisc", {
            DYN + "hasMaterial": DYN + "CatSteel",
            DYN + "hasOriginalDiameter": _qv(3.0),
            DYN + "hasThickness": _qv(0.381),
        })
        assert uri == "dyn:PulseShaper_CST_3mm_381um"

    def test_pulse_shaper_stack_from_its_layers_striker_side_first(self, om):
        uri = catalog.generate_individual_uri(om, "dyn:PulseShaperStack", {
            DYN + "hasStrikerSideLayer": DYN + "PulseShaper_CU101_3mm_381um",
            "dyn:hasBarSideLayer": "dyn:PulseShaper_ST4140_6mm_3175um",
        })
        assert uri == "dyn:PulseShaperStack_CU101_3mm_381um__ST4140_6mm_3175um"

    def test_pulse_shaper_stack_with_one_layer_falls_through_to_the_label(self, om):
        uri = catalog.generate_individual_uri(
            om, "dyn:PulseShaperStack",
            {"dyn:hasStrikerSideLayer": "dyn:PulseShaper_CU101_3mm_381um"}, label="Half stack")
        assert uri == "dyn:PulseShaperStack_Half_stack"

    @pytest.mark.parametrize("length_mm, segment", [
        (304.8, "12in"), (457.2, "18in"), (1828.8, "6ft"), (2438.4, "8ft")])
    def test_bar_names_the_subclass_and_imperial_stock(self, om, length_mm, segment):
        uri = catalog.generate_individual_uri(
            om, DYN + "Bar",
            {DYN + "hasMaterial": DYN + "CatSteel", DYN + "hasOriginalDiameter": _qv(9.525),
             DYN + "hasOriginalLength": _qv(length_mm)},
            actual_class_uri="dyn:StrikerBar")
        assert uri == f"dyn:StrikerBar_CST_{segment}_0375in"

    def test_bar_value_in_inches_is_converted(self, om):
        uri = catalog.generate_individual_uri(
            om, DYN + "Bar",
            {DYN + "hasMaterial": DYN + "CatSteel", DYN + "hasOriginalDiameter": _qv(0.375, IN),
             DYN + "hasOriginalLength": _qv(9.0, IN)},
            actual_class_uri=DYN + "StrikerBar")
        assert uri == "dyn:StrikerBar_CST_9in_0375in"

    def test_bar_without_a_subclass_falls_through_to_the_label(self, om):
        uri = catalog.generate_individual_uri(
            om, DYN + "Bar",
            {DYN + "hasMaterial": DYN + "CatSteel", DYN + "hasOriginalDiameter": _qv(9.525),
             DYN + "hasOriginalLength": _qv(304.8)},
            actual_class_uri=DYN + "Bar", label="Spare bar")
        assert uri == "dyn:Bar_Spare_bar"

    def test_phase_description(self, om):
        uri = catalog.generate_individual_uri(om, "dyn:PhaseDescription", {
            DYN + "hasPhase1Material": DYN + "CatSteel", DYN + "hasPhase1VolumeFraction": 0.33,
            DYN + "hasPhase2Material": DYN + "CatSecret", DYN + "hasPhase2VolumeFraction": 0.67,
        })
        assert uri == "dyn:PhaseDescription_CST_33_CSX_67"

    def test_jc_bounds_from_the_target_local_name(self, om):
        assert catalog.generate_individual_uri(
            om, DYN + "JCParameterBounds",
            {DYN + "hasTargetMaterial": DYN + "Al6061_T6"}) == "dyn:Al6061_T6_JCBounds"
        assert catalog.generate_individual_uri(
            om, DYN + "JCParameterBounds",
            {DYN + "hasMaterialClass": DYN + "Metal"}) == "dyn:MetalJCBounds"

    def test_bounds_card_from_a_curie_target(self, om):
        # Found 2026-11-02 with the stack URI rule: the local-name helper
        # kept the ``dyn:`` of a CURIE (``dyn:dyn:SS316_JCBounds``).
        assert catalog.generate_individual_uri(
            om, "dyn:JCParameterBounds",
            {"dyn:hasTargetMaterial": "dyn:Al6061_T6"}) == "dyn:Al6061_T6_JCBounds"

    def test_za_bounds_follow_the_jc_convention(self, om):
        assert catalog.generate_individual_uri(
            om, DYN + "ZAParameterBounds",
            {DYN + "hasTargetMaterial": DYN + "SS316"}) == "dyn:SS316_ZABounds"
        assert catalog.generate_individual_uri(
            om, DYN + "ZAParameterBounds",
            {DYN + "hasMaterialClass": DYN + "FCCMetal"}) == "dyn:FCCMetalZABounds"

    def test_composed_identity_wins_over_the_label(self, om):
        uri = catalog.generate_individual_uri(
            om, "dyn:Material", {"dyn:hasMaterialCode": "CST"}, label="Some label")
        assert uri == "dyn:CST"

    def test_label_sanitised_with_class_prefix(self, om):
        uri = catalog.generate_individual_uri(
            om, DYN + "SurfaceFinish", {}, label=" Mirror-polished (fine) ")
        assert uri == "dyn:SurfaceFinish_Mirror_polished_fine"

    def test_first_string_then_timestamp(self, om):
        assert catalog.generate_individual_uri(
            om, "dyn:StrainGauge", {"x": "gauge one of many, long"}) == "dyn:StrainGauge_gauge_one_of_many,_l"
        stamp = catalog.generate_individual_uri(
            om, "dyn:StrainGauge", {}, now=datetime(2026, 10, 14, 8, 5, 6))
        assert stamp == "dyn:StrainGauge_20261014_080506"


class TestPlacement:
    @pytest.mark.parametrize("cls, name", [
        ("dyn:StrainGauge", "strain_gauge_individuals.ttl"),
        (DYN + "SpecimenBatchID", "specimen_batch_id_individuals.ttl"),
        ("dyn:JCParameterBounds", "jc_parameter_bounds_individuals.ttl"),
        ("DAQChannelConfig", "daq_channel_config_individuals.ttl"),
        # The two pulse-shaper forms share the file of their parent class.
        ("dyn:PulseShaperDisc", "pulse_shaper_individuals.ttl"),
        (DYN + "PulseShaperStack", "pulse_shaper_individuals.ttl"),
    ])
    def test_filename(self, cls, name):
        assert catalog.individuals_filename(cls) == name

    @pytest.fixture
    def roots(self, tmp_path, monkeypatch):
        open_root, restricted = tmp_path / "open", tmp_path / "restricted"
        open_root.mkdir()
        restricted.mkdir()
        monkeypatch.setattr(_cfg.Config, "USER_INDIVIDUALS_DIR", open_root)
        monkeypatch.setattr(_cfg.Config, "RESTRICTED_INDIVIDUALS_DIR", restricted)
        return open_root, restricted

    def test_routing_by_flag_and_by_linked_material(self, om, roots):
        open_root, restricted = roots
        assert catalog.individual_output_path(om, "dyn:Material", {}) == \
            open_root / "material_individuals.ttl"
        assert catalog.individual_output_path(
            om, "dyn:Material", {DYN + "isExportControlled": True}).parent == restricted
        assert catalog.individual_output_path(
            om, "dyn:SpecimenBatchID", {DYN + "hasMaterial": DYN + "CatSecret"}).parent == restricted
        assert catalog.individual_output_path(
            om, "dyn:SpecimenBatchID", {DYN + "hasMaterial": DYN + "CatSteel"}).parent == open_root

    def test_locate_searches_open_then_restricted(self, om, roots):
        _, restricted = roots
        (restricted / "material_individuals.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "dyn:Hidden dyn:hasMaterialCode \"H\" .\n", encoding="utf-8")
        assert catalog.locate_individual_file(om, "dyn:Material", "dyn:Hidden") == \
            restricted / "material_individuals.ttl"
        assert catalog.locate_individual_file(om, "dyn:Material", "dyn:Nowhere") is None


class TestGuards:
    def test_bounds_conflict_for_a_new_card_but_not_the_edited_one(self, om):
        data = {DYN + "hasTargetMaterial": DYN + "CatSteel"}
        assert catalog.conflicting_bounds_card(om, "dyn:JCParameterBounds", data, None) == \
            DYN + "CatSteel_JCBounds"
        assert catalog.conflicting_bounds_card(
            om, "dyn:JCParameterBounds", data, "dyn:CatSteel_JCBounds") is None
        assert catalog.conflicting_bounds_card(om, "dyn:Material", data, None) is None

    def test_bounds_conflict_counts_only_cards_of_the_same_model(self, om):
        # Found 2026-10-14 on the real catalog: editing dyn:SS316_JCBounds was
        # blocked by dyn:SS316_ZABounds (same predicate, other model).
        data = {DYN + "hasTargetMaterial": DYN + "CatSteel"}
        assert catalog.conflicting_bounds_card(
            om, DYN + "JCParameterBounds", data, DYN + "CatSteel_JCBounds") is None
        assert catalog.conflicting_bounds_card(
            om, DYN + "ZAParameterBounds", data, None) == DYN + "CatSteel_ZABounds"
        assert catalog.conflicting_bounds_card(
            om, DYN + "ZAParameterBounds", data, "dyn:CatSteel_ZABounds") is None

    def test_strip_then_source_check(self):
        prov = [DYN + "hasDensity", DYN + "hasWaveSpeed", DYN + "hasSpecificHeat"]
        data = {
            DYN + "hasDensity": {"value": 0.0},                           # unfilled: dropped
            DYN + "hasWaveSpeed": {"value": 0.0, "source": "User"},       # deliberate zero
            DYN + "hasSpecificHeat": {"value": 450.0},                    # filled, no source
            DYN + "hasMaterialCode": "CST",
        }
        kept = catalog.strip_unfilled_provenanced(data, prov)
        assert DYN + "hasDensity" not in kept and DYN + "hasWaveSpeed" in kept
        assert catalog.missing_source_fields(kept, prov) == ["hasSpecificHeat"]


class TestMetadata:
    def test_label_and_comment_triples(self, om):
        triples = catalog.rdf_metadata_triples(
            om, "dyn:CatSteel", label=" Cat steel ", label_lang="en", comment="  ",
            comment_lang="es")
        assert triples == [(URIRef(DYN + "CatSteel"), RDFS.label, Literal("Cat steel", lang="en"))]

    def test_stamps_need_a_user_except_for_bootstrap_classes(self):
        data: dict = {}
        assert catalog.stamp_entity_metadata(data, "dyn:Material", None, None) is False
        assert catalog.stamp_entity_metadata(data, "dyn:User", None, None) is True
        assert data == {}
        assert catalog.stamp_entity_metadata(data, "dyn:Material", DYN + "User_A", None)
        assert data[HAS_CREATED_BY] == DYN + "User_A"
        edit: dict = {}
        catalog.stamp_entity_metadata(edit, "dyn:Material", DYN + "User_B",
                                      {HAS_CREATED_BY: DYN + "User_A"})
        assert edit[HAS_CREATED_BY] == DYN + "User_A" and edit[HAS_MODIFIED_BY] == DYN + "User_B"


def test_concrete_subclasses_of_bar(om):
    assert [uri for _, uri in catalog.concrete_subclasses(om, "dyn:Bar")] == [
        "dyn:IncidentBar", "dyn:StrikerBar", "dyn:TransmissionBar"]


def test_import_loads_no_qt():
    probe = textwrap.dedent("""
        import sys
        import dynamat.ontology.catalog
        assert "PyQt6" not in sys.modules, sorted(m for m in sys.modules if "PyQt" in m)
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
