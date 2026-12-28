"""
Tests for :mod:`dynamat.services.catalog` -- the headless catalog save.

Pins the contract the user set for the service (2026-10-14): every
``gui:allowsUserCreation`` class (and its subclasses) is saved under the
catalog editor's rules; a filled provenanced measurement must name a
source (Literature / User / Experimental), is stamped with the saving
user and a creation date (kept on an edit), and a ``"Consensus"`` value
is ConsensusRunner's (refused as input, kept verbatim on an update);
derived values come from the ``gui:`` rules; the URI comes from the
identity fields and a duplicate is refused; one bounds card per material
and model; export-controlled entries go to the restricted file and an
edit that flips the flag moves them; an update keeps what the editor
does not govern and the creation stamps; ``dry_run`` writes nothing.
A bounds card carries the checksum of its values, stamped on every save
(2026-12-28).
Every test runs against the temporary data tree of ``conftest.py``.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
import textwrap
from dataclasses import astuple
from datetime import date, datetime
from pathlib import Path

import pytest
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import RDF, RDFS

import dynamat.config as _cfg
from dynamat.mechanical.shpb.planning import power_law
from dynamat.ontology.card_digest import card_value_digest
from dynamat.ontology.consensus.consensus_runner import _add_block, _consensus_run
from dynamat.ontology.payload_checksum import VALUE_DIGEST, read_checksums
from dynamat.ontology.provenance import (
    HAS_CREATED_BY,
    HAS_CREATED_DATE,
    HAS_MODIFIED_BY,
)
from dynamat.services.catalog import individual_values, save_individual

DYN = "https://dynamat.utep.edu/ontology#"
DC = "http://purl.org/dc/terms/"
PROV = "http://www.w3.org/ns/prov#"
QUDT = "http://qudt.org/schema/qudt/"
USER = DYN + "User_SvcTester"   # conftest.CATALOG_TTL
_CODES = itertools.count(1)


@pytest.fixture
def om(service_ontology_manager):
    return service_ontology_manager


def _save(om, class_uri, values, **kw):
    kw.setdefault("ontology_manager", om)
    return save_individual(class_uri, values, kw.pop("user", USER), **kw)


def _steel(code: str | None = None, **extra) -> dict:
    values = {
        "rdf:type": "dyn:SteelAlloy",
        "rdfs:label": "Service steel",
        "hasMaterialName": "Service steel",
        "hasMaterialCode": code or f"SVCST{next(_CODES)}",
        "hasDensity": {"value": 7.85, "unit": "unit:GM-PER-CentiM3", "uncertainty": 0.01,
                       "source": "Literature", "citation": "ASM Handbook"},
        "hasElasticModulus": {"value": 205, "unit": "unit:GigaPA", "source": "User"},
    }
    values.update(extra)
    return values


def _entry(path: Path, uri: str) -> Graph:
    """The entry's triples (blank-node trees included) from its file."""
    src, out = Graph(), Graph()
    src.parse(path, format="turtle")

    def add(subject):
        for p, o in src.predicate_objects(subject):
            out.add((subject, p, o))
            if isinstance(o, BNode):
                add(o)
    add(URIRef(uri))
    return out


def _created(om, values, cls="dyn:Material"):
    result = _save(om, cls, values, dry_run=False)
    assert result.written, (result.errors, result.gate_violations)
    om.reload_ontology()
    return result


def _consensus_tests(graph: Graph, value) -> list:
    """The tests behind a Consensus value, through the run nested in it."""
    run = graph.value(value, URIRef(PROV + "wasGeneratedBy"))
    assert isinstance(run, BNode) and (run, RDF.type, URIRef(DYN + "ConsensusActivity")) in graph
    return list(graph.objects(run, URIRef(PROV + "wasInformedBy")))


def _add_consensus_speed(om, path: Path, node: URIRef, *extra: tuple) -> None:
    """A ``"Consensus"`` wave speed on a stored entry, as ConsensusRunner writes one."""
    stored = Graph()
    stored.parse(path, format="turtle")
    consensus = BNode()
    for p, o in ((RDF.type, URIRef(QUDT + "QuantityValue")),
                 (URIRef(QUDT + "numericValue"), Literal(5000.0)),
                 (URIRef(QUDT + "unit"), URIRef("http://qudt.org/vocab/unit/M-PER-SEC")),
                 (URIRef(QUDT + "hasQuantityKind"),
                  URIRef("http://qudt.org/vocab/quantitykind/Velocity")),
                 (URIRef(DC + "source"), Literal("Consensus")),
                 (URIRef(PROV + "wasGeneratedBy"), _add_block(
                     stored, _consensus_run([DYN + "SVC_Test_1"], USER, datetime(2026, 12, 19))))):
        stored.add((consensus, p, o))
    stored.add((node, URIRef(DYN + "hasWaveSpeed"), consensus))
    for triple in extra:
        stored.add(triple)
    stored.serialize(path, format="turtle")
    om.reload_ontology()


# ============================================================================
# Create
# ============================================================================

class TestCreate:
    def test_dry_run_reports_uri_file_graph_and_stamps(self, om, service_data_tree):
        result = _save(om, "dyn:Material", _steel("SVCDRY"))

        assert result.ok, (result.errors, result.gate_violations)
        assert result.dry_run and not result.written
        assert result.individual_uri == DYN + "SVCDRY"
        assert result.rdf_type == DYN + "SteelAlloy"
        assert result.ttl_path == _cfg.config.USER_INDIVIDUALS_DIR / "material_individuals.ttl"
        assert not result.ttl_path.exists()
        density = result.values[DYN + "hasDensity"]
        assert density["source"] == "Literature" and density["citation"] == "ASM Handbook"
        assert density["contributor"] == USER and density["created"] == date.today()
        assert result.values[HAS_CREATED_BY] == USER
        node = URIRef(DYN + "SVCDRY")
        assert (node, RDF.type, URIRef(DYN + "SteelAlloy")) in result.graph
        assert (node, RDFS.label, Literal("Service steel", lang="en")) in result.graph
        assert "dyn:SVCDRY" in result.turtle

    def test_subclass_as_the_class_names_the_type(self, om):
        values = _steel("SVCSUB")
        del values["rdf:type"]
        result = _save(om, "dyn:SteelAlloy", values)
        assert result.ok, result.errors
        assert (result.class_uri, result.rdf_type) == (DYN + "Material", DYN + "SteelAlloy")

    def test_hcp_titanium_alloy(self, om):
        result = _save(om, "dyn:Material", _steel(
            "SVCTI", **{"rdf:type": "dyn:TitaniumAlloy", "hasCrystalStructure": "dyn:HCP"}))
        assert result.ok, (result.errors, result.gate_violations)
        node = URIRef(DYN + "SVCTI")
        assert (node, RDF.type, URIRef(DYN + "TitaniumAlloy")) in result.graph
        assert (node, URIRef(DYN + "hasCrystalStructure"), URIRef(DYN + "HCP")) in result.graph

    def test_power_law_values_reach_the_shot_planner(self, om):
        """Entered in any unit, stored in the property's, read back in MPa."""
        _created(om, _steel(
            "SVCPOW",
            hasYieldStrength={"value": 0.3, "unit": "unit:GigaPA", "source": "Literature"},
            hasHardeningConstant={"value": 1000, "unit": "unit:MegaPA", "source": "Literature"},
            hasHardeningExponent={"value": 0.5, "unit": "unit:UNITLESS", "source": "Literature"}))
        assert astuple(power_law(om, DYN + "SVCPOW")) == pytest.approx((300.0, 1000.0, 0.5))

    def test_material_needs_a_subclass(self, om):
        values = _steel()
        del values["rdf:type"]
        result = _save(om, "dyn:Material", values)
        assert any("typed by a subclass" in e and "dyn:SteelAlloy" in e for e in result.errors)

    def test_not_a_catalog_class(self, om):
        result = _save(om, "dyn:Specimen", {})
        assert any("not a catalog class" in e for e in result.errors)

    def test_writes_and_refuses_a_duplicate(self, om):
        result = _created(om, _steel("SVCDUP"))
        graph = _entry(result.ttl_path, DYN + "SVCDUP")
        node = URIRef(DYN + "SVCDUP")
        assert (node, URIRef(HAS_CREATED_BY), URIRef(USER)) in graph
        density = graph.value(node, URIRef(DYN + "hasDensity"))
        assert graph.value(density, URIRef(DC + "contributor")) == URIRef(USER)
        assert str(graph.value(density, URIRef(DC + "bibliographicCitation"))) == "ASM Handbook"

        again = _save(om, "dyn:Material", _steel("SVCDUP"))
        assert any("already exists" in e for e in again.errors)

    def test_supplied_uri_must_match_the_identity(self, om):
        result = _save(om, "dyn:Material", _steel("SVCURI", uri="dyn:SomethingElse"))
        assert any("is not the URI the identity fields give" in e for e in result.errors)
        assert _save(om, "dyn:Material", _steel("SVCURI", uri="dyn:SVCURI")).ok

    def test_export_controlled_goes_to_the_restricted_file(self, om):
        result = _save(om, "dyn:Material", _steel("SVCRX", isExportControlled=True))
        assert result.ok, result.errors
        assert result.restricted
        assert result.ttl_path.parent == _cfg.config.RESTRICTED_INDIVIDUALS_DIR

    def test_a_batch_of_a_controlled_material_is_restricted(self, om):
        result = _save(om, "dyn:SpecimenBatchID", {
            "rdfs:label": "SVC-RX-BATCH", "hasMaterial": "dyn:SvcControlled",
            "hasManufacturingMethod": "dyn:Machining",
        })
        assert result.ok, (result.errors, result.gate_violations)
        assert result.restricted and result.individual_uri == DYN + "SVC_RX_BATCH"


# ============================================================================
# Provenance
# ============================================================================

class TestProvenance:
    def test_source_required(self, om):
        result = _save(om, "dyn:Material", _steel(
            hasYieldStrength={"value": 300, "unit": "unit:MegaPA"}))
        assert any("Source category is required" in e and "hasYieldStrength" in e
                   for e in result.errors)
        assert not result.written

    @pytest.mark.parametrize("source, message", [
        ("Consensus", "written by ConsensusRunner"),
        ("Computed", "marks a value the form rules derive"),
        ("Handbook", "unknown source"),
    ])
    def test_sources_the_user_cannot_pick(self, om, source, message):
        result = _save(om, "dyn:Material", _steel(
            hasYieldStrength={"value": 300, "unit": "unit:MegaPA", "source": source}))
        assert any(message in e for e in result.errors), result.errors

    @pytest.mark.parametrize("key", ["contributor", "created"])
    def test_stamps_are_not_input(self, om, key):
        result = _save(om, "dyn:Material", _steel(
            hasDensity={"value": 7.8, "unit": "unit:GM-PER-CentiM3", "source": "User", key: "x"}))
        assert any("stamped by the service" in e for e in result.errors)

    def test_zero_without_a_value_is_not_filled(self, om):
        result = _save(om, "dyn:Material", _steel(hasYieldStrength={"value": 0, "unit": "unit:MegaPA"}))
        assert result.ok, result.errors
        assert DYN + "hasYieldStrength" not in result.values

    def test_a_plain_measurement_takes_no_source(self, om):
        result = _save(om, "dyn:JCParameterBounds", {
            "hasTargetMaterial": "dyn:SvcAlloy",
            "hasReferenceStrainRate": {"value": 1000, "unit": "unit:PER-SEC", "source": "User"},
        })
        assert any("takes no source" in e for e in result.errors)

    def test_no_user_blocks_all_but_the_bootstrap_classes(self, om):
        assert any("No user" in e for e in _save(om, "dyn:Material", _steel(), user=None).errors)
        first = _save(om, "dyn:User", {"hasFirstName": "Ada", "hasLastName": "Lovelace"}, user=None)
        assert first.ok, (first.errors, first.gate_violations)
        assert first.individual_uri == DYN + "User_AdaLovelace"
        assert HAS_CREATED_BY not in first.values

    def test_unknown_user(self, om):
        result = _save(om, "dyn:Material", _steel(), user="dyn:User_Nobody")
        assert any("not a known dyn:User" in e for e in result.errors)


# ============================================================================
# Rules, bounds, vocabulary classes
# ============================================================================

class TestRulesAndClasses:
    def _bar(self, **extra):
        values = {
            "rdf:type": "dyn:StrikerBar", "rdfs:label": "SVC striker",
            "hasMaterial": "dyn:C350_Maraging",
            "hasOriginalLength": {"value": 12, "unit": "unit:IN", "source": "User"},
            "hasOriginalDiameter": {"value": 0.375, "unit": "unit:IN", "uncertainty": 0.001,
                                    "source": "User"},
        }
        values.update(extra)
        return values

    def test_bar_cross_section_is_derived_and_named_from_stock(self, om):
        result = _save(om, "dyn:Bar", self._bar())
        assert result.ok, (result.errors, result.gate_violations)
        assert result.individual_uri == DYN + "StrikerBar_SC350_12in_0375in"
        area = result.derived[DYN + "hasOriginalCrossSection"]
        assert area["source"] == "Computed" and area["contributor"] == USER
        assert area["value"] == pytest.approx(71.2557392, rel=1e-6)

    def test_a_wrong_supplied_cross_section_is_an_error(self, om):
        result = _save(om, "dyn:Bar", self._bar(hasOriginalCrossSection={
            "value": 50, "unit": "unit:MilliM2", "source": "Computed"}))
        assert result.errors and not result.ok

    def test_bar_needs_a_bar_subclass(self, om):
        result = _save(om, "dyn:Bar", self._bar(**{"rdf:type": "dyn:Bar"}))
        assert any("typed by a subclass" in e for e in result.errors)

    def test_bounds_card(self, om):
        values = {
            "hasTargetMaterial": "dyn:SvcAlloy", "rdfs:label": "SVC JC bounds",
            "hasReferenceStrainRate": {"value": 1000, "unit": "unit:PER-SEC"},
            "hasJCYieldStrength": {"lower_bound": 0.1, "upper_bound": 0.5, "unit": "unit:GigaPA"},
            "hasHardeningConstant": {"lower_bound": 100, "upper_bound": 800},
            "hasJCHardeningExponent": {"lower_bound": 0.05, "upper_bound": 0.6},
            "hasStrainRateCoefficient": {"lower_bound": 0, "upper_bound": 0},
            "hasThermalSofteningCoefficient": {"lower_bound": 0.8, "upper_bound": 1.5},
        }
        unfilled = _save(om, "dyn:JCParameterBounds", values)
        assert DYN + "hasStrainRateCoefficient" not in unfilled.values   # [0, 0]: not filled
        assert any("[0, 0] is read as not filled" in w for w in unfilled.warnings)

        values["hasStrainRateCoefficient"] = {"lower_bound": 0, "upper_bound": 0.3}
        result = _created(om, values, cls="dyn:JCParameterBounds")
        assert result.individual_uri == DYN + "SvcAlloy_JCBounds"
        yield_bounds = result.values[DYN + "hasJCYieldStrength"]
        assert (yield_bounds["lower_bound"], yield_bounds["upper_bound"]) ==             pytest.approx((100.0, 500.0))                 # converted to dyn:hasUnit (MPa)

        second = _save(om, "dyn:JCParameterBounds", values)
        assert any("already targets" in e or "already exists" in e for e in second.errors)
        za = _save(om, "dyn:ZAParameterBounds", {"hasTargetMaterial": "dyn:SvcAlloy",
                                                 "rdfs:label": "SVC ZA bounds"})
        assert not za.errors, za.errors                      # the JC card is not a ZA card
        assert za.individual_uri == DYN + "SvcAlloy_ZABounds"

        def crystal_violations(structure):
            card = _save(om, "dyn:ZAParameterBounds", {
                "hasTargetMaterial": "dyn:SvcAlloy", "rdfs:label": "SVC ZA bounds",
                "hasCrystalStructure": structure})
            return [v for v in card.gate_violations if "CrystalStructure" in str(v)
                    or "Crystal Structure" in str(v)]
        assert crystal_violations("dyn:HCP")                 # no MAT_065 branch for HCP
        assert not crystal_violations("dyn:FCC")

        bad = _save(om, "dyn:JCParameterBounds", {
            "hasTargetMaterial": "dyn:SvcControlled",
            "hasJCYieldStrength": {"lower_bound": 500, "upper_bound": 100}})
        assert any("must be below" in e for e in bad.errors)

    def test_a_vocabulary_term_is_its_label(self, om):
        result = _save(om, "dyn:SurfaceFinish", {"rdfs:label": "Bead blasted",
                                                 "rdfs:comment": {"text": "Granallado", "lang": "es"}})
        assert result.ok, (result.errors, result.gate_violations)
        assert result.individual_uri == DYN + "SurfaceFinish_Bead_blasted"
        node = URIRef(result.individual_uri)
        assert (node, RDFS.comment, Literal("Granallado", lang="es")) in result.graph
        assert any("Nothing to save" in e for e in _save(om, "dyn:SurfaceFinish", {}).errors)


# ============================================================================
# Update
# ============================================================================

class TestUpdate:
    def test_export_update_round_trip_keeps_creation(self, om):
        created = _created(om, _steel("SVCRT"))
        before = _entry(created.ttl_path, DYN + "SVCRT")
        values = individual_values("dyn:SVCRT", ontology_manager=om)
        assert values["uri"] == "dyn:SVCRT" and values["rdf:type"] == "dyn:SteelAlloy"
        assert values["dyn:hasDensity"] == {"value": 7.85, "unit": "unit:GM-PER-CentiM3",
                                            "uncertainty": 0.01, "source": "Literature",
                                            "citation": "ASM Handbook", "role": "Measured"}

        result = _save(om, None, values, mode="update", dry_run=False)
        assert result.written, (result.errors, result.gate_violations)
        after = _entry(result.ttl_path, DYN + "SVCRT")
        node = URIRef(DYN + "SVCRT")
        assert after.value(node, URIRef(HAS_CREATED_DATE)) == before.value(node, URIRef(HAS_CREATED_DATE))
        assert (node, URIRef(HAS_MODIFIED_BY), URIRef(USER)) in after
        for graph in (before, after):
            for stamp in ("hasModifiedBy", "hasModifiedDate", "hasAppVersion"):
                graph.remove((None, URIRef(DYN + stamp), None))
        assert isomorphic(before, after)
        om.reload_ontology()

    def test_a_field_left_out_is_cleared(self, om):
        _created(om, _steel("SVCCLR"))
        values = individual_values("dyn:SVCCLR", ontology_manager=om)
        del values["dyn:hasElasticModulus"]
        result = _save(om, None, values, mode="update")
        assert result.ok, result.errors
        assert (URIRef(DYN + "SVCCLR"), URIRef(DYN + "hasElasticModulus"), None) not in result.graph

    def test_flipping_the_flag_moves_the_entry(self, om):
        created = _created(om, _steel("SVCMV"))
        values = individual_values("dyn:SVCMV", ontology_manager=om)
        values["dyn:isExportControlled"] = True
        result = _save(om, None, values, mode="update", dry_run=False)
        assert result.written, (result.errors, result.gate_violations)
        assert result.moved_from == created.ttl_path
        assert result.ttl_path.parent == _cfg.config.RESTRICTED_INDIVIDUALS_DIR
        assert len(_entry(created.ttl_path, DYN + "SVCMV")) == 0
        assert len(_entry(result.ttl_path, DYN + "SVCMV")) > 0
        om.reload_ontology()

    def test_a_moved_entry_takes_its_consensus_run_along(self, om):
        """The run names the tests, so none of it may stay in the file that syncs."""
        created = _created(om, _steel("SVCMVC"))
        _add_consensus_speed(om, created.ttl_path, URIRef(DYN + "SVCMVC"))
        values = individual_values("dyn:SVCMVC", ontology_manager=om)
        values["dyn:isExportControlled"] = True
        result = _save(om, None, values, mode="update", dry_run=False)
        assert result.written, (result.errors, result.gate_violations)
        assert "SVC_Test_1" not in created.ttl_path.read_text(encoding="utf-8")
        assert "ConsensusActivity" not in created.ttl_path.read_text(encoding="utf-8")
        entry = _entry(result.ttl_path, DYN + "SVCMVC")
        speed = entry.value(URIRef(DYN + "SVCMVC"), URIRef(DYN + "hasWaveSpeed"))
        assert _consensus_tests(entry, speed) == [URIRef(DYN + "SVC_Test_1")]
        om.reload_ontology()

    def test_consensus_and_non_form_triples_are_kept(self, om):
        created = _created(om, _steel("SVCKEEP"))
        path, node = created.ttl_path, URIRef(DYN + "SVCKEEP")
        _add_consensus_speed(om, path, node,
                             (node, URIRef(DYN + "hasName"), Literal("not a form field")))

        values = individual_values("dyn:SVCKEEP", ontology_manager=om)
        assert values["dyn:hasWaveSpeed"]["source"] == "Consensus"
        assert "activity" not in values["dyn:hasWaveSpeed"]        # its run has no name to export
        result = _save(om, None, values, mode="update")
        assert result.ok, (result.errors, result.gate_violations)
        speed = result.graph.value(node, URIRef(DYN + "hasWaveSpeed"))
        assert _consensus_tests(result.graph, speed) == [URIRef(DYN + "SVC_Test_1")]
        assert (speed, URIRef(DC + "contributor"), None) not in result.graph
        assert (node, URIRef(DYN + "hasName"), Literal("not a form field")) in result.graph

        values["dyn:hasWaveSpeed"] = {"value": 4000, "unit": "unit:M-PER-SEC", "source": "User"}
        refused = _save(om, None, values, mode="update")
        assert any("owned by ConsensusRunner" in e for e in refused.errors)

    @pytest.mark.parametrize("edit, own_after", [
        (lambda speed: speed, 5110.2),
        (lambda speed: speed[::-1], 5110.2),
        (lambda speed: [s for s in speed if s["source"] == "Consensus"], 5110.2),
        (lambda speed: next(s for s in speed if s["source"] == "Consensus"), 5110.2),
        (lambda speed: {"value": 5200, "unit": "unit:M-PER-SEC", "source": "User"}, 5200.0),
        (lambda speed: None, None),
    ], ids=["as exported", "other order", "consensus alone, in a list", "consensus alone",
            "own value edited", "left out"])
    def test_consensus_beside_the_entrys_own_value(self, om, edit, own_after):
        """ST4140's wave speed: one entered, one from the tests."""
        code = f"SVCTWO{next(_CODES)}"
        created = _created(om, _steel(code, hasWaveSpeed={
            "value": 5110.2, "unit": "unit:M-PER-SEC", "source": "User", "citation": "sqrt(E/rho)"}))
        node, speed = URIRef(DYN + code), URIRef(DYN + "hasWaveSpeed")
        _add_consensus_speed(om, created.ttl_path, node)

        values = individual_values(f"dyn:{code}", ontology_manager=om)
        assert {v["source"] for v in values["dyn:hasWaveSpeed"]} == {"User", "Consensus"}
        values["dyn:hasWaveSpeed"] = edit(values["dyn:hasWaveSpeed"])
        result = _save(om, None, values, mode="update", dry_run=False)
        assert result.written, (result.errors, result.gate_violations)

        graph = _entry(result.ttl_path, str(node))
        by_source = {str(graph.value(v, URIRef(DC + "source"))): v for v in graph.objects(node, speed)}
        number = URIRef(QUDT + "numericValue")
        assert float(graph.value(by_source["Consensus"], number)) == 5000.0
        assert _consensus_tests(graph, by_source["Consensus"]) == [URIRef(DYN + "SVC_Test_1")]
        assert (by_source["Consensus"], URIRef(DC + "contributor"), None) not in graph
        if own_after is None:
            assert set(by_source) == {"Consensus"}
        else:
            assert float(graph.value(by_source["User"], number)) == pytest.approx(own_after)
        om.reload_ontology()

    def test_two_own_values_beside_a_consensus_one_are_refused(self, om):
        own = {"value": 5110.2, "unit": "unit:M-PER-SEC", "source": "User"}
        created = _created(om, _steel("SVCTHREE", hasWaveSpeed=own))
        _add_consensus_speed(om, created.ttl_path, URIRef(DYN + "SVCTHREE"))
        values = individual_values("dyn:SVCTHREE", ontology_manager=om)
        values["dyn:hasWaveSpeed"].append({**own, "source": "Literature"})
        result = _save(om, None, values, mode="update")
        assert any("takes one value beside" in e for e in result.errors), result.errors

    def test_edit_keeps_a_measurement_created_date(self, om):
        created = _created(om, _steel("SVCDATE"))
        stored = Graph()
        stored.parse(created.ttl_path, format="turtle")
        density = stored.value(URIRef(DYN + "SVCDATE"), URIRef(DYN + "hasDensity"))
        stored.set((density, URIRef(DC + "created"), Literal(date(2020, 1, 2))))
        stored.serialize(created.ttl_path, format="turtle")
        om.reload_ontology()
        values = individual_values("dyn:SVCDATE", ontology_manager=om)
        values["dyn:hasDensity"]["value"] = 7.9
        result = _save(om, None, values, mode="update")
        assert result.values[DYN + "hasDensity"]["created"] == date(2020, 1, 2)
        assert result.values[DYN + "hasElasticModulus"]["created"] == date.today()

    def test_update_needs_a_user_catalog_entry(self, om):
        assert any("needs 'uri'" in e for e in _save(om, "dyn:Material", {}, mode="update").errors)
        shipped = _save(om, None, {"uri": "dyn:Machining", "rdfs:label": "Machining"},
                        mode="update")
        assert any("not in the user catalog" in e for e in shipped.errors), shipped.errors


# ============================================================================
# A bounds card's value checksum
# ============================================================================

def _jc_corridors() -> dict:
    """A complete JC corridor set, in the properties' storage units."""
    return {
        "hasReferenceStrainRate": {"value": 1000, "unit": "unit:PER-SEC"},
        "hasJCYieldStrength": {"lower_bound": 100, "upper_bound": 500},
        "hasHardeningConstant": {"lower_bound": 100, "upper_bound": 800},
        "hasJCHardeningExponent": {"lower_bound": 0.05, "upper_bound": 0.6},
        "hasStrainRateCoefficient": {"lower_bound": 0.001, "upper_bound": 0.3},
        "hasThermalSofteningCoefficient": {"lower_bound": 0.8, "upper_bound": 1.5},
    }


def _za_corridors() -> dict:
    """A complete FCC ZA corridor set (no C6), in the properties' storage units."""
    return {
        "hasCrystalStructure": "dyn:FCC",
        "hasReferenceStrainRate": {"value": 1, "unit": "unit:PER-SEC"},
        "hasZAYieldStrength": {"lower_bound": 50, "upper_bound": 300},
        "hasZA_C2": {"lower_bound": 500, "upper_bound": 5000},
        "hasZA_C3": {"lower_bound": 0.001, "upper_bound": 0.01},
        "hasZA_C4": {"lower_bound": 0.00001, "upper_bound": 0.001},
        "hasZA_C5": {"lower_bound": 100, "upper_bound": 3000},
        "hasZAHardeningExponent": {"lower_bound": 0.2, "upper_bound": 0.8},
    }


class TestBoundsCardChecksum:
    """A bounds card saved from the catalog carries the checksum of its values.

    Every other card writer stamps one (run, ensemble and derived bounds
    cards); a run records the checksum of the bounds card it read and
    compares it with the card's now.  The catalog save stamps it on every
    save, create or update, open or restricted, from the values saved; the
    form has no field for it.
    """

    @staticmethod
    def _stamp(graph: Graph, uri: str) -> str:
        """The card's one checksum, asserted to be that of its values in *graph*."""
        node = URIRef(uri)
        assert len(list(graph.objects(node, URIRef(DYN + "hasChecksum")))) == 1
        stamp = read_checksums(graph, node, VALUE_DIGEST)
        assert stamp == {card_value_digest(graph, node)}, stamp
        return next(iter(stamp))

    @pytest.mark.parametrize("cls, corridors, edited", [
        ("dyn:JCParameterBounds", _jc_corridors, "dyn:hasHardeningConstant"),
        ("dyn:ZAParameterBounds", _za_corridors, "dyn:hasZA_C2"),
    ], ids=["JC", "ZA"])
    def test_create_and_update_stamp_the_values(self, om, cls, corridors, edited):
        code = f"SVCCK{cls[4:6]}"
        _created(om, _steel(code))
        created = _created(om, {"hasTargetMaterial": f"dyn:{code}",
                                "rdfs:label": f"{code} bounds", **corridors()}, cls=cls)
        assert created.gate.conforms and not created.restricted
        uri = created.individual_uri
        first = self._stamp(_entry(created.ttl_path, uri), uri)
        assert self._stamp(created.graph, uri) == first          # the graph the gate saw

        values = individual_values(uri, ontology_manager=om)
        assert not any("Checksum" in key for key in values)    # not a form field
        same = _save(om, None, values, mode="update", dry_run=False)
        assert same.written, (same.errors, same.gate_violations)
        assert self._stamp(_entry(same.ttl_path, uri), uri) == first
        om.reload_ontology()

        values = individual_values(uri, ontology_manager=om)
        values[edited] = {**values[edited], "upper_bound": values[edited]["upper_bound"] * 2}
        changed = _save(om, None, values, mode="update", dry_run=False)
        assert changed.written, (changed.errors, changed.gate_violations)
        assert self._stamp(_entry(changed.ttl_path, uri), uri) != first
        om.reload_ontology()

    def test_a_restricted_card_is_stamped(self, om):
        _created(om, _steel("SVCCKRX", isExportControlled=True))
        created = _created(om, {"hasTargetMaterial": "dyn:SVCCKRX",
                                "rdfs:label": "SVCCKRX bounds", **_jc_corridors()},
                           cls="dyn:JCParameterBounds")
        assert created.restricted
        self._stamp(_entry(created.ttl_path, created.individual_uri), created.individual_uri)

    def test_the_gate_checks_the_stamp(self, om):
        """A dry run shows the stamp; the gate holds it to dyn:ChecksumShape."""
        from dynamat.gui.parsers import IndividualWriter

        _created(om, _steel("SVCCKDRY"))
        result = _save(om, "dyn:JCParameterBounds", {
            "hasTargetMaterial": "dyn:SVCCKDRY", "rdfs:label": "SVCCKDRY bounds",
            **_jc_corridors()})
        assert result.ok and not result.written, (result.errors, result.gate_violations)
        self._stamp(result.graph, result.individual_uri)
        result.graph.set((URIRef(result.individual_uri), URIRef(DYN + "hasChecksum"),
                          Literal("not a checksum")))
        gate = IndividualWriter(om).validate_individual_graph(result.graph)
        assert any("SHA-256" in str(issue) for issue in gate.violations), gate.violations

    def test_the_stamp_is_not_input(self, om):
        result = _save(om, "dyn:JCParameterBounds", {
            "hasTargetMaterial": "dyn:SvcAlloy", "dyn:hasChecksum": "ab" * 32})
        assert any("hasChecksum" in e and "not a catalog form field" in e
                   for e in result.errors), result.errors

    def test_other_classes_are_not_stamped(self, om):
        result = _save(om, "dyn:Material", _steel("SVCCKMAT"))
        assert result.ok, (result.errors, result.gate_violations)
        assert (None, URIRef(DYN + "hasChecksum"), None) not in result.graph


def test_import_loads_no_qt():
    probe = textwrap.dedent("""
        import sys
        from dynamat.services.catalog import save_individual
        assert "PyQt6" not in sys.modules, sorted(m for m in sys.modules if "PyQt" in m)
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


# ============================================================================
# Value roles
# ============================================================================

class TestValueRole:
    """A catalog value's role is the caller's pick among the property's roles."""

    @staticmethod
    def _role_classes(result, prop):
        node = result.graph.value(URIRef(result.individual_uri), URIRef(DYN + prop))
        return {o for o in result.graph.objects(node, RDF.type)} - {URIRef(QUDT + "QuantityValue")}

    def test_given_role_types_the_value(self, om):
        result = _save(om, "dyn:Material", _steel(
            hasYieldStrength={"value": 300, "unit": "unit:MegaPA", "source": "Literature",
                              "citation": "AISI 4140 spec sheet", "role": "Specified"}))
        assert result.ok, (result.errors, result.gate_violations)
        assert result.values[DYN + "hasYieldStrength"]["role"] == "Specified"
        assert self._role_classes(result, "hasYieldStrength") == {URIRef(DYN + "SpecifiedValue")}
        # No role given: the property's entry role.
        assert self._role_classes(result, "hasDensity") == {URIRef(DYN + "MeasuredValue")}

    def test_unknown_role_is_refused(self, om):
        result = _save(om, "dyn:Material", _steel(
            hasYieldStrength={"value": 300, "unit": "unit:MegaPA", "source": "User",
                              "role": "Nominal"}))
        assert any("unknown role 'Nominal'" in e for e in result.errors), result.errors

    def test_a_role_the_property_does_not_hold_is_refused(self, om):
        """The reference strain rate is a chosen convention: Specified only."""
        result = _save(om, "dyn:JCParameterBounds", {
            "hasTargetMaterial": "dyn:SvcAlloy",
            "hasReferenceStrainRate": {"value": 1000, "unit": "unit:PER-SEC", "role": "Measured"},
        })
        assert any("is not one this property holds" in e for e in result.errors), result.errors

    def test_corridor_takes_a_role(self, om):
        # Its own material: test_bounds_card applies the SvcAlloy card.
        _created(om, _steel("SVCROLEBND"))
        result = _save(om, "dyn:JCParameterBounds", {
            "hasTargetMaterial": "dyn:SVCROLEBND", "rdfs:label": "SVC role JC bounds",
            "hasReferenceStrainRate": {"value": 1000, "unit": "unit:PER-SEC"},
            "hasJCYieldStrength": {"lower_bound": 0.1, "upper_bound": 0.5, "unit": "unit:GigaPA",
                                   "role": "Determined"},
            "hasHardeningConstant": {"lower_bound": 100, "upper_bound": 800},
            "hasJCHardeningExponent": {"lower_bound": 0.05, "upper_bound": 0.6},
            "hasStrainRateCoefficient": {"lower_bound": 0, "upper_bound": 0.3},
            "hasThermalSofteningCoefficient": {"lower_bound": 0.8, "upper_bound": 1.5},
        })
        assert result.ok, (result.errors, result.gate_violations)
        assert result.values[DYN + "hasJCYieldStrength"]["role"] == "Determined"
        roles = self._role_classes(result, "hasJCYieldStrength")
        assert URIRef(DYN + "DeterminedValue") in roles
        # No role given: a corridor is Specified where the property allows it.
        assert URIRef(DYN + "SpecifiedValue") in self._role_classes(result, "hasHardeningConstant")

    def test_export_update_keeps_the_role(self, om):
        _created(om, _steel("SVCROLE", hasYieldStrength={
            "value": 300, "unit": "unit:MegaPA", "source": "Literature", "role": "Specified"}))
        values = individual_values("dyn:SVCROLE", ontology_manager=om)
        assert values["dyn:hasYieldStrength"]["role"] == "Specified"
        result = _save(om, None, values, mode="update")
        assert result.ok, (result.errors, result.gate_violations)
        assert self._role_classes(result, "hasYieldStrength") == {URIRef(DYN + "SpecifiedValue")}
