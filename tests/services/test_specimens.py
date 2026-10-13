"""
Tests for :mod:`dynamat.services.specimens` -- the headless specimen save.

Pins the contract the user set for the service (2026-10-13): derived
fields come from the ``gui:`` rules, never from the caller (a supplied
one that disagrees is an error); hidden fields are dropped as on the
form; create allocates the ID, routes export-controlled material to the
restricted tree, refuses an existing ID, stamps creation provenance and
strips batch-owned predicates; update rewrites only the predicates the
form governs and keeps every other triple; ``dry_run`` writes nothing.
Every test runs against the temporary data tree of ``conftest.py``.
"""

from __future__ import annotations

import itertools
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS

from dynamat.ontology.provenance import (
    HAS_CREATED_BY,
    HAS_CREATED_DATE,
    HAS_MODIFIED_BY,
)
from dynamat.services.specimens import save_specimen, specimen_values
from dynamat.sync.specimen_ids import next_free_specimen_id

DYN = "https://dynamat.utep.edu/ontology#"
USER = DYN + "User_SvcTester"   # conftest.CATALOG_TTL
CROSS_SECTION = DYN + "hasOriginalCrossSection"
_UPDATE_IDS = itertools.count(201)
QUDT = "http://qudt.org/schema/qudt/"


def _cylinder(**extra):
    values = {
        "dyn:hasMaterial": "dyn:SvcAlloy",
        "dyn:hasSpecimenRole": "dyn:TestSpecimen",
        "dyn:hasShape": "dyn:CylindricalShape",
        "dyn:hasOriginalDiameter": {"value": 6.35, "unit": "unit:MilliM", "uncertainty": 0.01},
        "dyn:hasOriginalHeight": 6.5,
    }
    values.update(extra)
    return values


@pytest.fixture
def om(service_ontology_manager):
    return service_ontology_manager


def _save(om, values, **kw):
    return save_specimen(values, USER, ontology_manager=om, **kw)


def _graph(path: Path) -> Graph:
    graph = Graph()
    graph.parse(path, format="turtle")
    return graph


def _qv(graph: Graph, subject: URIRef, prop: str) -> tuple[float, float | None, str]:
    node = graph.value(subject, URIRef(prop))
    unc = graph.value(node, URIRef(QUDT + "standardUncertainty"))
    return (float(graph.value(node, URIRef(QUDT + "numericValue"))),
            float(unc) if unc is not None else None,
            str(graph.value(node, URIRef(QUDT + "unit"))))


# ============================================================================
# Create
# ============================================================================

class TestCreateDryRun:
    def test_allocates_derives_and_writes_nothing(self, om, specimens_dir):
        expected_id = next_free_specimen_id("SVCA")
        result = _save(om, _cylinder())

        assert result.ok, (result.errors, result.gate_violations)
        assert result.dry_run and not result.written
        assert result.specimen_id == expected_id
        assert result.derived[DYN + "hasSpecimenID"] == expected_id
        assert result.ttl_path == specimens_dir / expected_id / f"{expected_id}_specimen.ttl"
        assert not result.folder.exists()
        area = result.derived[CROSS_SECTION]
        assert area["value"] == pytest.approx(31.6692174, rel=1e-6)
        assert area["uncertainty"] == pytest.approx(0.0997456, rel=1e-4)
        assert area["source"] == "Computed"
        assert result.values[HAS_CREATED_BY] == USER

    def test_strings_from_a_spreadsheet_are_coerced(self, om):
        result = _save(om, _cylinder(**{
            "hasOriginalHeight": "6.5",
            "hasOriginalDiameter": "6.35",
            "isCharacterizationRepresentative": "false",
        }))
        assert result.ok, result.errors
        assert result.values[DYN + "isCharacterizationRepresentative"] is False
        assert result.values[DYN + "hasOriginalHeight"]["value"] == 6.5


class TestCreateApply:
    def test_writes_record_folders_and_stamps(self, om):
        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0101"}), dry_run=False)

        assert result.ok and result.written, (result.errors, result.gate_violations)
        assert (result.folder / "raw").is_dir() and (result.folder / "processed").is_dir()
        graph = _graph(result.ttl_path)
        node = URIRef(DYN + "DYNML_SVCA_0101")
        assert (node, RDF.type, URIRef(DYN + "Specimen")) in graph
        assert graph.value(node, URIRef(HAS_CREATED_BY)) == URIRef(USER)
        assert graph.value(node, URIRef(HAS_CREATED_DATE)) is not None
        assert graph.value(node, URIRef(HAS_MODIFIED_BY)) is None
        value, unc, unit = _qv(graph, node, CROSS_SECTION)
        assert value == pytest.approx(31.66922, rel=1e-6)
        assert unc == pytest.approx(0.0997456, rel=1e-6)
        assert unit.endswith("MilliM2")

    def test_existing_id_is_an_error(self, om):
        first = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0102"}), dry_run=False)
        assert first.written
        again = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0102"}), dry_run=False)
        assert not again.ok and not again.written
        assert any("already exists" in e for e in again.errors)

    def test_export_controlled_material_routes_to_restricted(self, om, restricted_specimens_dir):
        result = _save(om, _cylinder(**{"dyn:hasMaterial": "dyn:SvcControlled"}), dry_run=False)
        assert result.ok and result.written, (result.errors, result.gate_violations)
        assert result.restricted
        assert result.folder.parent == restricted_specimens_dir
        assert result.specimen_id.startswith("DYNML-SVCX-")


class TestDerivedValues:
    def test_agreeing_derived_value_is_accepted(self, om):
        result = _save(om, _cylinder(**{
            "dyn:hasOriginalCrossSection": {"value": 31.66922, "unit": "unit:MilliM2",
                                            "uncertainty": 0.0997456},
        }))
        assert result.ok, result.errors

    def test_disagreeing_derived_value_is_an_error(self, om):
        result = _save(om, _cylinder(**{"dyn:hasOriginalCrossSection": 40.0}), dry_run=False)
        assert not result.ok and not result.written
        assert any("hasOriginalCrossSection" in e and "does not match" in e
                   for e in result.errors)

    def test_hidden_field_is_dropped_with_a_warning(self, om):
        result = _save(om, _cylinder(**{"dyn:hasOriginalLength": 3.0}))
        assert result.ok, result.errors
        assert DYN + "hasOriginalLength" not in result.values
        assert any("hasOriginalLength" in w for w in result.warnings)

    def test_id_not_matching_the_template_is_an_error(self, om):
        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-OTHER-0001"}))
        assert not result.ok
        assert any("hasSpecimenID" in e for e in result.errors)

    def test_batch_populates_material_and_its_fields_are_stripped(self, om):
        values = _cylinder(**{"dyn:hasSpecimenBatchID": "dyn:SvcBatch"})
        del values["dyn:hasMaterial"]
        result = _save(om, values)
        assert result.ok, (result.errors, result.gate_violations)
        assert result.values[DYN + "hasMaterial"] == DYN + "SvcAlloy"
        assert result.derived[DYN + "hasMaterial"] == DYN + "SvcAlloy"
        assert DYN + "hasManufacturingMethod" not in result.values

    def test_material_other_than_the_batch_is_an_error(self, om):
        result = _save(om, _cylinder(**{"dyn:hasSpecimenBatchID": "dyn:SvcBatch",
                                        "dyn:hasMaterial": "dyn:SvcControlled"}))
        assert not result.ok
        assert any("hasMaterial" in e and "read-only" in e for e in result.errors)


class TestInputErrors:
    def test_no_user(self, om):
        result = save_specimen(_cylinder(), "", ontology_manager=om)
        assert not result.ok and result.gate is None
        assert any("No user" in e for e in result.errors)

    def test_unknown_user(self, om):
        result = save_specimen(_cylinder(), "dyn:User_Nobody", ontology_manager=om)
        assert any("not a known dyn:User" in e for e in result.errors)

    def test_stamps_and_unknown_fields_are_refused(self, om):
        result = _save(om, _cylinder(**{"dyn:hasCreatedBy": USER, "dyn:hasNoSuchThing": 1}))
        assert any("set by the service" in e for e in result.errors)
        assert any("hasNoSuchThing" in e for e in result.errors)

    def test_unit_of_the_wrong_kind_is_refused(self, om):
        result = _save(om, _cylinder(**{
            "dyn:hasOriginalHeight": {"value": 6.5, "unit": "unit:KiloGM"}}))
        assert any("hasOriginalHeight" in e and "cannot be stored" in e for e in result.errors)

    def test_bad_mode_raises(self, om):
        with pytest.raises(ValueError):
            save_specimen(_cylinder(), USER, mode="upsert", ontology_manager=om)


# ============================================================================
# Update
# ============================================================================

@pytest.fixture
def stored_specimen(om):
    """A written specimen plus a non-form triple and an SHPB-test link on it."""
    seq = next(_UPDATE_IDS)
    specimen_id = f"DYNML-SVCA-{seq:04d}"
    result = _save(om, _cylinder(**{"dyn:hasSpecimenID": specimen_id}), dry_run=False)
    assert result.written, (result.errors, result.gate_violations)
    graph = _graph(result.ttl_path)
    node = URIRef(DYN + specimen_id.replace("-", "_"))
    test = URIRef(DYN + f"{specimen_id.replace('-', '_')}_SHPBTest_20260101")
    graph.add((node, URIRef(DYN + "hasSHPBCompressionTest"), test))
    graph.add((node, RDFS.comment, Literal("kept by an update")))
    graph.serialize(result.ttl_path, format="turtle")
    return specimen_id, result.ttl_path, node, test


class TestUpdate:
    def test_rewrites_governed_and_keeps_the_rest(self, om, stored_specimen):
        specimen_id, ttl, node, test = stored_specimen
        values = _cylinder(**{"dyn:hasSpecimenID": specimen_id,
                              "dyn:hasOriginalDiameter": 10.0})
        before_created = _graph(ttl).value(node, URIRef(HAS_CREATED_DATE))

        result = save_specimen(values, USER, mode="update", dry_run=False, ontology_manager=om)

        assert result.ok and result.written, (result.errors, result.gate_violations)
        graph = _graph(ttl)
        assert (node, URIRef(DYN + "hasSHPBCompressionTest"), test) in graph
        assert graph.value(node, RDFS.comment) == Literal("kept by an update")
        assert graph.value(node, URIRef(HAS_CREATED_DATE)) == before_created
        assert graph.value(node, URIRef(HAS_MODIFIED_BY)) == URIRef(USER)
        assert _qv(graph, node, DYN + "hasOriginalDiameter")[0] == 10.0
        assert _qv(graph, node, CROSS_SECTION)[0] == pytest.approx(78.53982, rel=1e-6)

    def test_omitted_governed_field_is_cleared(self, om, stored_specimen):
        specimen_id, ttl, node, _ = stored_specimen
        values = _cylinder(**{"dyn:hasSpecimenID": specimen_id,
                              "dyn:hasDescription": "first"})
        assert save_specimen(values, USER, mode="update", dry_run=False, ontology_manager=om).ok
        del values["dyn:hasDescription"]
        assert save_specimen(values, USER, mode="update", dry_run=False, ontology_manager=om).ok
        assert _graph(ttl).value(node, URIRef(DYN + "hasDescription")) is None

    def test_dry_run_leaves_the_file_alone(self, om, stored_specimen):
        specimen_id, ttl, _, _ = stored_specimen
        before = ttl.read_bytes()
        result = save_specimen(_cylinder(**{"dyn:hasSpecimenID": specimen_id,
                                            "dyn:hasOriginalHeight": 9.0}),
                               USER, mode="update", ontology_manager=om)
        assert result.ok and not result.written
        assert ttl.read_bytes() == before

    def test_changing_a_link_owned_elsewhere_is_an_error(self, om, stored_specimen):
        specimen_id, _, _, _ = stored_specimen
        result = save_specimen(
            _cylinder(**{"dyn:hasSpecimenID": specimen_id,
                         "dyn:hasSHPBCompressionTest": "dyn:SomeOtherTest"}),
            USER, mode="update", ontology_manager=om)
        assert any("hasSHPBCompressionTest" in e for e in result.errors)

    def test_missing_record_is_an_error(self, om):
        result = save_specimen(_cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0999"}),
                               USER, mode="update", ontology_manager=om)
        assert any("No specimen record" in e for e in result.errors)

    def test_exported_values_update_cleanly(self, om, stored_specimen):
        specimen_id, ttl, _, _ = stored_specimen
        exported = specimen_values(specimen_id, ontology_manager=om)
        assert exported["dyn:hasShape"] == "dyn:CylindricalShape"
        assert exported["dyn:hasOriginalCrossSection"]["unit"] == "unit:MilliM2"
        assert "dyn:hasCreatedBy" not in exported
        result = save_specimen(exported, USER, mode="update", ontology_manager=om)
        assert result.ok, (result.errors, result.gate_violations)


def test_services_import_without_pyqt6():
    """The service is for agents and CLIs: importing it loads no Qt."""
    probe = textwrap.dedent("""
        import sys
        import dynamat.services
        from dynamat.services.specimens import save_specimen
        assert "PyQt6" not in sys.modules, sorted(m for m in sys.modules if "PyQt" in m)
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                            text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
