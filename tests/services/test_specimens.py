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
from dynamat.sync.specimen_ids import (
    format_specimen_id,
    next_free_specimen_id,
    next_specimen_sequence,
)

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
        # An unchecked box is unfilled, as on the form (never saved).
        assert DYN + "isCharacterizationRepresentative" not in result.values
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
        assert DYN + "hasManufacturingMethod" not in result.derived   # stripped, not stored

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
        assert exported["dyn:hasOriginalDiameter"]["unit"] == "unit:MilliM"
        assert "dyn:hasOriginalCrossSection" not in exported      # derived, re-derived on update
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


# ============================================================================
# Hub ID claim
# ============================================================================

class _FakeHub:
    """Stands in for SyncManager: records sync_out calls, replays canned reports."""

    def __init__(self, repo_dir: Path, *reports):
        self.repo_dir = repo_dir
        self.reports = list(reports)
        self.calls: list[tuple[str, list[Path] | None]] = []

    def sync_out(self, message, paths=None):
        self.calls.append((message, paths))
        return self.reports.pop(0)


def _report(*, ok=True, pushed=True, conflict=False):
    from dynamat.sync.manager import SyncReport

    return SyncReport(action="sync_out", ok=ok, message="fake hub",
                      pushed=pushed, conflict=conflict)


@pytest.fixture
def repo_dir(service_data_tree):
    import dynamat.config as cfg

    return cfg.config.USER_DATA_DIR


class TestHubClaim:
    def test_confirmed(self, om, repo_dir):
        hub = _FakeHub(repo_dir, _report())
        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0301"}),
                       dry_run=False, sync_manager=hub)
        assert result.written and result.claim == "confirmed"
        assert hub.calls == [("Add specimen DYNML-SVCA-0301", [result.folder])]

    def test_unreachable_hub_is_provisional(self, om, repo_dir):
        hub = _FakeHub(repo_dir, _report(ok=False, pushed=False))
        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0302"}),
                       dry_run=False, sync_manager=hub)
        assert result.claim == "provisional" and result.ok
        assert any("could not be reached" in w for w in result.warnings)

    def test_contested_is_reported_not_changed(self, om, repo_dir):
        hub = _FakeHub(repo_dir, _report(ok=False, pushed=False, conflict=True))
        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0303"}),
                       dry_run=False, sync_manager=hub)
        assert result.claim == "contested"
        assert result.specimen_id == "DYNML-SVCA-0303" and result.renumbered_from is None
        assert result.ttl_path.exists()
        assert len(hub.calls) == 1
        assert any("renumber" in w for w in result.warnings)

    def test_contested_with_renumber_moves_to_a_free_id(self, om, repo_dir):
        hub = _FakeHub(repo_dir, _report(ok=False, pushed=False, conflict=True), _report())
        # The contested folder itself is counted: next free is past 0304.
        expected = format_specimen_id("SVCA", max(next_specimen_sequence("SVCA"), 305))
        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0304"}),
                       dry_run=False, renumber=True, sync_manager=hub)
        assert result.claim == "confirmed"
        assert result.renumbered_from == "DYNML-SVCA-0304"
        assert result.specimen_id == expected
        assert result.values[DYN + "hasSpecimenID"] == expected
        assert not (result.folder.parent / "DYNML-SVCA-0304").exists()
        graph = _graph(result.ttl_path)
        node = URIRef(DYN + expected.replace("-", "_"))
        assert graph.value(node, URIRef(DYN + "hasSpecimenID")) == Literal(
            expected, datatype=URIRef("http://www.w3.org/2001/XMLSchema#string"))
        assert [c[0] for c in hub.calls] == ["Add specimen DYNML-SVCA-0304",
                                            f"Add specimen {expected}"]

    def test_restricted_bundle_is_never_claimed(self, om, repo_dir):
        hub = _FakeHub(repo_dir)
        result = _save(om, _cylinder(**{"dyn:hasMaterial": "dyn:SvcControlled"}),
                       dry_run=False, sync_manager=hub)
        assert result.written and result.claim == "local" and hub.calls == []

    def test_dry_run_and_update_do_not_claim(self, om, repo_dir, stored_specimen):
        hub = _FakeHub(repo_dir)
        assert _save(om, _cylinder(), sync_manager=hub).claim == "not_attempted"
        specimen_id = stored_specimen[0]
        result = save_specimen(_cylinder(**{"dyn:hasSpecimenID": specimen_id}), USER,
                               mode="update", dry_run=False, ontology_manager=om,
                               sync_manager=hub)
        assert result.written and result.claim == "not_attempted"
        assert hub.calls == []

    def test_sync_off_is_local(self, om):
        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0306"}), dry_run=False)
        assert result.written and result.claim == "local"


class TestFormOptions:
    """The two options only the interactive form passes."""

    def test_overwrite_replaces_the_bundle_with_fresh_stamps(self, om):
        specimen_id = "DYNML-SVCA-0501"
        first = _save(om, _cylinder(**{"dyn:hasSpecimenID": specimen_id,
                                       "dyn:hasDescription": "old"}), dry_run=False)
        assert first.written
        graph = _graph(first.ttl_path)
        node = URIRef(DYN + "DYNML_SVCA_0501")
        graph.set((node, URIRef(HAS_CREATED_BY), URIRef(DYN + "User_Old")))
        graph.serialize(first.ttl_path, format="turtle")

        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": specimen_id}),
                       dry_run=False, overwrite=True)

        assert result.written and result.folder == first.folder
        graph = _graph(result.ttl_path)
        assert graph.value(node, URIRef(HAS_CREATED_BY)) == URIRef(USER)
        assert graph.value(node, URIRef(HAS_MODIFIED_BY)) is None
        assert graph.value(node, URIRef(DYN + "hasDescription")) is None

    def test_claim_false_skips_the_hub(self, om, repo_dir):
        hub = _FakeHub(repo_dir)
        result = _save(om, _cylinder(**{"dyn:hasSpecimenID": "DYNML-SVCA-0502"}),
                       dry_run=False, sync_manager=hub, claim=False)
        assert result.written and result.claim == "not_attempted" and hub.calls == []


class TestValueRole:
    """A measurement dict may carry its value role (as a loaded form value does)."""

    @staticmethod
    def _roles(graph: Graph, node: URIRef, prop: str) -> set:
        value = graph.value(node, URIRef(prop))
        return set(graph.objects(value, RDF.type)) - {URIRef(QUDT + "QuantityValue")}

    def test_role_is_stored_exported_and_kept_on_update(self, om):
        result = _save(om, _cylinder(**{
            "dyn:hasSpecimenID": "DYNML-SVCA-0110",
            "dyn:hasOriginalDiameter": {"value": 6.35, "unit": "unit:MilliM", "role": "Specified"},
        }), dry_run=False)
        assert result.ok and result.written, (result.errors, result.gate_violations)
        graph = _graph(result.ttl_path)
        node = URIRef(DYN + "DYNML_SVCA_0110")
        assert self._roles(graph, node, DYN + "hasOriginalDiameter") == {URIRef(DYN + "SpecifiedValue")}
        assert self._roles(graph, node, DYN + "hasOriginalHeight") == {URIRef(DYN + "MeasuredValue")}
        assert self._roles(graph, node, CROSS_SECTION) == {URIRef(DYN + "DeterminedValue")}

        exported = specimen_values("DYNML-SVCA-0110", ontology_manager=om)
        assert exported["dyn:hasOriginalDiameter"]["role"] == "Specified"
        again = save_specimen(exported, USER, mode="update", ontology_manager=om, dry_run=False)
        assert again.ok and again.written, (again.errors, again.gate_violations)
        graph = _graph(again.ttl_path)
        assert self._roles(graph, node, DYN + "hasOriginalDiameter") == {URIRef(DYN + "SpecifiedValue")}

    def test_a_role_the_property_does_not_hold_is_refused(self, om):
        """An original diameter is measured or specified (a nominal size), never determined."""
        result = _save(om, _cylinder(**{
            "dyn:hasOriginalDiameter": {"value": 6.35, "unit": "unit:MilliM", "role": "Determined"},
        }))
        assert any("hasOriginalDiameter" in e and "is not one this property holds" in e
                   for e in result.errors), result.errors
