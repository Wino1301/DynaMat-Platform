"""
Tests for :mod:`dynamat.services.designs` -- the headless geometry-design save.

Validates:

- A dry run gates and writes nothing; an applied create writes the
  form's record: the design class, the PhaseDescription link (the
  populated phase fields not stored), the writer's lattice fixups, the
  creation stamps.
- The class comes from ``class_uri`` or the values' ``rdf:type``; a
  monolithic design needs its material, a lattice design its topology
  and PhaseDescription.
- A controlled material routes the design to the restricted tree.
- The topology rules drop a hidden field, with a warning.
- Names (Q4, 2026-10-16): ``/``, spaces, dots and a leading ``-`` are
  refused; a name whose URI another design file gives (``-`` vs ``_``, or
  letter case) is refused on create and update; a URI that is already a
  catalog term is refused.
- An existing name is refused on create unless ``overwrite=True``, which
  writes the design fresh (no modification stamps).
- An update keeps the stored creation stamps, adds the modification
  stamps, keeps the stored triples the form does not govern (another
  subject in the file included), refuses a class change, a missing
  design and a move between the open and the restricted tree.
- ``design_values`` exports what an update takes (populated fields left
  out); no user or an unknown user is an error; a stamp is not an input.

Runs on the temporary data tree of ``conftest.py``; every test uses its
own design names (the tree lives for the module).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, RDFS

from dynamat.services import design_values, save_design

DYN = "https://dynamat.utep.edu/ontology#"
USER = "dyn:User_SvcTester"   # conftest.CATALOG_TTL

LATTICE = {
    "hasLatticeType": "dyn:GyroidLattice",
    "hasPhaseDescription": "dyn:SvcPhases",
    "hasCellLengthA": 1.0, "hasCellLengthB": 1.0, "hasCellLengthC": 1.0,
    "hasTPMSIsoOffset": 0.5,
}


@pytest.fixture
def om(service_ontology_manager):
    return service_ontology_manager


@pytest.fixture
def designs_dir(service_data_tree) -> Path:
    return service_data_tree / "data" / "lattice_designs"


@pytest.fixture
def restricted_designs_dir(service_data_tree) -> Path:
    return service_data_tree / "restricted" / "lattice_designs"


def _lattice(name: str, **extra) -> dict:
    return {"name": name, **LATTICE, **extra}


def _save(om, values, *, class_uri="dyn:LatticeDesign", mode="create", apply=True, **kw):
    return save_design(class_uri, values, USER, mode=mode, dry_run=not apply,
                       ontology_manager=om, **kw)


def _ok(result):
    assert result.ok, (result.errors, [i.get_display_message() for i in result.gate_violations])
    return result


def _graph(path: Path) -> Graph:
    g = Graph()
    g.parse(path, format="turtle")
    return g


class TestCreate:

    def test_dry_run_writes_nothing(self, om, designs_dir):
        result = _ok(_save(om, _lattice("Dry_01"), apply=False))
        assert not result.written
        assert result.design_uri == DYN + "Dry_01"
        assert result.ttl_path == designs_dir / "Dry_01.ttl"
        assert not result.ttl_path.exists()
        assert (URIRef(DYN + "Dry_01"), RDF.type, URIRef(DYN + "LatticeDesign")) in result.graph

    def test_lattice_create_writes_the_form_record(self, om, designs_dir):
        result = _ok(_save(om, _lattice("Lat_01")))
        assert result.written and result.ttl_path == designs_dir / "Lat_01.ttl"
        g, node = _graph(result.ttl_path), URIRef(DYN + "Lat_01")
        assert (node, RDF.type, URIRef(DYN + "LatticeDesign")) in g
        assert (node, URIRef(DYN + "hasPhaseDescription"), URIRef(DYN + "SvcPhases")) in g
        # The populated phase fields are the catalog PhaseDescription's, not stored.
        assert (node, URIRef(DYN + "hasPhase1Material"), None) not in g
        assert DYN + "hasPhase1Material" not in result.values
        # The writer's fixups: explicit orientation / origin-offset zeros.
        assert g.value(node, URIRef(DYN + "hasOrientationH")) == Literal(0)
        assert (node, URIRef(DYN + "hasCreatedBy"), URIRef(DYN + "User_SvcTester")) in g
        assert (node, URIRef(DYN + "hasModifiedBy"), None) not in g

    def test_monolithic_class_from_rdf_type(self, om, designs_dir):
        result = _ok(_save(om, {"name": "Mono_01", "rdf:type": "dyn:MonolithicDesign",
                                "hasDesignMaterial": "dyn:SvcAlloy"}, class_uri=None))
        g = _graph(result.ttl_path)
        node = URIRef(DYN + "Mono_01")
        assert (node, RDF.type, URIRef(DYN + "MonolithicDesign")) in g
        assert (node, URIRef(DYN + "hasDesignMaterial"), URIRef(DYN + "SvcAlloy")) in g

    def test_controlled_material_routes_restricted(self, om, restricted_designs_dir):
        result = _ok(_save(om, _lattice("Ctl_01", hasPhaseDescription="dyn:SvcControlledPhases")))
        assert result.restricted
        assert result.ttl_path == restricted_designs_dir / "Ctl_01.ttl"

    def test_hidden_field_dropped(self, om):
        result = _ok(_save(om, _lattice("Hid_01", hasStrutThicknessFraction=0.2), apply=False))
        assert DYN + "hasStrutThicknessFraction" not in result.values
        assert any("hasStrutThicknessFraction dropped" in w for w in result.warnings)

    @pytest.mark.parametrize(("values", "needs"), [
        ({"name": "Need_01", **{k: v for k, v in LATTICE.items() if k != "hasPhaseDescription"}},
         "needs a PhaseDescription"),
        ({"name": "Need_02", **{k: v for k, v in LATTICE.items() if k != "hasLatticeType"}},
         "needs a topology type"),
    ])
    def test_lattice_anchors_required(self, om, values, needs):
        result = _save(om, values, apply=False)
        assert any(needs in e for e in result.errors), result.errors

    def test_monolithic_material_required(self, om):
        result = _save(om, {"name": "Need_03"}, class_uri="dyn:MonolithicDesign", apply=False)
        assert any("needs a design material" in e for e in result.errors), result.errors

    def test_existing_name_refused_unless_overwrite(self, om):
        first = _ok(_save(om, _lattice("Over_01")))
        again = _save(om, _lattice("Over_01"))
        assert any("already exists" in e for e in again.errors), again.errors
        replaced = _ok(_save(om, _lattice("Over_01", hasTPMSIsoOffset=0.3), overwrite=True))
        g, node = _graph(first.ttl_path), URIRef(DYN + "Over_01")
        assert float(g.value(node, URIRef(DYN + "hasTPMSIsoOffset"))) == 0.3
        assert (node, URIRef(DYN + "hasModifiedBy"), None) not in g   # written fresh
        assert replaced.ttl_path == first.ttl_path

    def test_stamps_are_not_inputs(self, om):
        result = _save(om, _lattice("Stamp_01", hasCreatedBy=USER), apply=False)
        assert any("set by the service" in e for e in result.errors), result.errors


class TestNames:

    @pytest.mark.parametrize("name", ["a/b", "a b", "a.b", "-lead", ""])
    def test_bad_names_refused(self, om, designs_dir, name):
        result = _save(om, _lattice(name))
        assert result.errors and not result.written
        assert "/" not in name or not (designs_dir / "a").exists()

    def test_dash_underscore_collision(self, om):
        _ok(_save(om, _lattice("Clash-01")))
        for mode in ("create", "update"):
            result = _save(om, _lattice("Clash_01"), mode=mode)
            assert any("'Clash-01'" in e and "dyn:Clash_01" in e for e in result.errors), \
                result.errors

    def test_letter_case_collision(self, om):
        _ok(_save(om, _lattice("Case01")))
        result = _save(om, _lattice("case01"))
        assert any("'Case01'" in e for e in result.errors), result.errors

    def test_catalog_term_refused(self, om):
        result = _save(om, _lattice("SvcAlloy"), apply=False)
        assert any("already a catalog or ontology term" in e for e in result.errors), \
            result.errors


class TestUpdate:

    def test_keeps_creation_stamps_adds_modification(self, om):
        created = _ok(_save(om, _lattice("Upd_01")))
        node = URIRef(DYN + "Upd_01")
        stamp = _graph(created.ttl_path).value(node, URIRef(DYN + "hasCreatedDate"))
        values = design_values("Upd_01", ontology_manager=om)
        values["dyn:hasTPMSIsoOffset"] = 0.4
        _ok(_save(om, values, class_uri=None, mode="update"))
        g = _graph(created.ttl_path)
        assert g.value(node, URIRef(DYN + "hasCreatedDate")) == stamp
        assert (node, URIRef(DYN + "hasModifiedBy"), URIRef(DYN + "User_SvcTester")) in g
        assert g.value(node, URIRef(DYN + "hasModifiedDate")) is not None
        assert float(g.value(node, URIRef(DYN + "hasTPMSIsoOffset"))) == 0.4

    def test_keeps_ungoverned_triples(self, om):
        created = _ok(_save(om, _lattice("Keep_01")))
        rdfs = "http://www.w3.org/2000/01/rdf-schema#"
        with created.ttl_path.open("a", encoding="utf-8") as fh:
            fh.write(f'\ndyn:Keep_01 <{rdfs}comment> "kept note" .\n'
                     f'dyn:Keep_01_Note <{rdfs}label> "another subject" .\n')
        values = design_values("Keep_01", ontology_manager=om)
        _ok(_save(om, values, class_uri=None, mode="update"))
        g = _graph(created.ttl_path)
        assert (URIRef(DYN + "Keep_01"), RDFS.comment, Literal("kept note")) in g
        assert (URIRef(DYN + "Keep_01_Note"), RDFS.label, Literal("another subject")) in g

    def test_missing_design(self, om):
        result = _save(om, _lattice("Nope_01"), mode="update")
        assert any("No design 'Nope_01'" in e for e in result.errors), result.errors

    def test_class_change_refused(self, om):
        _ok(_save(om, {"name": "Mono_02", "hasDesignMaterial": "dyn:SvcAlloy"},
                  class_uri="dyn:MonolithicDesign"))
        result = _save(om, _lattice("Mono_02"), mode="update")
        assert any("is a dyn:MonolithicDesign" in e for e in result.errors), result.errors

    def test_move_between_trees_refused(self, om):
        _ok(_save(om, _lattice("Flip_01")))
        result = _save(om, _lattice("Flip_01", hasPhaseDescription="dyn:SvcControlledPhases"),
                       mode="update")
        assert any("cannot move between" in e for e in result.errors), result.errors

    def test_export_shape(self, om):
        _ok(_save(om, _lattice("Exp_01")))
        values = design_values("Exp_01", ontology_manager=om)
        assert values["name"] == "Exp_01"
        assert values["rdf:type"] == "dyn:LatticeDesign"
        assert values["dyn:hasLatticeType"] == "dyn:GyroidLattice"
        assert values["dyn:hasPhaseDescription"] == "dyn:SvcPhases"
        assert not any("Phase1" in key for key in values)
        assert not any("Created" in key for key in values)

    def test_export_missing(self, om):
        with pytest.raises(LookupError):
            design_values("Nope_02", ontology_manager=om)


class TestUser:

    def test_no_user(self, om):
        result = save_design("dyn:LatticeDesign", _lattice("User_01"), "", ontology_manager=om)
        assert any("No user" in e for e in result.errors), result.errors

    def test_unknown_user(self, om):
        result = save_design("dyn:LatticeDesign", _lattice("User_02"), "dyn:User_Nobody",
                             ontology_manager=om)
        assert any("not a known dyn:User" in e for e in result.errors), result.errors
