"""
Integration test: the catalog editor and the catalog save service write the same entry.

The catalog editor's save goes through
:func:`dynamat.services.catalog.save_individual`; this module pins that
the same inputs entered through a real ``IndividualManagerWidget`` and
handed to the service directly give isomorphic entries (the record
timestamps aside), for the class families the editor handles
differently: a Material with provenanced measurements (subclass combo,
citation, contributor / created stamps), a Bar (the cross-section rule,
the stock-derived URI), a JC bounds card (corridors), a flat vocabulary
class (label and comment only) and a User; and for an update (load,
edit, save), also of a bounds card, whose value checksum (not a form
field) a re-save keeps and an edit restamps.

Workflow steps (per case):
  1. Build the class's form in the editor, fill it (``set_form_data``,
     the Class Type combo, the RDF Metadata band), save through the
     editor, read the entry from its file.
  2. Restore the file and reload; save the same inputs through the
     service; compare.

Ontology Terms
--------------
- ``dyn:SteelAlloy`` / ``dyn:StrikerBar`` / ``dyn:JCParameterBounds`` /
  ``dyn:SurfaceFinish`` / ``dyn:User`` / ``dyn:StrainGauge`` -- the cases
- ``dyn:hasOriginalCrossSection`` -- derived (``gui:bar_c001``)
- ``dc:source`` / ``dc:contributor`` / ``dc:created`` -- measurement provenance
- ``dyn:hasCreatedDate`` / ``dyn:hasModifiedDate`` -- the only triples
  allowed to differ

Related Modules
---------------
- :mod:`dynamat.gui.widgets.forms.individual_manager` -- the GUI path.
- :mod:`dynamat.services.catalog` -- the service path.

Fixtures used:
  - ``service_data_tree`` / ``service_ontology_manager`` (conftest).
  - ``qtbot`` (pytest-qt).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtWidgets import QMessageBox
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.compare import graph_diff, isomorphic, to_isomorphic

from dynamat.gui.widgets.forms.individual_manager import IndividualManagerWidget
from dynamat.ontology.provenance import HAS_CREATED_DATE, HAS_MODIFIED_DATE
from dynamat.services.catalog import save_individual

DYN = "https://dynamat.utep.edu/ontology#"
UNIT = "http://qudt.org/vocab/unit/"
USER = DYN + "User_SvcTester"   # conftest.CATALOG_TTL
_TIMESTAMPS = (URIRef(HAS_CREATED_DATE), URIRef(HAS_MODIFIED_DATE))


def _qv(value: float, unit: str, *, source: str | None = None, citation: str | None = None,
        uncertainty: float | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"pattern": "quantity_value", "value": value, "unit": UNIT + unit}
    if uncertainty is not None:
        entry["uncertainty"] = uncertainty
    if source:
        entry["source"] = source
    if citation:
        entry["citation"] = citation
    return entry


def _bounds(lower: float, upper: float, unit: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {"pattern": "bounds", "lower_bound": lower, "upper_bound": upper}
    if unit:
        entry["unit"] = UNIT + unit
    return entry


@pytest.fixture
def om(service_ontology_manager):
    return service_ontology_manager


@pytest.fixture
def pushed() -> list:
    return []


@pytest.fixture
def editor(qtbot, om, monkeypatch, pushed) -> IndividualManagerWidget:
    """A real catalog editor with an active user; error popups fail the test."""
    def _fail(_parent, title, text, *a, **kw):
        raise AssertionError(f"{title}: {text}")

    monkeypatch.setattr(QMessageBox, "critical", _fail)
    monkeypatch.setattr(QMessageBox, "warning", _fail)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    window = SimpleNamespace(get_current_user=lambda: USER,
                             push_data_change=lambda message, paths: pushed.append(paths))
    widget = IndividualManagerWidget(om, main_window=window)
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _fill(editor, qtbot, class_uri: str, fields: dict[str, Any], *, rdf_type: str | None = None,
          label: str = "", comment: str = "") -> None:
    editor.current_class_uri = class_uri
    editor._generate_form_for_class(class_uri)
    if rdf_type is not None:
        index = editor.class_type_combo.findData(rdf_type)
        assert index >= 0, rdf_type
        editor.class_type_combo.setCurrentIndex(index)
    if fields:
        assert editor.form_builder.set_form_data(editor.current_form_widget, fields)
    editor.label_edit.setText(label)
    editor.comment_edit.setText(comment)
    qtbot.wait(50)                              # let the rules settle (calculations)


def _entry(path: Path, uri: str) -> Graph:
    src, out = Graph(), Graph()
    src.parse(path, format="turtle")

    def add(subject):
        for p, o in src.predicate_objects(subject):
            if p in _TIMESTAMPS:
                continue
            out.add((subject, p, o))
            if isinstance(o, BNode):
                add(o)
    add(URIRef(uri))
    return out


def _assert_isomorphic(gui: Graph, service: Graph) -> None:
    assert len(gui) > 0, "the editor wrote nothing"
    if isomorphic(gui, service):
        return
    _, only_gui, only_service = graph_diff(to_isomorphic(gui), to_isomorphic(service))
    pytest.fail("Editor and service entries differ\n--- editor only:\n"
                + only_gui.serialize(format="nt")
                + "--- service only:\n" + only_service.serialize(format="nt"))


def _gui_then_service(editor, om, pushed, class_uri: str, fields: dict[str, Any],
                      service_values: dict[str, Any]) -> None:
    """Save through the editor, restore, save through the service; compare."""
    editor.save_individual()
    uri = editor.current_individual_uri
    assert uri, "the editor did not save"
    path = pushed[-1][0]
    gui = _entry(path, uri)

    _remove(om, path, uri)
    om.reload_ontology()
    result = save_individual(class_uri, service_values, USER, dry_run=False,
                             ontology_manager=om)
    assert result.written, (result.errors, result.gate_violations)
    assert result.individual_uri == uri and result.ttl_path == path
    _assert_isomorphic(gui, _entry(path, uri))
    om.reload_ontology()


def _remove(om, path: Path, uri: str) -> None:
    """Take the editor's entry out of its file again (the service then re-creates it)."""
    from dynamat.gui.parsers import IndividualWriter

    assert IndividualWriter(om).delete_individual(uri, path)


# ============================================================================
# Create
# ============================================================================

def test_material_with_provenanced_measurements(editor, qtbot, om, pushed):
    fields = {
        DYN + "hasMaterialName": "GUI steel",
        DYN + "hasMaterialCode": "GUIST",
        DYN + "hasDensity": _qv(7.85, "GM-PER-CentiM3", uncertainty=0.01, source="Literature",
                                citation="ASM Handbook Vol. 1"),
        DYN + "hasElasticModulus": _qv(205000.0, "MegaPA", source="User"),
        DYN + "hasYieldStrength": _qv(0.47, "GigaPA", source="Experimental"),
    }
    _fill(editor, qtbot, "dyn:Material", fields, rdf_type="dyn:SteelAlloy",
          label="GUI steel", comment="equivalence case")
    service = {**fields, "rdf:type": "dyn:SteelAlloy", "rdfs:label": "GUI steel",
               "rdfs:comment": "equivalence case"}
    _gui_then_service(editor, om, pushed, "dyn:Material", fields, service)


def test_bar_with_its_cross_section_rule(editor, qtbot, om, pushed):
    fields = {
        DYN + "hasMaterial": DYN + "C350_Maraging",
        DYN + "hasOriginalLength": _qv(609.6, "MilliM", source="User"),
        DYN + "hasOriginalDiameter": _qv(9.525, "MilliM", uncertainty=0.005, source="Literature"),
    }
    _fill(editor, qtbot, "dyn:Bar", fields, rdf_type="dyn:StrikerBar", label="GUI striker")
    service = {**fields, "rdf:type": "dyn:StrikerBar", "rdfs:label": "GUI striker"}
    _gui_then_service(editor, om, pushed, "dyn:Bar", fields, service)
    assert editor.current_individual_uri == DYN + "StrikerBar_SC350_2ft_0375in"


def test_jc_bounds_card(editor, qtbot, om, pushed):
    fields = {
        DYN + "hasTargetMaterial": DYN + "SvcAlloy",
        DYN + "hasReferenceStrainRate": _qv(2000.0, "PER-SEC"),
        DYN + "hasJCYieldStrength": _bounds(150.0, 400.0, "MegaPA"),
        DYN + "hasHardeningConstant": _bounds(100.0, 900.0, "MegaPA"),
        DYN + "hasJCHardeningExponent": _bounds(0.05, 0.6),
        DYN + "hasStrainRateCoefficient": _bounds(0.001, 0.2),
        DYN + "hasThermalSofteningCoefficient": _bounds(0.8, 1.4),
    }
    _fill(editor, qtbot, "dyn:JCParameterBounds", fields, label="GUI JC bounds")
    service = {**fields, "rdfs:label": "GUI JC bounds"}
    _gui_then_service(editor, om, pushed, "dyn:JCParameterBounds", fields, service)
    assert editor.current_individual_uri == DYN + "SvcAlloy_JCBounds"


def test_flat_vocabulary_class(editor, qtbot, om, pushed):
    _fill(editor, qtbot, "dyn:SurfaceFinish", {}, label="GUI lapped", comment="Lapped")
    service = {"rdfs:label": "GUI lapped", "rdfs:comment": "Lapped"}
    _gui_then_service(editor, om, pushed, "dyn:SurfaceFinish", {}, service)
    assert editor.current_individual_uri == DYN + "SurfaceFinish_GUI_lapped"


def test_user(editor, qtbot, om, pushed):
    fields = {DYN + "hasFirstName": "Grace", DYN + "hasLastName": "Hopper",
              DYN + "hasEmail": "grace@example.org"}
    _fill(editor, qtbot, "dyn:User", fields, label="Grace Hopper")
    service = {**fields, "rdfs:label": "Grace Hopper"}
    _gui_then_service(editor, om, pushed, "dyn:User", fields, service)
    assert editor.current_individual_uri == DYN + "User_GraceHopper"


# ============================================================================
# Update
# ============================================================================

def test_update_a_loaded_entry(editor, qtbot, om, pushed):
    fields = {
        DYN + "hasGaugeFactor": _qv(2.06, "NUM", uncertainty=0.01, source="Literature",
                                    citation="datasheet"),
        DYN + "hasGaugeResistance": _qv(120.0, "OHM", source="Literature"),
        # Given: an editor date widget opens on today, the service leaves an
        # unsupplied date unset (the specimen service's documented difference).
        DYN + "hasInstallationDate": "2024-01-15",
    }
    created = save_individual("dyn:StrainGauge", {**fields, "rdfs:label": "GUI gauge"}, USER,
                              dry_run=False, ontology_manager=om)
    assert created.written, (created.errors, created.gate_violations)
    om.reload_ontology()
    uri, path = created.individual_uri, created.ttl_path
    original = path.read_bytes()

    # Editor: load the entry (the Load Existing flow without its dialog), edit, save.
    editor.current_class_uri = "dyn:StrainGauge"
    editor._generate_form_for_class("dyn:StrainGauge")
    loaded = editor.individual_writer.read_individual_data(uri)
    editor.form_builder.set_form_data(
        editor.current_form_widget,
        {k: v for k, v in loaded.items() if k.startswith(DYN) and "Created" not in k
         and "Modified" not in k and "AppVersion" not in k})
    editor._populate_rdf_metadata(uri)
    editor.current_individual_uri, editor.is_edit_mode = uri, True
    gauge_factor = editor.current_form_widget.form_fields[DYN + "hasGaugeFactor"].widget
    gauge_factor.setValue(2.11)
    qtbot.wait(50)                              # the loaded form is on screen
    editor.save_individual()
    gui = _entry(path, uri)

    path.write_bytes(original)
    om.reload_ontology()
    edited = {**fields, DYN + "hasGaugeFactor": {**fields[DYN + "hasGaugeFactor"], "value": 2.11},
              "rdfs:label": "GUI gauge", "uri": uri}
    result = save_individual("dyn:StrainGauge", edited, USER, mode="update", dry_run=False,
                             ontology_manager=om)
    assert result.written, (result.errors, result.gate_violations)
    _assert_isomorphic(gui, _entry(path, uri))
    om.reload_ontology()


def test_update_a_loaded_bounds_card_restamps_its_values(editor, qtbot, om, pushed):
    """A re-save keeps the card's one checksum; an edit restamps it from the new values.

    The checksum is not a form field: the load hands it to the form, which
    has no widget for it, and the save stamps it from the values saved.
    """
    from dynamat.ontology.card_digest import card_value_digest
    from dynamat.ontology.payload_checksum import VALUE_DIGEST, read_checksums

    material = save_individual("dyn:Material", {
        "rdf:type": "dyn:SteelAlloy", "rdfs:label": "GUI stamped",
        "hasMaterialName": "GUI stamped", "hasMaterialCode": "GUISTAMP"},
        USER, dry_run=False, ontology_manager=om)
    assert material.written, (material.errors, material.gate_violations)
    om.reload_ontology()
    fields = {
        DYN + "hasTargetMaterial": DYN + "GUISTAMP",
        DYN + "hasReferenceStrainRate": _qv(1000.0, "PER-SEC"),
        DYN + "hasJCYieldStrength": _bounds(150.0, 400.0, "MegaPA"),
        DYN + "hasHardeningConstant": _bounds(100.0, 900.0, "MegaPA"),
        DYN + "hasJCHardeningExponent": _bounds(0.05, 0.6),
        DYN + "hasStrainRateCoefficient": _bounds(0.001, 0.2),
        DYN + "hasThermalSofteningCoefficient": _bounds(0.8, 1.4),
    }
    created = save_individual("dyn:JCParameterBounds", {**fields, "rdfs:label": "GUI stamped JC"},
                              USER, dry_run=False, ontology_manager=om)
    assert created.written, (created.errors, created.gate_violations)
    om.reload_ontology()
    uri, path, node = created.individual_uri, created.ttl_path, URIRef(created.individual_uri)
    original = path.read_bytes()
    first = read_checksums(_entry(path, uri), node, VALUE_DIGEST)
    assert len(first) == 1

    editor.current_class_uri = "dyn:JCParameterBounds"
    editor._generate_form_for_class("dyn:JCParameterBounds")
    loaded = editor.individual_writer.read_individual_data(uri)
    assert DYN + "hasChecksum" in loaded
    assert DYN + "hasChecksum" not in editor.current_form_widget.form_fields
    editor.form_builder.set_form_data(
        editor.current_form_widget,
        {k: v for k, v in loaded.items() if k.startswith(DYN) and "Created" not in k
         and "Modified" not in k and "AppVersion" not in k})
    editor._populate_rdf_metadata(uri)
    editor.current_individual_uri, editor.is_edit_mode = uri, True
    qtbot.wait(50)
    editor.save_individual()                                  # nothing edited
    assert read_checksums(_entry(path, uri), node, VALUE_DIGEST) == first

    edited = _bounds(100.0, 1200.0, "MegaPA")
    editor.form_builder.set_form_data(editor.current_form_widget,
                                      {DYN + "hasHardeningConstant": edited})
    qtbot.wait(50)
    editor.save_individual()
    gui = _entry(path, uri)
    assert read_checksums(gui, node, VALUE_DIGEST) == {card_value_digest(gui, node)} != first

    path.write_bytes(original)
    om.reload_ontology()
    result = save_individual("dyn:JCParameterBounds", {
        **fields, DYN + "hasHardeningConstant": edited, "rdfs:label": "GUI stamped JC",
        "uri": uri}, USER, mode="update", dry_run=False, ontology_manager=om)
    assert result.written, (result.errors, result.gate_violations)
    _assert_isomorphic(gui, _entry(path, uri))
    om.reload_ontology()


def test_update_keeps_a_consensus_value_beside_the_entrys_own(editor, qtbot, om, pushed):
    """The editor shows the entry's own wave speed; a save of another field keeps both.

    The field used to load empty (it got a list), so the save deleted both.
    """
    speed, source = URIRef(DYN + "hasWaveSpeed"), URIRef("http://purl.org/dc/terms/source")
    created = save_individual("dyn:Material", {
        "rdf:type": "dyn:SteelAlloy", "rdfs:label": "Two speeds",
        "hasMaterialName": "Two speeds", "hasMaterialCode": "GUITWO",
        "hasWaveSpeed": _qv(5110.2, "M-PER-SEC", source="User")},
        USER, dry_run=False, ontology_manager=om)
    assert created.written, (created.errors, created.gate_violations)
    uri, path = created.individual_uri, created.ttl_path
    stored = Graph().parse(path, format="turtle")
    own, consensus = stored.value(URIRef(uri), speed), BNode()
    for p, o in list(stored.predicate_objects(own)):
        if str(p) not in (str(source), "http://purl.org/dc/terms/contributor"):
            stored.add((consensus, p, o))
    stored.add((consensus, source, Literal("Consensus")))
    stored.add((URIRef(uri), speed, consensus))
    stored.serialize(path, format="turtle")
    om.reload_ontology()

    editor.current_class_uri = "dyn:Material"
    editor._generate_form_for_class("dyn:Material")
    loaded = editor.individual_writer.read_individual_data(uri)
    editor.form_builder.set_form_data(
        editor.current_form_widget,
        {k: v for k, v in loaded.items() if k.startswith(DYN) and "Created" not in k
         and "Modified" not in k and "AppVersion" not in k})
    editor._populate_rdf_metadata(uri)
    editor._populate_class_type(uri)
    editor.current_individual_uri, editor.is_edit_mode = uri, True
    assert editor.current_form_widget.form_fields[str(speed)].widget.getData()["source"] == "User"
    editor.current_form_widget.form_fields[DYN + "hasMaterialName"].widget.setText("Edited")
    qtbot.wait(50)
    editor.save_individual()

    entry = _entry(path, uri)
    assert str(entry.value(URIRef(uri), URIRef(DYN + "hasMaterialName"))) == "Edited"
    assert sorted(str(entry.value(v, source)) for v in entry.objects(URIRef(uri), speed)) == [
        "Consensus", "User"]
    om.reload_ontology()
