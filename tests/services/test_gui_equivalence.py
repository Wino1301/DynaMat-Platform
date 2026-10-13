"""
Integration test: the specimen form and the save service write the same record.

The specimen form's save goes through
:func:`dynamat.services.specimens.save_specimen`; this module pins that
the same inputs entered through a real ``SpecimenFormWidget`` and handed
to the service directly give isomorphic graphs (the creation /
modification timestamps aside), for a create and for an update, and
that an update keeps a link the form does not own.

Workflow steps:
  1. Create: load the inputs into a fresh form (``set_form_data``, the
     ID included, so the rules settle the cross-section), save through
     the form, read the TTL; delete the bundle; save the same inputs
     through the service; compare.
  2. Update: write a record with the service, add an SHPB-test link and
     a non-form comment to its TTL; load it into the form, change the
     diameter, save; restore the TTL; update the same values through the
     service; compare, and check both kept the link and the comment.

Ontology Terms
--------------
- ``dyn:Specimen`` and its form fields; ``dyn:hasOriginalCrossSection``
  (derived, ``gui:specimen_c005``); ``dyn:hasSHPBCompressionTest`` (a
  link the SHPB wizard owns); ``dyn:hasCreatedDate`` /
  ``dyn:hasModifiedDate`` (the only triples allowed to differ).

Related Modules
---------------
- :mod:`dynamat.gui.widgets.forms.specimen_form` -- the GUI path.
- :mod:`dynamat.services.specimens` -- the service path.

Fixtures used:
  - ``service_data_tree`` / ``service_ontology_manager`` (conftest) --
    every data root redirected to a temp tree with a synthetic catalog.
  - ``qtbot`` (pytest-qt).
"""

from __future__ import annotations

import shutil
from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtWidgets import QMessageBox
from rdflib import Graph, Literal, URIRef
from rdflib.compare import graph_diff, isomorphic, to_isomorphic
from rdflib.namespace import RDF, RDFS

from dynamat.gui.widgets.forms import specimen_form as form_module
from dynamat.gui.widgets.forms.specimen_form import SpecimenFormWidget
from dynamat.ontology.provenance import HAS_CREATED_DATE, HAS_MODIFIED_DATE
from dynamat.ontology.rules.rule_evaluator import record_values
from dynamat.services.specimens import save_specimen

DYN = "https://dynamat.utep.edu/ontology#"
USER = DYN + "User_SvcTester"   # conftest.CATALOG_TTL
_TIMESTAMPS = (URIRef(HAS_CREATED_DATE), URIRef(HAS_MODIFIED_DATE))


def _inputs(specimen_id: str, diameter: float = 6.35) -> dict[str, Any]:
    return {
        DYN + "hasSpecimenID": specimen_id,
        DYN + "hasMaterial": DYN + "SvcAlloy",
        DYN + "hasSpecimenRole": [DYN + "TestSpecimen"],
        DYN + "hasShape": DYN + "CylindricalShape",
        DYN + "hasOriginalDiameter": {"pattern": "quantity_value", "value": diameter,
                                      "unit": "unit:MilliM", "uncertainty": 0.01},
        DYN + "hasOriginalHeight": {"pattern": "quantity_value", "value": 6.5,
                                    "unit": "unit:MilliM"},
        DYN + "isCharacterizationRepresentative": False,
    }


@pytest.fixture
def om(service_ontology_manager):
    return service_ontology_manager


@pytest.fixture
def page(qtbot, om, monkeypatch) -> SpecimenFormWidget:
    """A real specimen page with an active user; error popups fail the test."""
    def _fail(_parent, title, text, *a, **kw):
        raise AssertionError(f"{title}: {text}")

    monkeypatch.setattr(QMessageBox, "critical", _fail)
    monkeypatch.setattr(QMessageBox, "warning", _fail)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.StandardButton.Yes)
    monkeypatch.setattr(form_module, "push_saved_paths", lambda *a, **kw: None)
    widget = SpecimenFormWidget(om, main_window=SimpleNamespace(get_current_user=lambda: USER))
    qtbot.addWidget(widget)
    assert widget.form_widget is not None
    # Gate warnings / infos open a modal results dialog; accept it.
    monkeypatch.setattr(widget, "_show_validation_results",
                        lambda result, allow_save=True: QMessageBox.StandardButton.Ok)
    # get_form_data reads visible fields only, as on screen.
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _graph(path) -> Graph:
    graph = Graph()
    graph.parse(path, format="turtle")
    for prop in _TIMESTAMPS:
        graph.remove((None, prop, None))
    return graph


def _assert_isomorphic(gui: Graph, service: Graph) -> None:
    if isomorphic(gui, service):
        return
    _, only_gui, only_service = graph_diff(to_isomorphic(gui), to_isomorphic(service))
    pytest.fail("GUI and service graphs differ\n--- GUI only:\n"
                + only_gui.serialize(format="nt")
                + "--- service only:\n" + only_service.serialize(format="nt"))


def test_create_through_the_form_equals_the_service(page, om, specimens_dir):
    specimen_id = "DYNML-SVCA-0401"
    inputs = _inputs(specimen_id)
    folder = specimens_dir / specimen_id
    ttl = folder / f"{specimen_id}_specimen.ttl"

    assert page.form_builder.set_form_data(page.form_widget, inputs)
    page.current_specimen_uri = None            # a new specimen
    page.save_specimen()
    assert ttl.exists(), "the form did not save"
    gui = _graph(ttl)
    assert page.current_specimen_uri == DYN + "DYNML_SVCA_0401"

    shutil.rmtree(folder)
    result = save_specimen(inputs, USER, dry_run=False, ontology_manager=om)
    assert result.written, (result.errors, result.gate_violations)
    _assert_isomorphic(gui, _graph(ttl))


def test_update_through_the_form_equals_the_service_and_keeps_links(page, om, specimens_dir):
    specimen_id = "DYNML-SVCA-0402"
    created = save_specimen(_inputs(specimen_id), USER, dry_run=False, ontology_manager=om)
    assert created.written, (created.errors, created.gate_violations)
    ttl = created.ttl_path
    node = URIRef(DYN + "DYNML_SVCA_0402")
    test = URIRef(DYN + "DYNML_SVCA_0402_SHPBTest_20260101")
    stored = Graph()
    stored.parse(ttl, format="turtle")
    stored.add((node, URIRef(DYN + "hasSHPBCompressionTest"), test))
    stored.add((node, RDFS.comment, Literal("not a form field")))
    stored.serialize(ttl, format="turtle")
    original = ttl.read_bytes()

    # GUI: load the record, edit the diameter, save.
    loaded = record_values(stored, node)
    loaded[DYN + "hasOriginalDiameter"] = {
        "pattern": "quantity_value", "value": 10.0,
        "unit": "http://qudt.org/vocab/unit/MilliM", "uncertainty": 0.01,
    }
    page.load_specimen_data(loaded)
    page.current_specimen_uri = str(node)
    page.save_specimen()
    gui = _graph(ttl)

    # Service: the same edit on the same stored record.
    ttl.write_bytes(original)
    result = save_specimen(_inputs(specimen_id, diameter=10.0), USER, mode="update",
                           dry_run=False, ontology_manager=om)
    assert result.written, (result.errors, result.gate_violations)
    service = _graph(ttl)

    for graph in (gui, service):
        assert (node, URIRef(DYN + "hasSHPBCompressionTest"), test) in graph
        assert (node, RDFS.comment, Literal("not a form field")) in graph
        assert (node, RDF.type, URIRef(DYN + "Specimen")) in graph
    _assert_isomorphic(gui, service)
