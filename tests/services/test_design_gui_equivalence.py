"""
Integration test: the design form and the design save service write the same design.

``LatticeDesignFormWidget`` saves through
:func:`dynamat.services.designs.save_design`; this module pins that the
same inputs entered through a real form and handed to the service
directly give isomorphic designs (the record timestamps aside), for a
lattice and a monolithic design, and the form's own save behaviour:

- a loaded design saved under its own name is an update (creation stamps
  kept, modification stamps added), and so is a second Save after a
  create;
- "Overwrite Design?" answered No writes nothing; Yes writes the design
  fresh;
- a save the service refuses (a "-" / "_" name clash) shows the reason,
  writes nothing and pushes nothing;
- the hub push carries the written file.

Workflow steps (per equivalence case):
  1. Fill the tab (``set_form_data``, the name field), save through the
     form, read the design from its file.
  2. Delete the file; save the same inputs through the service; compare.

Ontology Terms
--------------
- ``dyn:LatticeDesign`` / ``dyn:MonolithicDesign`` -- the cases
- ``dyn:hasPhaseDescription`` -- populates the phase fields (not stored)
- ``dyn:hasCreatedDate`` / ``dyn:hasModifiedDate`` -- the only triples
  allowed to differ

Related Modules
---------------
- :mod:`dynamat.gui.widgets.lattice.design_form_widget` -- the GUI path.
- :mod:`dynamat.services.designs` -- the service path.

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
from rdflib import BNode, Graph, URIRef
from rdflib.compare import graph_diff, isomorphic, to_isomorphic

from dynamat.gui.widgets.lattice.design_form_widget import LatticeDesignFormWidget
from dynamat.ontology.provenance import HAS_CREATED_DATE, HAS_MODIFIED_DATE
from dynamat.services.designs import save_design

DYN = "https://dynamat.utep.edu/ontology#"
UNIT = "http://qudt.org/vocab/unit/"
USER = DYN + "User_SvcTester"   # conftest.CATALOG_TTL
_TIMESTAMPS = (URIRef(HAS_CREATED_DATE), URIRef(HAS_MODIFIED_DATE))

LATTICE_FIELDS = {
    DYN + "hasLatticeType": DYN + "GyroidLattice",
    DYN + "hasPhaseDescription": DYN + "SvcPhases",
    DYN + "hasCellLengthA": {"pattern": "quantity_value", "value": 1.5, "unit": UNIT + "MilliM"},
    DYN + "hasCellLengthB": {"pattern": "quantity_value", "value": 1.5, "unit": UNIT + "MilliM"},
    DYN + "hasCellLengthC": {"pattern": "quantity_value", "value": 1.5, "unit": UNIT + "MilliM"},
    DYN + "hasTPMSIsoOffset": 0.5,
}


@pytest.fixture
def om(service_ontology_manager):
    return service_ontology_manager


@pytest.fixture
def pushed() -> list:
    return []


@pytest.fixture
def answers() -> list:
    """Replies the form's question dialogs get, in order (default Yes)."""
    return []


@pytest.fixture
def warnings_shown() -> list:
    return []


@pytest.fixture
def form(qtbot, om, monkeypatch, pushed, answers, warnings_shown) -> LatticeDesignFormWidget:
    """A real design form with an active user; a critical popup fails the test."""
    def _fail(_parent, title, text, *a, **kw):
        raise AssertionError(f"{title}: {text}")

    def _question(*_a, **_kw):
        return answers.pop(0) if answers else QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "critical", _fail)
    monkeypatch.setattr(QMessageBox, "warning",
                        lambda _p, title, text, *a, **kw: warnings_shown.append((title, text)))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "question", _question)
    window = SimpleNamespace(get_current_user=lambda: USER,
                             push_data_change=lambda message, paths: pushed.append(paths))
    widget = LatticeDesignFormWidget(om, main_window=window)
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _fill(form, qtbot, tab: int, name: str, fields: dict[str, Any]):
    form.tabs.setCurrentIndex(tab)
    sub = form._active_form()
    sub.clear()
    sub.name_edit.setText(name)
    assert sub.form_builder.set_form_data(sub.form_widget, fields)
    qtbot.wait(50)                              # let the rules settle (populate)
    return sub


def _design(path: Path, name: str) -> Graph:
    src, out = Graph(), Graph()
    src.parse(path, format="turtle")

    def add(subject):
        for p, o in src.predicate_objects(subject):
            if p in _TIMESTAMPS:
                continue
            out.add((subject, p, o))
            if isinstance(o, BNode):
                add(o)
    add(URIRef(DYN + name))
    return out


def _assert_isomorphic(gui: Graph, service: Graph) -> None:
    assert len(gui) > 0, "the form wrote nothing"
    if isomorphic(gui, service):
        return
    _, only_gui, only_service = graph_diff(to_isomorphic(gui), to_isomorphic(service))
    pytest.fail("Form and service designs differ\n--- form only:\n"
                + only_gui.serialize(format="nt")
                + "--- service only:\n" + only_service.serialize(format="nt"))


def _gui_then_service(form, om, pushed, name: str, class_uri: str,
                      service_values: dict[str, Any]) -> None:
    """Save through the form, delete, save through the service; compare."""
    form._on_save()
    assert pushed, "the form did not save"
    path = Path(pushed[-1][0])
    assert path.name == f"{name}.ttl"
    gui = _design(path, name)
    path.unlink()
    result = save_design(class_uri, {"name": name, **service_values}, USER, dry_run=False,
                         ontology_manager=om)
    assert result.written, (result.errors, result.gate_violations)
    assert result.ttl_path == path
    _assert_isomorphic(gui, _design(path, name))


def test_lattice_design(form, qtbot, om, pushed):
    _fill(form, qtbot, 0, "Gui_Lat_01", LATTICE_FIELDS)
    _gui_then_service(form, om, pushed, "Gui_Lat_01", "dyn:LatticeDesign", LATTICE_FIELDS)


def test_monolithic_design(form, qtbot, om, pushed):
    fields = {DYN + "hasDesignMaterial": DYN + "SvcAlloy"}
    _fill(form, qtbot, 1, "Gui_Mono_01", fields)
    _gui_then_service(form, om, pushed, "Gui_Mono_01", "dyn:MonolithicDesign", fields)


def test_second_save_is_an_update(form, qtbot, om, pushed):
    sub = _fill(form, qtbot, 0, "Gui_Lat_02", LATTICE_FIELDS)
    form._on_save()
    path = Path(pushed[-1][0])
    node = URIRef(DYN + "Gui_Lat_02")
    first = Graph().parse(path, format="turtle")
    created = first.value(node, URIRef(HAS_CREATED_DATE))
    assert sub.loaded_design_uri() == str(node)
    form._on_save()                             # "Overwrite Loaded Design?" -> Yes
    second = Graph().parse(path, format="turtle")
    assert second.value(node, URIRef(HAS_CREATED_DATE)) == created
    assert (node, URIRef(DYN + "hasModifiedBy"), URIRef(USER)) in second
    assert len(pushed) == 2


def test_overwrite_prompt(form, qtbot, om, pushed, answers):
    created = save_design("dyn:LatticeDesign", {"name": "Gui_Lat_03", **LATTICE_FIELDS}, USER,
                          dry_run=False, ontology_manager=om)
    assert created.written
    original = created.ttl_path.read_bytes()
    _fill(form, qtbot, 0, "Gui_Lat_03", {**LATTICE_FIELDS, DYN + "hasTPMSIsoOffset": 0.3})
    answers.append(QMessageBox.StandardButton.No)
    form._on_save()
    assert created.ttl_path.read_bytes() == original and not pushed
    form._on_save()                             # Yes: written fresh
    g = Graph().parse(created.ttl_path, format="turtle")
    node = URIRef(DYN + "Gui_Lat_03")
    assert float(g.value(node, URIRef(DYN + "hasTPMSIsoOffset"))) == 0.3
    assert (node, URIRef(DYN + "hasModifiedBy"), None) not in g
    assert pushed == [[created.ttl_path]]


def test_refused_save_shows_why_and_pushes_nothing(form, qtbot, om, pushed, warnings_shown,
                                                    service_data_tree):
    created = save_design("dyn:LatticeDesign", {"name": "Gui-Clash-01", **LATTICE_FIELDS}, USER,
                          dry_run=False, ontology_manager=om)
    assert created.written
    _fill(form, qtbot, 0, "Gui_Clash_01", LATTICE_FIELDS)
    form._on_save()
    assert not pushed
    assert not (service_data_tree / "data" / "lattice_designs" / "Gui_Clash_01.ttl").exists()
    (title, text), = warnings_shown
    assert title == "Cannot Save Design" and "'Gui-Clash-01'" in text
