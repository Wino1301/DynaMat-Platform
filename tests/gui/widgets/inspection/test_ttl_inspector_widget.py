"""Widget tests for dynamat.gui.widgets.inspection.ttl_inspector_widget.

Drives TtlInspectorWidget headless (offscreen Qt) against a synthetic
specimen TTL on disk plus a tiny in-memory backdrop graph standing in for the
ontology. Discovery is monkeypatched to point at the temp file; load_graph
parses it for real, so the model -> tree path is exercised end to end.

Validates that:
- The left tree lists discovered specimens + file leaves.
- Selecting a specimen loads its graph and populates the subject tree, with a
  URI object's label/type resolved from the backdrop.
- The Raw Turtle view selector swaps the view stack.
- The filter hides non-matching subjects.
- Double-click navigation to a backdrop-only URI builds an (external) node.
- Copy places the node's term on the clipboard; backlinks list referrers.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import RDF, RDFS

from dynamat.gui.widgets.inspection import ttl_inspector_widget as wmod
from dynamat.gui.widgets.inspection.ttl_inspector_widget import (
    _VIEW_RAW,
    _VIEW_TREE,
    TtlInspectorWidget,
)
from dynamat.gui.widgets.inspection.ttl_source import SpecimenTtls
from dynamat.ontology.core.namespace_manager import NamespaceManager

DYN = Namespace("https://dynamat.utep.edu/ontology#")

_SPEC_TTL = """\
@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix qudt: <http://qudt.org/schema/qudt/> .
@prefix unit: <http://qudt.org/vocab/unit/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

dyn:DYNML_A356_0001 a dyn:Specimen ;
    dyn:hasMaterial dyn:A356 ;
    dyn:hasOriginalLength [
        a qudt:QuantityValue ;
        qudt:numericValue "10.0"^^xsd:double ;
        qudt:unit unit:MilliM ] .
"""


class _StubOM:
    """Minimal OntologyManager surface the widget actually touches."""

    def __init__(self, backdrop: Graph) -> None:
        self.graph = backdrop
        self.namespace_manager = NamespaceManager()


@pytest.fixture(scope="session")
def qapp():
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def backdrop() -> Graph:
    g = Graph()
    g.add((DYN.A356, RDF.type, DYN.Material))
    g.add((DYN.A356, RDFS.label, Literal("A356 cast alloy")))
    return g


@pytest.fixture
def widget(qapp, tmp_path, backdrop, monkeypatch) -> TtlInspectorWidget:
    ttl = tmp_path / "DYNML-A356-0001_specimen.ttl"
    ttl.write_text(_SPEC_TTL, encoding="utf-8")
    entry = SpecimenTtls(specimen_id="DYNML-A356-0001", ttl_files=(ttl,))
    monkeypatch.setattr(wmod.ts, "discover_ttls", lambda: [entry])
    return TtlInspectorWidget(_StubOM(backdrop))


def _select_first_specimen(widget: TtlInspectorWidget) -> None:
    parent = widget.file_tree.topLevelItem(0)
    parent.setSelected(True)
    widget._on_selection_changed()


def _find_child(item, predicate: str):
    for i in range(item.childCount()):
        if item.child(i).text(0) == predicate:
            return item.child(i)
    return None


class TestPopulation:

    def test_left_tree_lists_specimen_and_files(self, widget):
        assert widget.file_tree.topLevelItemCount() == 1
        parent = widget.file_tree.topLevelItem(0)
        assert parent.text(0) == "A356-0001"
        assert parent.childCount() == 1

    def test_selection_populates_subject_tree(self, widget):
        _select_first_specimen(widget)
        assert widget.subject_tree.topLevelItemCount() == 1
        assert widget.subject_tree.topLevelItem(0).text(0).startswith("dyn:DYNML_A356_0001")

    def test_uri_object_shows_backdrop_label(self, widget):
        _select_first_specimen(widget)
        subj = widget.subject_tree.topLevelItem(0)
        material = _find_child(subj, "dyn:hasMaterial")
        assert material is not None
        assert "A356 cast alloy" in material.text(1)
        assert "(Material)" in material.text(1)

    def test_quantity_value_flattens_inline(self, widget):
        _select_first_specimen(widget)
        subj = widget.subject_tree.topLevelItem(0)
        length = _find_child(subj, "dyn:hasOriginalLength")
        assert length is not None and length.childCount() >= 2
        preds = {length.child(i).text(0) for i in range(length.childCount())}
        assert "qudt:numericValue" in preds


class TestViews:

    def test_raw_view_swaps_stack(self, widget):
        _select_first_specimen(widget)
        assert widget.view_stack.currentIndex() == _VIEW_TREE
        widget.view_combo.setCurrentText("Raw Turtle")
        assert widget.view_stack.currentIndex() == _VIEW_RAW
        assert len(widget.raw_view.toPlainText()) > 0
        assert widget.expand_btn.isEnabled() is False

    def test_filter_hides_nonmatching(self, widget):
        _select_first_specimen(widget)
        widget._apply_filter("hasMaterial")
        subj = widget.subject_tree.topLevelItem(0)
        assert subj.isHidden() is False  # has a matching descendant
        material = _find_child(subj, "dyn:hasMaterial")
        assert material.isHidden() is False


class TestNavigationAndCopy:

    def test_navigate_builds_external_node(self, widget):
        _select_first_specimen(widget)
        before = widget.subject_tree.topLevelItemCount()
        widget._navigate_to(str(DYN.A356))  # defined only in the backdrop
        assert widget.subject_tree.topLevelItemCount() == before + 1
        current = widget.subject_tree.currentItem()
        assert "dyn:A356" in current.text(0)
        assert "(external)" in current.text(0)

    def test_navigate_unknown_uri_is_noop(self, widget):
        _select_first_specimen(widget)
        before = widget.subject_tree.topLevelItemCount()
        widget._navigate_to(str(DYN.NothingDefinedAnywhere))
        assert widget.subject_tree.topLevelItemCount() == before

    def test_copy_puts_term_on_clipboard(self, widget, qapp):
        widget._copy("dyn:A356")
        from PyQt6.QtGui import QGuiApplication

        assert QGuiApplication.clipboard().text() == "dyn:A356"

    def test_backlinks_list_referrers(self, widget):
        _select_first_specimen(widget)
        widget._navigate_to(str(DYN.A356))
        current = widget.subject_tree.currentItem()
        widget._on_current_subject_changed(current, None)
        rows = [
            widget.backlinks_tree.topLevelItem(i).text(0)
            for i in range(widget.backlinks_tree.topLevelItemCount())
        ]
        assert any("hasMaterial" in r for r in rows)
