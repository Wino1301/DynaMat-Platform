"""Tests for ``rdf_core.add_triple`` / ``remove_triple``: back-links edited in place.

Validates:

- An added link joins the predicate's object list (a continuation line for a
  single object, the list's indent for a multi-line list) or comes in as a new
  ``predicate object`` line in rdflib's predicate order.
- A removed link leaves the object list, or takes its whole line (middle or
  last predicate) with it.
- Every other byte stays: the comment, the ``"1.50"`` spelling, CRLF endings.
- A triple already present / absent is ``False`` and writes nothing.
- ``remove_triple`` with ``subject_uri=None`` removes the link from every subject.
- A layout the text edit does not handle (no statement for the subject, a
  link that is its statement's only predicate) falls back to a whole-file
  ``save_graph`` with a warning, and the graph is still right.

Full URIs and ``ns_manager=None``: no ontology load needed.
"""

from __future__ import annotations

import logging

import pytest
from rdflib import Graph, URIRef

from dynamat.gui.parsers import rdf_core

DYN = "https://dynamat.utep.edu/ontology#"
S = f"{DYN}S"

SPEC = (
    "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
    "\n"
    "# hand note: keep me\n"
    "dyn:S a dyn:Specimen ;\n"
    "    dyn:hasModel dyn:S_Model_001 ;\n"
    '    dyn:hasNote "1.50"^^xsd:double ;\n'
    "    dyn:hasSimulation dyn:S_SimRun_001,\n"
    "        dyn:S_SimRun_002 ;\n"
    '    dyn:hasSpecimenID "S" .\n'
)


def _write(tmp_path, text):
    path = tmp_path / "S_specimen.ttl"
    path.write_bytes(text.encode("utf-8"))
    return path


def _text(path):
    return path.read_bytes().decode("utf-8")


def _graph(path):
    g = Graph()
    g.parse(path, format="turtle")
    return g


class TestAddTriple:

    def test_joins_a_multiline_object_list(self, tmp_path):
        path = _write(tmp_path, SPEC)
        assert rdf_core.add_triple(path, S, f"{DYN}hasSimulation", f"{DYN}S_SimRun_003")
        assert _text(path) == SPEC.replace(
            "        dyn:S_SimRun_002 ;\n",
            "        dyn:S_SimRun_002,\n        dyn:S_SimRun_003 ;\n",
        )

    def test_single_object_gets_a_continuation_line(self, tmp_path):
        path = _write(tmp_path, SPEC)
        assert rdf_core.add_triple(path, S, f"{DYN}hasModel", f"{DYN}S_Model_002")
        assert _text(path) == SPEC.replace(
            "    dyn:hasModel dyn:S_Model_001 ;\n",
            "    dyn:hasModel dyn:S_Model_001,\n        dyn:S_Model_002 ;\n",
        )

    def test_new_predicate_line_in_rdflib_order(self, tmp_path):
        path = _write(tmp_path, SPEC)
        assert rdf_core.add_triple(path, S, f"{DYN}hasSHPBCompressionTest", f"{DYN}S_SHPBTest")
        assert _text(path) == SPEC.replace(
            "    dyn:hasSimulation",
            "    dyn:hasSHPBCompressionTest dyn:S_SHPBTest ;\n    dyn:hasSimulation",
        )

    def test_crlf_file_stays_crlf(self, tmp_path):
        path = _write(tmp_path, SPEC.replace("\n", "\r\n"))
        assert rdf_core.add_triple(path, S, f"{DYN}hasSimulation", f"{DYN}S_SimRun_003")
        assert _text(path) == SPEC.replace(
            "        dyn:S_SimRun_002 ;\n",
            "        dyn:S_SimRun_002,\n        dyn:S_SimRun_003 ;\n",
        ).replace("\n", "\r\n")

    def test_present_triple_writes_nothing(self, tmp_path):
        path = _write(tmp_path, SPEC)
        assert rdf_core.add_triple(path, S, f"{DYN}hasModel", f"{DYN}S_Model_001") is False
        assert _text(path) == SPEC

    def test_missing_file(self, tmp_path):
        assert rdf_core.add_triple(tmp_path / "nope.ttl", S, f"{DYN}hasModel", f"{DYN}M") is False

    def test_no_statement_for_subject_falls_back(self, tmp_path, caplog):
        path = _write(tmp_path, SPEC)
        with caplog.at_level(logging.WARNING):
            assert rdf_core.add_triple(path, f"{DYN}Other", f"{DYN}hasModel", f"{DYN}M")
        assert any("re-serializing the whole file" in r.message for r in caplog.records)
        g = _graph(path)
        assert (URIRef(f"{DYN}Other"), URIRef(f"{DYN}hasModel"), URIRef(f"{DYN}M")) in g
        assert (URIRef(S), URIRef(f"{DYN}hasModel"), URIRef(f"{DYN}S_Model_001")) in g


class TestRemoveTriple:

    @pytest.mark.parametrize(("gone", "kept"), [
        ("S_SimRun_001", "    dyn:hasSimulation dyn:S_SimRun_002 ;\n"),
        ("S_SimRun_002", "    dyn:hasSimulation dyn:S_SimRun_001 ;\n"),
    ])
    def test_leaves_the_object_list(self, tmp_path, gone, kept):
        path = _write(tmp_path, SPEC)
        assert rdf_core.remove_triple(path, S, f"{DYN}hasSimulation", f"{DYN}{gone}")
        assert _text(path) == SPEC.replace(
            "    dyn:hasSimulation dyn:S_SimRun_001,\n        dyn:S_SimRun_002 ;\n", kept,
        )

    def test_only_object_takes_its_line(self, tmp_path):
        path = _write(tmp_path, SPEC)
        assert rdf_core.remove_triple(path, S, f"{DYN}hasModel", f"{DYN}S_Model_001")
        assert _text(path) == SPEC.replace("    dyn:hasModel dyn:S_Model_001 ;\n", "")

    def test_last_predicate_takes_its_line(self, tmp_path):
        text = "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\r\n\r\ndyn:S a dyn:Specimen ;\r\n    dyn:hasModel dyn:M .\r\n"
        path = _write(tmp_path, text)
        assert rdf_core.remove_triple(path, S, f"{DYN}hasModel", f"{DYN}M")
        assert _text(path) == "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\r\n\r\ndyn:S a dyn:Specimen .\r\n"

    def test_any_subject(self, tmp_path):
        path = _write(tmp_path, SPEC)
        assert rdf_core.remove_triple(path, None, f"{DYN}hasSimulation", f"{DYN}S_SimRun_002")
        assert "S_SimRun_002" not in _text(path)

    def test_absent_triple_writes_nothing(self, tmp_path):
        path = _write(tmp_path, SPEC)
        assert rdf_core.remove_triple(path, S, f"{DYN}hasModel", f"{DYN}NotThere") is False
        assert _text(path) == SPEC

    def test_only_predicate_falls_back(self, tmp_path, caplog):
        path = _write(tmp_path, SPEC + "\ndyn:T dyn:hasModel dyn:M .\n")
        with caplog.at_level(logging.WARNING):
            assert rdf_core.remove_triple(path, f"{DYN}T", f"{DYN}hasModel", f"{DYN}M")
        assert any("re-serializing the whole file" in r.message for r in caplog.records)
        g = _graph(path)
        assert (URIRef(f"{DYN}T"), None, None) not in g
        assert (URIRef(S), URIRef(f"{DYN}hasModel"), URIRef(f"{DYN}S_Model_001")) in g
