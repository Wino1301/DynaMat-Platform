"""
Tests for :mod:`dynamat.ontology.provenance` -- the shared stamp writer.

Pins the three rules every writer of the stamps follows (H8): a new
record gets fresh creation stamps whatever the existing file holds
(commit 9468e3b3), an edit keeps its stored creator and creation date
and adds modification stamps, and no user means nothing is stamped
(commit b6b2b5cf).
"""

from __future__ import annotations

from datetime import datetime

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import XSD

from dynamat.ontology.provenance import (
    HAS_APP_VERSION,
    HAS_CREATED_BY,
    HAS_CREATED_DATE,
    HAS_MODIFIED_BY,
    HAS_MODIFIED_DATE,
    MissingUserError,
    apply_provenance_stamps,
    read_creation_stamps,
)

_DYN = "https://dynamat.utep.edu/ontology#"
_NEW = _DYN + "User_New"
_OLD = _DYN + "User_Old"
_NOW = datetime(2026, 10, 13, 9, 30, 0)


class TestNewRecord:
    def test_creation_stamps(self):
        data = apply_provenance_stamps({}, _NEW, now=_NOW, app_version="9.9")
        assert data == {
            HAS_CREATED_BY: _NEW,
            HAS_CREATED_DATE: _NOW.isoformat(),
            HAS_APP_VERSION: "9.9",
        }

    def test_stale_stamps_in_the_data_are_replaced(self):
        """A new record never inherits stamps, in either key spelling."""
        data = {
            "dyn:hasCreatedBy": _OLD,
            HAS_CREATED_DATE: "2020-01-01T00:00:00",
            "dyn:hasModifiedBy": _OLD,
            HAS_MODIFIED_DATE: "2021-01-01T00:00:00",
        }
        apply_provenance_stamps(data, _NEW, now=_NOW, app_version="9.9")
        assert data[HAS_CREATED_BY] == _NEW
        assert data[HAS_CREATED_DATE] == _NOW.isoformat()
        assert HAS_MODIFIED_BY not in data and HAS_MODIFIED_DATE not in data
        assert not any(k.startswith("dyn:") for k in data)

    def test_default_version_is_the_build(self):
        from dynamat.config import config

        data = apply_provenance_stamps({}, _NEW)
        assert data[HAS_APP_VERSION] == config.VERSION


class TestEdit:
    def test_keeps_creation_and_adds_modification(self):
        existing = {HAS_CREATED_BY: _OLD, HAS_CREATED_DATE: "2020-01-01T00:00:00"}
        data = apply_provenance_stamps(
            {}, _NEW, existing=existing, now=_NOW, app_version="9.9",
        )
        assert data[HAS_CREATED_BY] == _OLD
        assert data[HAS_CREATED_DATE] == "2020-01-01T00:00:00"
        assert data[HAS_MODIFIED_BY] == _NEW
        assert data[HAS_MODIFIED_DATE] == _NOW.isoformat()
        assert data[HAS_APP_VERSION] == "9.9"

    def test_edit_without_stored_stamps_is_credited_as_creation(self):
        data = apply_provenance_stamps({}, _NEW, existing={}, now=_NOW)
        assert data[HAS_CREATED_BY] == _NEW
        assert data[HAS_CREATED_DATE] == _NOW.isoformat()
        assert data[HAS_MODIFIED_BY] == _NEW


class TestNoUser:
    @pytest.mark.parametrize("user", [None, ""])
    def test_refused_and_data_untouched(self, user):
        data = {_DYN + "hasSpecimenID": "DYNML-X-0001"}
        with pytest.raises(MissingUserError):
            apply_provenance_stamps(data, user)
        assert data == {_DYN + "hasSpecimenID": "DYNML-X-0001"}


def test_read_creation_stamps():
    graph = Graph()
    node = URIRef(_DYN + "DYNML_X_0001")
    graph.add((node, URIRef(HAS_CREATED_BY), URIRef(_OLD)))
    graph.add((node, URIRef(HAS_CREATED_DATE), Literal("2020-01-01")))
    graph.add((node, URIRef(HAS_APP_VERSION), Literal("1.0")))
    assert read_creation_stamps(graph, node) == {
        HAS_CREATED_BY: _OLD, HAS_CREATED_DATE: "2020-01-01",
    }
    assert read_creation_stamps(graph, URIRef(_DYN + "Other")) == {}


# ============================================================================
# Code stamps on a computational run
# ============================================================================

class TestCodeStamps:
    """``code_stamps`` / ``add_code_stamps`` / ``read_code_stamps``."""

    _COMMIT = "0123456789abcdef0123456789abcdef01234567"
    _RUN = URIRef("https://dynamat.utep.edu/ontology#Run_1")

    def _graph(self, code):
        from dynamat.ontology.provenance import add_code_stamps

        graph = Graph()
        add_code_stamps(graph, self._RUN, code)
        return graph

    def test_clean_code(self):
        from dynamat.code_version import CodeState
        from dynamat.ontology.provenance import (
            DYNAMAT_PLATFORM, HAS_APP_COMMIT, HAS_SOFTWARE, HAS_UNCOMMITTED_CHANGES,
        )

        g = self._graph(CodeState(self._COMMIT))
        assert g.value(self._RUN, URIRef(HAS_SOFTWARE)) == URIRef(DYNAMAT_PLATFORM)
        assert g.value(self._RUN, URIRef(HAS_APP_COMMIT)) == Literal(
            self._COMMIT, datatype=XSD.string)
        # Never written as false: absence says the code was clean.
        assert g.value(self._RUN, URIRef(HAS_UNCOMMITTED_CHANGES)) is None
        assert len(g) == 2

    def test_uncommitted_edits(self):
        from dynamat.code_version import CodeState
        from dynamat.ontology.provenance import HAS_UNCOMMITTED_CHANGES

        g = self._graph(CodeState(self._COMMIT, uncommitted=True))
        assert g.value(self._RUN, URIRef(HAS_UNCOMMITTED_CHANGES)) == Literal(
            True, datatype=XSD.boolean)

    def test_no_commit_known_names_the_software_only(self):
        from dynamat.ontology.provenance import HAS_SOFTWARE

        g = self._graph(None)
        assert [p for _s, p, _o in g] == [URIRef(HAS_SOFTWARE)]

    @pytest.mark.parametrize("uncommitted", [False, True])
    def test_read_back(self, uncommitted):
        from dynamat.code_version import CodeState
        from dynamat.ontology.provenance import read_code_stamps

        code = CodeState(self._COMMIT, uncommitted=uncommitted)
        reread = Graph().parse(
            data=self._graph(code).serialize(format="turtle"), format="turtle")
        assert read_code_stamps(reread, self._RUN) == code

    def test_read_a_run_without_a_commit(self):
        from dynamat.ontology.provenance import read_code_stamps

        assert read_code_stamps(self._graph(None), self._RUN) is None

    def test_running_code_is_the_launch_reading(self, pin_code):
        from dynamat.code_version import CodeState
        from dynamat.ontology.provenance import running_code

        code = pin_code(CodeState(self._COMMIT))
        assert running_code() is code
        pin_code(None)
        assert running_code() is None
