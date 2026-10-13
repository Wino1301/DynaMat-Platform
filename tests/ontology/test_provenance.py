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
