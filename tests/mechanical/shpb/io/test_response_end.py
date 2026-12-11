"""
Tests for :mod:`dynamat.mechanical.shpb.io.response_end`.

The operator's end of the specimen response (``dyn:hasResponseEndIndex``,
2026-12-10): an exclusive sample index on the incident segment, which
every consumer of the response reads up to.

Validates that:
- ``response_end_of`` reads the full URI or the local name, treats
  ``None`` / ``""`` / zero / negative as no end, and rounds a float;
- ``cut_results`` cuts every segment-long array (the longest), passes
  scalars and shorter arrays through, copies on ``None``;
- ``cut_frame`` keeps the rows before the end, all of them on ``None``;
- ``read_response_end`` finds the end through ``dyn:hasAlignmentParams``
  with or without the test named, and ignores a stored 0;
- ``response_end_for_ttl`` / ``response_end_for_processed`` read the test
  TTL beside a ``processed/{test_id}_processed.*`` file and give ``None``
  for a missing or unreadable record.

Ontology Terms
--------------
- ``dyn:hasAlignmentParams``, ``dyn:hasResponseEndIndex``
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import XSD

from dynamat.mechanical.shpb.io import response_end as RE

DYN = RE.DYN_NS
TEST_ID = "DYNML_TI6AL4VG5_0016_SHPBTest"


def _record(end: int | None, test: str = TEST_ID) -> Graph:
    graph = Graph()
    node = URIRef(DYN + test)
    align = BNode()
    graph.add((node, URIRef(DYN + "hasAlignmentParams"), align))
    if end is not None:
        graph.add((align, URIRef(RE.RESPONSE_END), Literal(end, datatype=XSD.integer)))
    return graph


class TestResponseEndOf:
    @pytest.mark.parametrize("form, expected", [
        ({RE.RESPONSE_END: 12000}, 12000),
        ({"hasResponseEndIndex": 9000}, 9000),
        ({RE.RESPONSE_END: 12000.4}, 12000),
        ({RE.RESPONSE_END: "8000"}, 8000),
        ({RE.RESPONSE_END: 0}, None),
        ({RE.RESPONSE_END: -5}, None),
        ({RE.RESPONSE_END: None}, None),
        ({RE.RESPONSE_END: ""}, None),
        ({}, None),
        (None, None),
    ])
    def test_values(self, form, expected):
        assert RE.response_end_of(form) == expected


class TestCutResults:
    def test_segment_arrays_cut_others_pass(self):
        results = {"stress_1w": np.arange(10.0), "time": list(range(10)), "short": np.arange(3.0),
                   "tc": 0.9, "label": "x"}
        cut = RE.cut_results(results, 4)
        np.testing.assert_array_equal(cut["stress_1w"], np.arange(4.0))
        assert cut["time"] == [0, 1, 2, 3]
        np.testing.assert_array_equal(cut["short"], np.arange(3.0))
        assert cut["tc"] == 0.9 and cut["label"] == "x"
        assert len(results["stress_1w"]) == 10                 # the input is not touched

    def test_none_is_a_copy(self):
        results = {"stress_1w": np.arange(5.0)}
        cut = RE.cut_results(results, None)
        assert cut is not results and cut["stress_1w"] is results["stress_1w"]

    def test_empty(self):
        assert RE.cut_results(None, 3) == {}
        assert RE.cut_results({"tc": 1.0}, 3) == {"tc": 1.0}


class TestCutFrame:
    def test_rows_before_the_end(self):
        frame = pd.DataFrame({"a": range(10)})
        assert list(RE.cut_frame(frame, 3)["a"]) == [0, 1, 2]
        assert RE.cut_frame(frame, None) is frame


class TestReadResponseEnd:
    def test_found_with_and_without_the_test(self):
        graph = _record(15000)
        assert RE.read_response_end(graph) == 15000
        assert RE.read_response_end(graph, DYN + TEST_ID) == 15000
        assert RE.read_response_end(graph, DYN + "Other") is None

    def test_absent_or_zero(self):
        assert RE.read_response_end(_record(None)) is None
        assert RE.read_response_end(_record(0)) is None


class TestFromFiles:
    def _tree(self, tmp_path, end):
        specimen = tmp_path / "DYNML-TI6AL4VG5-0016"
        (specimen / "processed").mkdir(parents=True)
        _record(end).serialize(specimen / f"{TEST_ID}.ttl", format="turtle")
        return specimen / "processed" / f"{TEST_ID}_processed.parquet"

    def test_test_ttl_of_processed(self, tmp_path):
        processed = tmp_path / "S" / "processed" / f"{TEST_ID}_processed.csv"
        assert RE.test_ttl_of_processed(processed) == tmp_path / "S" / f"{TEST_ID}.ttl"

    def test_read_beside_the_processed_file(self, tmp_path):
        assert RE.response_end_for_processed(self._tree(tmp_path, 14000)) == 14000

    def test_missing_record(self, tmp_path):
        assert RE.response_end_for_processed(tmp_path / "processed" / f"{TEST_ID}_processed.csv") is None

    def test_unreadable_record_warns(self, tmp_path, caplog):
        ttl = tmp_path / f"{TEST_ID}.ttl"
        ttl.write_text("this is not turtle @", encoding="utf-8")
        assert RE.response_end_for_ttl(ttl) is None
        assert "Cannot read the response end" in caplog.text
