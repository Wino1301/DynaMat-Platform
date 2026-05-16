"""Smoke tests for the tests/fixtures/ golden tree.

Validates that the frozen reference files exist, are non-empty, and parse
in the format their suffix advertises. Acts as the canary for the
`conftest.py` path fixtures and the `assert_ttl_isomorphic` helper.

If these fail, every downstream golden test will fail too — fix the
fixture wiring before authoring real tests.
"""

import pandas as pd
import pytest
from rdflib import Graph


class TestFixtureFiles:

    def test_specimen_ttl_exists_and_parses(self, ss316_0040_specimen_ttl):
        assert ss316_0040_specimen_ttl.exists()
        assert ss316_0040_specimen_ttl.stat().st_size > 0
        g = Graph()
        g.parse(str(ss316_0040_specimen_ttl), format="turtle")
        assert len(g) > 0

    def test_test_ttl_exists_and_parses(self, ss316_0040_test_ttl):
        assert ss316_0040_test_ttl.exists()
        assert ss316_0040_test_ttl.stat().st_size > 0
        g = Graph()
        g.parse(str(ss316_0040_test_ttl), format="turtle")
        assert len(g) > 0

    def test_raw_csv_exists_and_loads(self, ss316_0040_raw_csv):
        assert ss316_0040_raw_csv.exists()
        assert ss316_0040_raw_csv.stat().st_size > 0
        df = pd.read_csv(ss316_0040_raw_csv, nrows=5)
        assert len(df.columns) > 0

    def test_processed_parquet_exists_and_loads(self, ss316_0040_processed_parquet):
        assert ss316_0040_processed_parquet.exists()
        assert ss316_0040_processed_parquet.stat().st_size > 0
        df = pd.read_parquet(ss316_0040_processed_parquet)
        assert len(df.columns) > 0
        assert len(df) > 0


class TestAssertTtlIsomorphicHelper:
    """Helper exposed via the ``assert_ttl_isomorphic_fixture`` fixture
    (preferred over absolute-package import — see conftest note)."""

    def test_identical_graphs_pass(
        self, assert_ttl_isomorphic_fixture, ss316_0040_specimen_ttl,
    ):
        g = Graph()
        g.parse(str(ss316_0040_specimen_ttl), format="turtle")
        assert_ttl_isomorphic_fixture(g, ss316_0040_specimen_ttl)

    def test_different_graphs_fail(
        self, assert_ttl_isomorphic_fixture,
        ss316_0040_specimen_ttl, ss316_0040_test_ttl,
    ):
        g = Graph()
        g.parse(str(ss316_0040_specimen_ttl), format="turtle")
        with pytest.raises(AssertionError, match="Graph mismatch"):
            assert_ttl_isomorphic_fixture(g, ss316_0040_test_ttl)
