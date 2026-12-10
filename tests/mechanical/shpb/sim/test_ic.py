"""Tests for the incident-velocity IC reader.

Pure pandas — reads ``time_windowed`` + ``deformation_velocity`` from a
processed SHPB parquet, dropping NaN-padded rows. No ansys dependency.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dynamat.mechanical.shpb.sim.ic import read_incident_velocity


def _write_parquet(path: Path, time, velocity, extra_cols=None) -> Path:
    import pandas as pd
    data = {"time_windowed": time, "deformation_velocity": velocity}
    if extra_cols:
        data.update(extra_cols)
    pd.DataFrame(data).to_parquet(path)
    return path


class TestReadIncidentVelocity:

    def test_reads_columns(self, tmp_path):
        p = _write_parquet(
            tmp_path / "t.parquet",
            time=[0.0, 1.0, 2.0], velocity=[0.0, 10.0, 20.0],
        )
        ic = read_incident_velocity(p)
        assert np.allclose(ic.time, [0.0, 1.0, 2.0])
        assert np.allclose(ic.velocity, [0.0, 10.0, 20.0])
        assert ic.source == p
        assert len(ic) == 3

    def test_drops_nan_rows(self, tmp_path):
        p = _write_parquet(
            tmp_path / "t.parquet",
            time=[0.0, 1.0, np.nan, 3.0],
            velocity=[0.0, 10.0, 15.0, np.nan],
        )
        ic = read_incident_velocity(p)
        # Rows 2 and 3 each have a NaN -> dropped; rows 0,1 survive.
        assert np.allclose(ic.time, [0.0, 1.0])
        assert np.allclose(ic.velocity, [0.0, 10.0])

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_incident_velocity(tmp_path / "nope.parquet")

    def test_missing_column_raises(self, tmp_path):
        import pandas as pd
        p = tmp_path / "t.parquet"
        pd.DataFrame({"time_windowed": [0.0, 1.0]}).to_parquet(p)
        with pytest.raises(KeyError, match="deformation_velocity"):
            read_incident_velocity(p)

    def test_all_nan_raises(self, tmp_path):
        p = _write_parquet(
            tmp_path / "t.parquet",
            time=[np.nan, np.nan], velocity=[np.nan, np.nan],
        )
        with pytest.raises(ValueError, match="no finite"):
            read_incident_velocity(p)

    def test_ignores_other_columns(self, tmp_path):
        p = _write_parquet(
            tmp_path / "t.parquet",
            time=[0.0, 1.0], velocity=[1.0, 2.0],
            extra_cols={"true_stress_1w": [100.0, 200.0]},
        )
        ic = read_incident_velocity(p)
        assert len(ic) == 2


class TestResponseEnd:
    """The curve stops at the test's response end (dyn:hasResponseEndIndex, 2026-12-10)."""

    TEST_ID = "DYNML_SS316_0040_SHPBTest"

    def _tree(self, tmp_path, end):
        from rdflib import BNode, Graph, Literal, URIRef
        from rdflib.namespace import XSD

        dyn = "https://dynamat.utep.edu/ontology#"
        (tmp_path / "processed").mkdir()
        graph = Graph()
        align = BNode()
        graph.add((URIRef(dyn + self.TEST_ID), URIRef(dyn + "hasAlignmentParams"), align))
        if end is not None:
            graph.add((align, URIRef(dyn + "hasResponseEndIndex"), Literal(end, datatype=XSD.integer)))
        graph.serialize(tmp_path / f"{self.TEST_ID}.ttl", format="turtle")
        return _write_parquet(tmp_path / "processed" / f"{self.TEST_ID}_processed.parquet",
                              time=np.arange(10.0) * 0.01, velocity=np.arange(10.0))

    def test_cut_at_the_end(self, tmp_path):
        ic = read_incident_velocity(self._tree(tmp_path, 6))
        assert np.allclose(ic.time, np.arange(6.0) * 0.01) and len(ic) == 6
        assert ic.response_end == 6 and ic.end_time == pytest.approx(0.05)

    def test_no_end_keeps_the_whole_curve(self, tmp_path):
        ic = read_incident_velocity(self._tree(tmp_path, None))
        assert len(ic) == 10 and ic.response_end is None and ic.end_time is None
