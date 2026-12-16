"""
Tests for :mod:`dynamat.mechanical.shpb.io.processed_files`.

Validates that:
- the CSV has CRLF line endings and 7 significant digits whatever the
  operating system, and the raw CSV writer uses the same line ending;
- the Parquet twin round-trips every digit, in the declared row groups;
- without pyarrow there is no Parquet twin, and no error.
"""

from __future__ import annotations

import os
from io import BytesIO

import numpy as np
import pandas as pd

from dynamat.mechanical.shpb.io import CSVDataHandler, processed_files as PF

FRAME = pd.DataFrame({"strain": [0.0, 0.1234567891], "stress": [1.0, np.nan]})


def test_csv_bytes(monkeypatch):
    monkeypatch.setattr(os, "linesep", "\n")
    assert PF.csv_bytes(FRAME) == b"strain,stress\r\n0.000000e+00,1.000000e+00\r\n1.234568e-01,\r\n"


def test_raw_csv_has_the_same_line_ending(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "linesep", "\n")
    path = tmp_path / "raw.csv"
    CSVDataHandler(pd.DataFrame({"time": [0.0, 1.0]})).save_to_csv(path)
    assert path.read_bytes() == b"time\r\n0.000000\r\n1.000000\r\n"


def test_parquet_bytes(monkeypatch):
    import pyarrow.parquet as pq

    monkeypatch.setattr(PF, "PARQUET_ROW_GROUP", 1)
    data = PF.parquet_bytes(FRAME)
    pd.testing.assert_frame_equal(pd.read_parquet(BytesIO(data)), FRAME)
    assert pq.ParquetFile(BytesIO(data)).num_row_groups == 2


def test_no_pyarrow(monkeypatch):
    def missing(*_args, **_kwargs):
        raise ImportError("no pyarrow")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", missing)
    assert PF.parquet_bytes(FRAME) is None
