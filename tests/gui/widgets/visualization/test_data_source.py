"""Unit tests for dynamat.gui.widgets.visualization.data_source.

Covers the pure identity helpers on PlotDataSource (label + the material
grouping key used by the aggregate overlay). Discovery / load are
filesystem-bound and exercised elsewhere; here only the in-memory logic is
pinned.

Validates that:
- ``material`` extracts the middle token of a ``DYNML-<material>-<NNNN>`` id,
  keeps a composite code intact, and falls back to the whole id for
  off-scheme (opened-file) sources.
- ``label`` strips the ``DYNML-`` prefix and tags the kind.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dynamat.gui.widgets.visualization.data_source import PlotDataSource


def _source(specimen_id: str, kind: str = "processed") -> PlotDataSource:
    return PlotDataSource(
        specimen_id=specimen_id,
        test_id=f"{specimen_id}_SHPBTest",
        kind=kind,
        path=Path("unused.parquet"),
        dataframe=pd.DataFrame({"a": [1.0]}),
    )


class TestMaterial:

    def test_simple_material_code(self):
        assert _source("DYNML-A356-0001").material == "A356"

    def test_composite_material_code_kept_intact(self):
        assert _source("DYNML-SS316A356-0012").material == "SS316A356"

    def test_off_scheme_id_falls_back_to_whole_id(self):
        # An opened arbitrary file: stem doesn't follow DYNML-<mat>-<NNNN>.
        stem = "DYNML_A356_0001_SHPBTest_raw"
        assert _source(stem).material == stem


class TestLabel:

    def test_label_strips_prefix_and_tags_kind(self):
        assert _source("DYNML-A356-0001", "processed").label == "A356-0001 (processed)"

    def test_label_raw_kind(self):
        assert _source("DYNML-SS316-0040", "raw").label == "SS316-0040 (raw)"
