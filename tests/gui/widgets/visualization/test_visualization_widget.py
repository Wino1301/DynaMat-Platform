"""Tests for dynamat.gui.widgets.visualization.visualization_widget.

Pins the pure grouping logic behind the aggregate overlay — exercised without
a live widget by calling the static :meth:`VisualizationWidget._aggregate_groups`
directly.

Validates that:
- Experiment (raw / processed) and simulation sources of the same material
  form *separate* aggregate groups, so each reduces to its own band and a
  group never mixes the experiment / sim column schemas (the mix is what
  crashed ``aggregate_by_interp``).
- Different materials stay in different groups; first-seen order is preserved.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dynamat.gui.widgets.visualization.data_source import PlotDataSource
from dynamat.gui.widgets.visualization.visualization_widget import VisualizationWidget


def _src(specimen_id: str, kind: str) -> PlotDataSource:
    return PlotDataSource(
        specimen_id=specimen_id,
        test_id=f"{specimen_id}_{kind}",
        kind=kind,
        path=Path("unused"),
        dataframe=pd.DataFrame({"a": [0.0]}),
        run_name="SimRun_001" if kind == "simulation" else None,
    )


class TestAggregateGroups:

    def test_experiment_and_sim_split_into_separate_groups(self):
        sources = [
            _src("DYNML-SS316-0001", "processed"),
            _src("DYNML-SS316-0002", "processed"),
            _src("DYNML-SS316-0001", "simulation"),
            _src("DYNML-SS316-0002", "simulation"),
        ]
        groups = VisualizationWidget._aggregate_groups(sources)
        keyed = {(mat, kind): len(srcs) for mat, kind, srcs in groups}
        assert keyed[("SS316", "experiment")] == 2
        assert keyed[("SS316", "simulation")] == 2

    def test_raw_counts_as_experiment(self):
        groups = VisualizationWidget._aggregate_groups(
            [_src("DYNML-A356-0001", "raw"), _src("DYNML-A356-0001", "simulation")]
        )
        kinds = {kind for _mat, kind, _srcs in groups}
        assert kinds == {"experiment", "simulation"}

    def test_distinct_materials_separate_groups_in_order(self):
        sources = [
            _src("DYNML-A356-0001", "processed"),
            _src("DYNML-SS316-0001", "processed"),
        ]
        groups = VisualizationWidget._aggregate_groups(sources)
        assert [mat for mat, _kind, _srcs in groups] == ["A356", "SS316"]
