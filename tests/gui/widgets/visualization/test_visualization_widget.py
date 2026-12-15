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
- "Color by" offers what differs between the loaded tests, colors the
  curves by it and names it on them; a test's simulation shares its color,
  Y columns differ by line style, and the plot's own legend stays away
  above a few curves.
- The export-controlled materials named before a data export come from the
  loaded specimens; a file opened from the restricted tree counts by itself.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from PyQt6.QtCore import Qt

import dynamat.config as config_mod
from dynamat.gui.widgets.plotting.color_by import CATEGORY_COLORS, NO_VALUE_COLOR, value_colors
from dynamat.gui.widgets.visualization import visualization_widget as widget_module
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


class TestColorBy:

    _VELOCITY = ("Test", "https://dynamat.utep.edu/ontology#hasStrikerVelocity")
    _MATERIAL = ("Specimen", "https://dynamat.utep.edu/ontology#hasMaterial")

    @pytest.fixture
    def widget(self, qtbot, ontology_manager, monkeypatch):
        monkeypatch.setattr(widget_module.ds, "discover_tests", lambda: [])
        widget = VisualizationWidget(ontology_manager)
        qtbot.addWidget(widget)
        return widget

    def _source(self, specimen_id, kind="processed", **values):
        source = _src(specimen_id, kind)
        source.dataframe = pd.DataFrame({"x": [0.0, 1.0], "a": [0.0, 1.0], "b": [0.0, 2.0]})
        source.values = {getattr(self, f"_{name.upper()}"): v for name, v in values.items()}
        return source

    def _show(self, widget, sources, color_by, columns=("a",)):
        widget._show_sources(sources)
        for i in range(widget.y_list.count()):
            item = widget.y_list.item(i)
            checked = item.data(Qt.ItemDataRole.UserRole) in columns
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        widget.color_combo.setCurrentIndex(widget.color_combo.findText(color_by))
        return widget.plot.figure.axes[0]

    def test_by_number(self, widget):
        axes = self._show(widget, [
            self._source("DYNML-A-0001", velocity=18.0),
            self._source("DYNML-A-0002"),
            self._source("DYNML-A-0003", velocity=21.0),
        ], "Striker Velocity (m/s)")
        assert [line.get_color() for line in axes.lines] == value_colors([18.0, None, 21.0])
        assert axes.lines[1].get_color() == NO_VALUE_COLOR
        labels = [line.get_label() for line in axes.lines]
        assert [label.rsplit(", ")[-1] for label in (labels[0], labels[2])] == ["18 m/s", "21 m/s"]
        assert "," not in labels[1]
        assert not widget.color_legend.isHidden()

    def test_simulation_shares_the_color_and_stays_dashed(self, widget):
        axes = self._show(widget, [
            self._source("DYNML-A-0001", material="A356"),
            self._source("DYNML-A-0001", "simulation", material="A356"),
            self._source("DYNML-B-0001", material="SS316"),
        ], "Material")
        first, second = CATEGORY_COLORS[:2]
        assert [(line.get_color(), line.get_linestyle()) for line in axes.lines] == [
            (first, "-"), (first, "--"), (second, "-")]

    def test_columns_differ_by_line_style(self, widget):
        axes = self._show(widget, [
            self._source("DYNML-A-0001", material="A356"),
            self._source("DYNML-B-0001", material="SS316"),
        ], "Material", columns=("a", "b"))
        assert [line.get_linestyle() for line in axes.lines] == ["-", ":", "-", ":"]

    def test_legend_stays_away_above_a_few_curves(self, widget):
        sources = [self._source(f"DYNML-A-{i:04d}", velocity=float(i)) for i in range(9)]
        axes = self._show(widget, sources[:8], "Striker Velocity (m/s)")
        assert axes.get_legend() is not None
        axes = self._show(widget, sources, "Striker Velocity (m/s)")
        assert axes.get_legend() is None
        widget.color_combo.setCurrentIndex(0)
        assert axes.get_legend() is not None

    def test_plain_by_default(self, widget):
        widget._show_sources([
            self._source("DYNML-A-0001", velocity=18.0),
            self._source("DYNML-A-0002", velocity=21.0)])
        assert widget.color_combo.field() is None
        assert widget.color_legend.isHidden()

    def test_nothing_to_choose_for_one_test(self, widget):
        widget._show_sources([self._source("DYNML-A-0001", velocity=18.0)])
        assert not widget.color_combo.isEnabled()


class TestControlledMaterials:
    """What the data export warns about."""

    def _names(self, sources):
        widget = SimpleNamespace(ontology_manager=object(), _sources=sources)
        return VisualizationWidget._controlled_materials(widget)

    def test_by_specimen(self, monkeypatch):
        monkeypatch.setattr(
            widget_module, "export_controlled_names",
            lambda _om, specimens: ["Secret"] if "DYNML-SCX-0001" in specimens else [])
        assert self._names([_src("DYNML-SCX-0001", "raw")]) == ["Secret"]
        assert self._names([_src("DYNML-A356-0001", "raw")]) == []

    def test_a_file_of_the_restricted_tree(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config_mod.config, "RESTRICTED_DATA_DIR", tmp_path)
        monkeypatch.setattr(
            widget_module, "export_controlled_names", lambda _om, specimens: [])
        source = _src("curve", "processed")
        assert self._names([source]) == []
        source.path = tmp_path / "calibration" / "curve.csv"
        assert self._names([source]) == ["curve.csv"]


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
