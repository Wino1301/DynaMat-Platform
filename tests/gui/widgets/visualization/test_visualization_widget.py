"""Tests for dynamat.gui.widgets.visualization.visualization_widget.

The loading tests check rows of a live widget whose files are made up; the
grouping logic behind the aggregate overlay is exercised without a widget by
calling the static :meth:`VisualizationWidget._aggregate_groups` directly.

Validates that:
- Checking a test reads only that test, off the GUI thread; unchecking reads
  nothing, and stops a read that has not started.
- A file that cannot be read is reported and leaves the others drawn.
- Opening the tab again reads the checked tests whose files changed, only.
- An opened file stays until a test is checked; the axis choice outlives an
  empty table.
- The selected row's curves stand out; ticking a box draws no emphasis.
- Experiment (raw / processed) and simulation sources of the same material
  form *separate* aggregate groups, so each reduces to its own band and a
  group never mixes the experiment / sim column schemas (the mix is what
  crashed ``aggregate_by_interp``).
- Different materials stay in different groups; first-seen order is preserved.
- "Color by" offers what differs between the loaded tests, colors the
  curves by it and names it on them; a test's simulation shares its color,
  Y columns differ by line style.  The plot's own legend stays away above a
  few curves, with or without a value to color by.
- The export-controlled materials named before a data export come from the
  loaded specimens; a file opened from the restricted tree counts by itself.
"""

from __future__ import annotations

import threading
from dataclasses import replace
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


def _finish(qtbot, widget) -> None:
    """Wait until the widget's worker has nothing left to do."""
    qtbot.waitUntil(lambda: not widget.runner.is_busy, timeout=10_000)


class _Files:
    """Four made-up tests; counts what is read and can fail or wait."""

    def __init__(self):
        self.tests = [
            widget_module.ds.TestFiles(
                f"DYNML-A-{i:04d}", f"T{i}", raw_csv=Path(f"r{i}"),
                processed_csv=Path(f"p{i}"), stamp=(1,))
            for i in range(1, 5)
        ]
        self.read: list[str] = []
        self.threads: set[int] = set()
        self.unreadable: set[str] = set()
        self.gate = threading.Event()
        self.gate.set()
        self.reading = threading.Event()

    def load(self, request, _om):
        self.reading.set()
        self.gate.wait(10)
        self.read.append(f"{request.test.test_id} {request.kind}")
        self.threads.add(threading.get_ident())
        if request.test.test_id in self.unreadable:
            raise ValueError("no columns")
        source = _src(request.test.specimen_id, request.kind)
        source.test_id = request.test.test_id
        source.dataframe = pd.DataFrame({"x": [0.0, 1.0], "a": [0.0, 1.0], "b": [0.0, 2.0]})
        return source


class TestLoading:

    @pytest.fixture
    def files(self, monkeypatch):
        files = _Files()
        monkeypatch.setattr(widget_module.ds, "discover_tests", lambda: list(files.tests))
        monkeypatch.setattr(widget_module.ds, "load_request", files.load)
        monkeypatch.setattr(widget_module.ds, "test_values", lambda _test, _om: {})
        return files

    @pytest.fixture
    def widget(self, qtbot, ontology_manager, files):
        widget = VisualizationWidget(ontology_manager)
        qtbot.addWidget(widget)
        _finish(qtbot, widget)
        yield widget
        files.gate.set()
        widget.runner.shutdown()

    @staticmethod
    def _check(widget, files, *numbers, checked=True):
        widget.table._set_checked([files.tests[n - 1] for n in numbers], checked)

    @staticmethod
    def _drawn(widget):
        return [source.test_id for source in widget._sources]

    def test_opens_with_nothing_checked(self, widget, files):
        assert len(widget.table.shown_tests()) == 4
        assert files.read == [] and widget._sources == []

    def test_reads_only_what_is_new(self, qtbot, widget, files):
        self._check(widget, files, 2)
        _finish(qtbot, widget)
        self._check(widget, files, 4, 1)
        _finish(qtbot, widget)
        assert files.read == ["T2 processed", "T1 processed", "T4 processed"]
        assert self._drawn(widget) == ["T1", "T2", "T4"]
        assert threading.get_ident() not in files.threads

    def test_unchecking_redraws_at_once(self, qtbot, widget, files):
        self._check(widget, files, 1, 2)
        _finish(qtbot, widget)
        self._check(widget, files, 1, checked=False)
        assert self._drawn(widget) == ["T2"] and len(files.read) == 2
        self._check(widget, files, 2, checked=False)
        assert self._drawn(widget) == [] and widget.plot.figure.axes[0].lines[:] == []

    def test_unchecking_stops_a_read_that_has_not_started(self, qtbot, widget, files):
        files.gate.clear()
        self._check(widget, files, 1, 2, 3)
        assert files.reading.wait(10)
        self._check(widget, files, 3, checked=False)
        files.gate.set()
        _finish(qtbot, widget)
        assert files.read == ["T1 processed", "T2 processed"]
        assert self._drawn(widget) == ["T1", "T2"]

    def test_checking_more_while_reading(self, qtbot, widget, files):
        files.gate.clear()
        for number in (1, 2, 3, 4):
            self._check(widget, files, number)
        files.gate.set()
        _finish(qtbot, widget)
        assert sorted(files.read) == [f"T{n} processed" for n in (1, 2, 3, 4)]
        assert self._drawn(widget) == ["T1", "T2", "T3", "T4"]
        assert widget.load_label.text() == ""

    def test_another_kind_adds_its_files(self, qtbot, widget, files):
        self._check(widget, files, 1)
        _finish(qtbot, widget)
        widget.raw_check.setChecked(True)
        _finish(qtbot, widget)
        assert files.read == ["T1 processed", "T1 raw"]
        widget.processed_check.setChecked(False)
        assert [source.kind for source in widget._sources] == ["raw"]

    def test_an_unreadable_file_is_reported(self, qtbot, widget, files):
        files.unreadable = {"T2"}
        self._check(widget, files, 1, 2)
        _finish(qtbot, widget)
        assert self._drawn(widget) == ["T1"]
        assert widget.load_label.text().startswith("1 of 2 files could not be read")
        self._check(widget, files, 3)
        _finish(qtbot, widget)
        assert files.read.count("T2 processed") == 1    # not tried again while checked

    def test_an_unexpected_failure_keeps_what_was_read(self, qtbot, widget, files, monkeypatch):
        def values(test, _om):
            if test.test_id == "T2":
                raise RuntimeError("graph changed")
            return {}

        monkeypatch.setattr(widget_module.ds, "test_values", values)
        self._check(widget, files, 1, 2)
        _finish(qtbot, widget)
        assert self._drawn(widget) == ["T1"]
        assert "graph changed" in widget.load_label.text()

    def test_refresh_reads_changed_tests_again(self, qtbot, widget, files):
        self._check(widget, files, 1, 2)
        _finish(qtbot, widget)
        widget.refresh()
        _finish(qtbot, widget)
        assert len(files.read) == 2
        files.tests[1] = replace(files.tests[1], stamp=(2,))
        files.tests.append(widget_module.ds.TestFiles(
            "DYNML-A-0005", "T5", processed_csv=Path("p5")))
        widget.refresh()
        _finish(qtbot, widget)
        assert files.read[2:] == ["T2 processed"]
        assert self._drawn(widget) == ["T1", "T2"] and len(widget.table.shown_tests()) == 5

    def test_an_opened_file_stays_until_a_test_is_checked(
        self, qtbot, widget, files, monkeypatch,
    ):
        self._check(widget, files, 1)
        _finish(qtbot, widget)
        opened = _src("curve", "processed")
        monkeypatch.setattr(
            widget_module.QFileDialog, "getOpenFileName", lambda *_a: ("curve.csv", ""))
        monkeypatch.setattr(widget_module.ds, "load_source", lambda *_a: opened)
        widget._on_open_file()
        files.tests.pop()
        widget.refresh()
        _finish(qtbot, widget)
        assert widget._sources == [opened] and widget.table.checked_tests() == []
        self._check(widget, files, 2)
        _finish(qtbot, widget)
        assert self._drawn(widget) == ["T2"]

    def test_a_file_opened_while_tests_are_read_stays(self, qtbot, widget, files, monkeypatch):
        opened = _src("curve", "processed")
        monkeypatch.setattr(
            widget_module.QFileDialog, "getOpenFileName", lambda *_a: ("curve.csv", ""))
        monkeypatch.setattr(widget_module.ds, "load_source", lambda *_a: opened)
        files.gate.clear()
        self._check(widget, files, 1, 2)
        assert files.reading.wait(10)
        widget._on_open_file()
        files.gate.set()
        _finish(qtbot, widget)
        assert files.read == ["T1 processed"] and widget._sources == [opened]

    def test_the_axes_outlive_an_empty_table(self, qtbot, widget, files):
        self._check(widget, files, 1)
        _finish(qtbot, widget)
        widget.x_combo.setCurrentIndex(widget.x_combo.findData("b"))
        widget.y_list.item(0).setCheckState(Qt.CheckState.Checked)
        self._check(widget, files, 1, checked=False)
        self._check(widget, files, 2)
        _finish(qtbot, widget)
        assert widget.x_combo.currentData() == "b" and widget._selected_y_columns() == ["x"]

    def test_the_selected_row_stands_out(self, qtbot, widget, files):
        self._check(widget, files, 1, 2)
        _finish(qtbot, widget)
        widget.x_combo.setCurrentIndex(widget.x_combo.findData("x"))
        widget.y_list.item(1).setCheckState(Qt.CheckState.Checked)

        def alphas():
            return [line.get_alpha() for line in widget.plot.figure.axes[0].lines]

        assert alphas() == [1.0, 1.0]
        colors = [line.get_color() for line in widget.plot.figure.axes[0].lines]
        widget.table.view.selectRow(1)
        assert alphas() == [0.2, 1.0]
        assert [line.get_color() for line in widget.plot.figure.axes[0].lines] == colors
        widget.table.view.selectRow(3)      # not plotted: nothing to point at
        assert alphas() == [1.0, 1.0]


class TestColorBy:

    _VELOCITY = ("Test", "https://dynamat.utep.edu/ontology#hasStrikerVelocity")
    _MATERIAL = ("Specimen", "https://dynamat.utep.edu/ontology#hasMaterial")

    @pytest.fixture
    def widget(self, qtbot, ontology_manager, monkeypatch):
        monkeypatch.setattr(widget_module.ds, "discover_tests", lambda: [])
        widget = VisualizationWidget(ontology_manager)
        qtbot.addWidget(widget)
        _finish(qtbot, widget)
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
        assert axes.get_legend() is None

    def test_plain_by_default(self, widget):
        widget._show_sources([
            self._source("DYNML-A-0001", velocity=18.0),
            self._source("DYNML-A-0002", velocity=21.0)])
        assert widget.color_combo.field() is None
        assert widget.color_legend.isHidden()

    def test_nothing_to_choose_for_one_test(self, widget):
        widget._show_sources([self._source("DYNML-A-0001", velocity=18.0)])
        assert not widget.color_combo.isEnabled()


class TestFileNotice:
    """One line, only when a plotted file is not the one its record describes."""

    def test_shown_and_hidden(self, qtbot, ontology_manager, monkeypatch):
        monkeypatch.setattr(widget_module.ds, "discover_tests", lambda: [])
        widget = VisualizationWidget(ontology_manager)
        qtbot.addWidget(widget)
        same, changed = _src("DYNML-SS316-0001", "processed"), _src("DYNML-SS316-0002", "processed")
        widget._show_sources([same, changed])
        assert widget.file_notice.isHidden()
        changed.file_status = "differs"
        widget._show_sources([same, changed])
        assert not widget.file_notice.isHidden()
        assert widget.file_notice.text().startswith("1 of 2 files changed after their record was written: ")
        widget._show_placeholder("Select one or more specimens.")
        assert widget.file_notice.isHidden()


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
