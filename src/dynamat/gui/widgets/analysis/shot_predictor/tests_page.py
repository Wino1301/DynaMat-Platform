"""The "Recorded tests" page: how well would the tests have been predicted?

Role
----
:class:`TestsPage` lists the analysed tests of the chosen material, predicts
the selected ones up to four ways and shows each prediction against the
measurement: curves for the selected test, errors in the table, medians for
the campaign.  The table can be exported; nothing is written to the records.

Ontology Terms
--------------
- ``dyn:StrikerBar``, ``dyn:PulseShaper`` — names shown in the table
- ``dyn:isExportControlled`` — keeps an export of such a material out of the
  synced data tree

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.planning.recorded` — the four methods.
- :mod:`dynamat.ontology.query.export_control` — the flag lookup.

Notes
-----
**Results belong to one flow stress.**  They are dropped when the material,
the run or the network option changes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QFileDialog, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from dynamat.config import config
from dynamat.gui.widgets.base.tasks import TaskRunner
from dynamat.gui.widgets.plotting import TraceSpec
from dynamat.mechanical.shpb.planning import (
    METHODS, Comparison, LaunchHistory, Method, RecordedTest, compare_test,
    comparison_table,
)
from dynamat.ontology.query.export_control import (
    export_controlled_names, is_material_export_controlled,
)

from .display import Units, describe_error, instance_items, number_item
from .material_bar import FlowChoice
from .plots import MEASURED, PALETTE, TABLE_AND_PLOTS, PlotTabs


class _MethodText(NamedTuple):
    label: str
    tip: str


_METHOD_TEXT: dict[Method, _MethodText] = {
    "direct": _MethodText(
        "Direct read",
        "The flow stress at the measured strain, strain rate and temperature.\n"
        "Tests the material law alone."),
    "constant_rate": _MethodText(
        "Constant rate",
        "The law integrated at the test's mean strain rate up to its peak "
        "strain.\nNo bars."),
    "measured_pulse": _MethodText(
        "Full SHPB, recorded pulse",
        "The whole experiment solved on the recorded incident pulse."),
    "from_pressure": _MethodText(
        "Full SHPB, from pressure",
        "The whole experiment planned from the launch pressure alone, with the\n"
        "test itself left out: what 'Plan a shot' would have said."),
}
_METHOD_COLOR = dict(zip(METHODS, PALETTE))

#: Header, column of :func:`comparison_table`, decimals, factor.
_MEASURED_COLUMNS = (
    ("Velocity (m/s)", "velocity_m_per_s", 1, 1.0),
    ("Strain rate (1/s)", "strain_rate_per_s", 0, 1.0),
    ("Peak true\nstrain (%)", "peak_true_strain", 1, 100.0),
    ("Peak true\nstress (MPa)", "peak_true_stress_MPa", 0, 1.0),
)
_ERROR_COLUMNS = (
    ("Direct read:\nstress error (%)", "direct_stress_error_pct"),
    ("Constant rate:\nstress error (%)", "constant_rate_stress_error_pct"),
    ("Recorded pulse:\nstrain error (%)", "measured_pulse_strain_error_pct"),
    ("Recorded pulse:\nstress error (%)", "measured_pulse_stress_error_pct"),
    ("From pressure:\nstrain error (%)", "from_pressure_strain_error_pct"),
    ("From pressure:\nstress error (%)", "from_pressure_stress_error_pct"),
)
_RECORD_HEADERS = ("Test", "Date", "Pressure (psi)")
_RESULT_HEADERS = tuple(column[0] for column in (*_MEASURED_COLUMNS, *_ERROR_COLUMNS))
_HEADERS = (*_RECORD_HEADERS, *_RESULT_HEADERS, "Notes", "Striker", "Pulse shaper")
_FIRST_RESULT = len(_RECORD_HEADERS)
_NOTES = _HEADERS.index("Notes")


class TestsPage(QWidget):
    """Table, plots and campaign summary of the recorded tests.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    history : LaunchHistory
        The recorded shots, shared with the other page.
    runner : TaskRunner
        Runs the comparisons.
    flow : Callable
        Returns the current :class:`~.material_bar.FlowChoice` or ``None``.
    parent : QWidget or None, optional
        Qt parent.

    Signals
    -------
    problem : pyqtSignal[str]
        Something the user has to change first, as a sentence.
    """

    __test__ = False        # a widget, not a pytest class

    problem = pyqtSignal(str)

    def __init__(
        self, om: Any, history: LaunchHistory, runner: TaskRunner,
        flow: Callable[[], FlowChoice | None], parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._om, self._history, self._runner, self._flow = om, history, runner, flow
        self._units = Units(om)
        self._choice: FlowChoice | None = None      # what _results belong to
        self._results: dict[str, Comparison | str] = {}
        self._names: dict[str, str] = {}
        self._build()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self.method_checks: dict[Method, QCheckBox] = {}
        top = QHBoxLayout()
        top.addWidget(QLabel("Predict with:"))
        for method in METHODS:
            check = QCheckBox(_METHOD_TEXT[method].label)
            check.setToolTip(_METHOD_TEXT[method].tip)
            check.setChecked(True)
            self.method_checks[method] = check
            top.addWidget(check)
        top.addStretch(1)
        self.selected_button = QPushButton("Compare selected")
        self.all_button = QPushButton("Compare all")
        self.stop_button = QPushButton("Stop")
        self.export_button = QPushButton("Export CSV ...")
        for button in (self.selected_button, self.all_button, self.stop_button,
                       self.export_button):
            top.addWidget(button)
        self.stop_button.setEnabled(False)

        self.table = QTableWidget(0, len(_HEADERS))
        self.table.setHorizontalHeaderLabels(list(_HEADERS))
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(1, Qt.SortOrder.AscendingOrder)
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)

        self.plots = PlotTabs(self._om, (
            ("Stress-strain", "True strain", "True stress (MPa)"),
            ("Incident pulse", "Time (µs)", "Incident strain"),
            ("Strain", "Time (µs)", "True strain"),
        ), self._controlled_materials)
        lower = QWidget()
        rows = QVBoxLayout(lower)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.addWidget(self.table, 1)
        rows.addWidget(self.summary_label)
        # Table and plots side by side, as on "Plan a shot".
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(lower)
        split.addWidget(self.plots)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        split.setSizes(list(TABLE_AND_PLOTS))
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(top)
        outer.addWidget(split, 1)

        self.selected_button.clicked.connect(lambda: self.compare(self.selected_tests()))
        self.all_button.clicked.connect(lambda: self.compare(self.tests()))
        self.stop_button.clicked.connect(self._runner.stop)
        self.export_button.clicked.connect(self._on_export)
        self.table.itemSelectionChanged.connect(self._draw)

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    def set_tests(self, tests: Sequence[RecordedTest]) -> None:
        """List the analysed tests of the chosen material."""
        self._names = {uri: label for cls in ("dyn:StrikerBar", "dyn:PulseShaper")
                       for label, uri in instance_items(self._om, cls)}
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(tests))
        for row, test in enumerate(tests):
            name = QTableWidgetItem(test.test_id.removesuffix("_SHPBTest"))
            name.setData(Qt.ItemDataRole.UserRole, test)
            for column, item in (
                (0, name), (1, QTableWidgetItem(test.date)),
                (2, number_item(self._units.show(test.pressure, "unit:PSI"), 1)),
                (_NOTES + 1, QTableWidgetItem(self._name(test.striker))),
                (_NOTES + 2, QTableWidgetItem(self._name(test.shaper))),
            ):
                self.table.setItem(row, column, item)
            self._clear_result(row)
        self.table.setSortingEnabled(True)
        self.drop_results()

    def _name(self, uri: str | None) -> str:
        if uri is None:
            return "None"
        return self._names.get(uri) or self._om.namespace_manager.extract_local_name(uri)

    def _test(self, row: int) -> RecordedTest:
        return self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)

    def tests(self) -> list[RecordedTest]:
        """Return the listed tests in table order."""
        return [self._test(row) for row in range(self.table.rowCount())]

    def selected_tests(self) -> list[RecordedTest]:
        """Return the tests of the selected rows in table order."""
        return [self._test(row)
                for row in sorted({i.row() for i in self.table.selectedIndexes()})]

    # ------------------------------------------------------------------
    # Compare
    # ------------------------------------------------------------------

    def compare(self, tests: Sequence[RecordedTest]) -> None:
        """Predict *tests* with the checked methods, one after the other."""
        choice = self._flow()
        methods = [m for m, check in self.method_checks.items() if check.isChecked()]
        for missing, text in (
            (choice is None, "Select a material and its flow stress first."),
            (not methods, "Check at least one way to predict the tests."),
            (not tests, "Select one or more tests in the table."),
        ):
            if missing:
                self.problem.emit(text)
                return
        self._choice = choice

        def run(worker) -> None:
            material, source = choice.resolve(self._om)
            for done, test in enumerate(tests, start=1):
                if worker.isInterruptionRequested():
                    return
                try:
                    result = compare_test(
                        self._om, self._history, test, material, source, methods,
                        ranges=choice.ranges)
                except ValueError as exc:
                    result = describe_error(self._om, exc)
                worker.progress.emit((choice, done, len(tests), test, result))

        self._runner.run("compare", f"Predicting {len(tests)} tests ...", run,
                         lambda _none: self._summarise(), self._on_result)

    def set_busy(self, busy: bool) -> None:
        """Allow one comparison at a time."""
        self.selected_button.setEnabled(not busy)
        self.all_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)

    def _on_result(self, progress: tuple) -> None:
        choice, done, total, test, result = progress
        if choice != self._choice:
            return                      # the flow stress changed meanwhile
        self._results[test.test_id] = result
        self.summary_label.setText(f"{done} of {total} tests predicted")
        row = next((r for r in range(self.table.rowCount()) if self._test(r) == test), None)
        if row is None:
            return
        self.table.setSortingEnabled(False)
        self._show_result(row, result)
        self.table.setSortingEnabled(True)
        if test in self.selected_tests():
            self._draw()

    def _show_result(self, row: int, result: Comparison | str) -> None:
        self._clear_result(row)
        if isinstance(result, str):
            self.table.setItem(row, _NOTES, QTableWidgetItem(result))
            return
        values = comparison_table(self._om, [result]).iloc[0]
        items = [number_item(None if pd.isna(values[key]) else factor * values[key], digits)
                 for _, key, digits, factor in _MEASURED_COLUMNS]
        items += [number_item(None if pd.isna(values[key]) else values[key], 1, sign=True)
                  for _, key in _ERROR_COLUMNS]
        notes = list(result.warnings)
        notes += [f"{_METHOD_TEXT[m].label}: {why}" for m, why in result.skipped.items()]
        if result.shot is not None:
            notes += result.shot.warnings
        items.append(QTableWidgetItem(" ".join(notes)))
        for column, item in enumerate(items, start=_FIRST_RESULT):
            self.table.setItem(row, column, item)

    def _clear_result(self, row: int) -> None:
        for column in range(_FIRST_RESULT, _NOTES):
            self.table.setItem(row, column, number_item(None))
        self.table.setItem(row, _NOTES, QTableWidgetItem(""))

    def drop_results(self) -> None:
        """Forget the predictions: they belong to another flow stress."""
        if self._choice is not None:
            self._runner.stop()         # a comparison may still be running
        self._results, self._choice = {}, None
        self.table.setSortingEnabled(False)
        for row in range(self.table.rowCount()):
            self._clear_result(row)
        self.table.setSortingEnabled(True)
        self.summary_label.setText(
            f"{self.table.rowCount()} analysed tests of this material"
            if self._flow() is not None or self.table.rowCount() else "")
        self._draw()

    # ------------------------------------------------------------------
    # Campaign
    # ------------------------------------------------------------------

    def _compared(self) -> list[Comparison]:
        return [r for t in self.tests()
                if isinstance(r := self._results.get(t.test_id), Comparison)]

    def _summarise(self) -> None:
        """Say how far off each method is over the tests predicted so far."""
        compared = self._compared()
        if self._choice is None:
            return
        failed = sum(isinstance(r, str) for r in self._results.values())
        lines = [f"{len(compared)} tests predicted with {self._choice.name}"
                 + (f", {failed} could not be read" if failed else "")
                 + (". Median error, and typical size of the error:" if compared else ".")]
        table = comparison_table(self._om, compared) if compared else pd.DataFrame()
        for method in METHODS:
            parts = []
            for quantity in ("strain", "stress"):
                key = f"{method}_{quantity}_error_pct"
                errors = table[key].dropna().astype(float) if key in table else []
                if len(errors):
                    parts.append(f"peak {quantity} {errors.median():+.1f} % "
                                 f"({errors.abs().median():.1f} %)")
            if parts:
                lines.append(f"{_METHOD_TEXT[method].label}: {', '.join(parts)}")
        self.summary_label.setText("\n".join(lines))

    def _on_export(self) -> None:
        if not self._compared():
            self.problem.emit("Compare some tests first: there is nothing to export.")
            return
        name = self._om.namespace_manager.extract_local_name(self._choice.material)
        path, _ = QFileDialog.getSaveFileName(
            self, "Export the comparison", f"{name}_predictions.csv", "CSV files (*.csv)")
        if path:
            self.export(Path(path))

    def export(self, path: Path) -> None:
        """Write the predicted tests to a CSV file.

        An export-controlled material is refused inside the synced data tree.
        """
        material = self._choice.material
        if (is_material_export_controlled(self._om, material)
                and path.resolve().is_relative_to(Path(config.USER_DATA_DIR).resolve())):
            self.problem.emit(
                "This material is export-controlled: save the file outside the "
                "synced data folder.")
            return
        table = comparison_table(self._om, self._compared())
        table.insert(0, "material", self._om.namespace_manager.extract_local_name(material))
        table.insert(1, "flow_stress", self._choice.name)
        try:
            table.to_csv(path, index=False)
        except OSError as exc:
            self.problem.emit(f"The file could not be written: {exc}")
            return
        self.summary_label.setText(f"{len(table)} tests written to {path}")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------

    def _controlled_materials(self) -> list[str]:
        """The material of the predictions, when it is export controlled."""
        return export_controlled_names(
            self._om, [self._choice.material] if self._choice else [])

    def _draw(self) -> None:
        """Plot the first selected test that was predicted."""
        result = next((r for t in self.selected_tests()
                       if isinstance(r := self._results.get(t.test_id), Comparison)), None)
        if result is None:
            self.plots.draw([], [], [])
            return
        to_us = self._units.show(1.0, "unit:MicroSEC")
        measured = result.measured
        name = result.test.test_id.removesuffix("_SHPBTest")
        style = {"color": MEASURED}
        curves = [TraceSpec(measured.strain, measured.stress,
                            label=f"{name}, measured", style=style)]
        pulses = [TraceSpec(to_us * measured.time, measured.incident,
                            label=f"{name}, recorded", style=style)]
        strains = [TraceSpec(to_us * measured.time, measured.strain,
                             label=f"{name}, measured", style=style)]
        for method, response in result.predictions.items():
            spec = {"label": _METHOD_TEXT[method].label,
                    "style": {"color": _METHOD_COLOR[method], "linestyle": "--"}}
            curves.append(TraceSpec(response.strain, response.stress, **spec))
            if method in ("measured_pulse", "from_pressure"):
                strains.append(TraceSpec(to_us * response.time, response.strain, **spec))
            if method == "from_pressure":
                pulses.append(TraceSpec(to_us * response.time, response.incident, **spec))
        self.plots.draw(curves, pulses, strains)
