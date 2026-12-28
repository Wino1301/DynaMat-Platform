"""The "Plan a shot" page: one known quantity in, the whole shot out.

Role
----
:class:`PlanPage` collects bars, striker, pulse shaper, momentum trap and
specimen size, takes one quantity the user knows (launch pressure, striker
velocity, incident stress, applied specimen stress, strain or momentum trap
gap) and shows the others with the predicted response.  Each prediction is a row of a session
table, so configurations can be compared; nothing is saved.  "Load recorded
test" adds a specimen's analysed test as a row too, measured the way a plan
is described, so a plan can be set beside the shot that was fired.

Ontology Terms
--------------
- ``dyn:IncidentBar``, ``dyn:StrikerBar``, ``dyn:PulseShaper``,
  ``dyn:MomentumTrap`` — the catalog entries offered

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.planning` — all of the physics.
- :mod:`.material_bar` — the material and flow stress used.

Notes
-----
**Strikers follow the bar**: only those of the bar's material and diameter
are offered, since the planned pulse holds for a matching pair.

**Rise and fall times** are filled from the recorded shots whenever the
striker or the shaper changes, and may be overwritten.

**A recorded row joins the selection**, so the plan in view stays beside
it; a new plan replaces the selection.  Recorded curves are drawn wide and
pale under the plans' lines, in the colour of their row.

**The momentum trap gap** of every row is how far its pulse moves the
incident bar's impact end before the pulse starts to fall
(:func:`~dynamat.mechanical.shpb.planning.bar_end_travel`), beside the
travel over the whole pulse and the gap the plan started from or the test
was fired with.  A trap closed at impact has no gap to start from.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from PyQt6.QtCore import QItemSelectionModel, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QPushButton, QScrollArea, QSplitter,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from dynamat.gui.widgets.base.tasks import TaskRunner
from dynamat.gui.widgets.plotting import TraceSpec
from dynamat.mechanical.shpb.core.incident_pulse import trap_closed
from dynamat.mechanical.shpb.planning import (
    LaunchCurve, LaunchHistory, MissingCatalogValue, PulseRamps, RecordedShot,
    RecordedTest, Shot, SpecimenRef, Target, bar_family, fit_launch, plan_shot,
    prepare_setup, read_recorded_shot, read_si, read_specimen, typical_ramps,
)
from dynamat.models.calibration.pinn.forward.inputs import SpecimenGeometry
from dynamat.ontology.query.export_control import export_controlled_names

from .display import (
    Units, describe_error, fill_combo, instance_items, number_item,
)
from .material_bar import FlowChoice
from .plots import TABLE_AND_PLOTS, PlotTabs, shot_color


@dataclass(frozen=True)
class _Start:
    """A quantity a plan can start from, as the user enters it."""

    label: str
    target: Target
    unit: str | None        # ``None``: a strain in percent
    suffix: str
    default: float
    maximum: float
    engineering: bool = False
    decimals: int = 1
    step: float = 1.0

    def to_si(self, value: float, units: Units) -> float:
        """Return the planner's *value*: SI, strains true."""
        if self.unit is not None:
            return units.si(value, self.unit)
        strain = value / 100.0
        return -math.log1p(-strain) if self.engineering else strain


_STARTS = (
    _Start("Launch pressure", "pressure", "unit:PSI", " psi", 30.0, 1000.0),
    _Start("Striker velocity", "velocity", "unit:M-PER-SEC", " m/s", 20.0, 100.0),
    _Start("Incident stress (in the bar)", "incident_stress", "unit:MegaPA",
           " MPa", 500.0, 10000.0),
    _Start("Applied specimen stress", "applied_stress", "unit:MegaPA",
           " MPa", 1000.0, 50000.0),
    _Start("Peak engineering strain", "strain", None, " %", 10.0, 95.0, engineering=True),
    _Start("Peak true strain", "strain", None, " %", 10.0, 300.0),
    _Start("Momentum trap gap", "trap_gap", "unit:MilliM", " mm", 1.85, 50.0,
           decimals=2, step=0.05),
)

_COLUMNS = (
    ("#", "Number of the prediction, also in the plots"),
    ("Material", ""),
    ("Pressure (psi)", "Launch pressure, from the recorded shots"),
    ("Velocity (m/s)", "Striker velocity"),
    ("Incident (MPa)", "Stress of the pulse in the incident bar"),
    ("Applied (MPa)", "Incident stress times bar area over specimen area"),
    ("True strain (%)", "Predicted peak"),
    ("Eng. strain (%)", "Predicted peak"),
    ("Specimen stress (MPa)", "Predicted peak true stress of the specimen"),
    ("Strain rate (1/s)", "Mean true strain rate while the specimen flows"),
    ("Trap gap (mm)", "Momentum trap gap that closes as the pulse starts to fall: how "
                      "far the incident bar's impact end moves until then"),
    ("Bar end travel (mm)", "How far the impact end moves over the whole pulse, "
                            "V L / c: the widest gap that still closes"),
    ("Gap set (mm)", "The gap the plan started from, or the one on the test's record"),
    ("Striker", ""),
    ("Pulse shaper", ""),
    ("Specimen (mm)", "Height x diameter"),
    ("Flow stress", "Calibration run or catalog power law; 'Measured' for a "
                    "recorded test"),
    ("Notes", "What makes the prediction doubtful"),
)


#: Width and opacity of a recorded curve, drawn under the plans' lines.
_RECORDED_STYLE = {"linewidth": 4.0, "alpha": 0.45}


@dataclass(frozen=True)
class Plan:
    """A row of the session table: a planned shot or a recorded one."""

    number: int
    labels: tuple[str, str, str, str]   # material, striker, shaper, size
    shot: Shot | RecordedShot
    source: str                         # flow stress, or the recorded test
    material: str                       # URI, "" when none was chosen

    @property
    def recorded(self) -> bool:
        """Whether the row is a recorded test."""
        return isinstance(self.shot, RecordedShot)


def _spin(suffix: str, maximum: float, decimals: int, step: float) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(0.0, maximum)
    box.setSingleStep(step)
    box.setSuffix(suffix)
    return box


def _note() -> QLabel:
    label = QLabel()
    label.setWordWrap(True)
    return label


class PlanPage(QWidget):
    """Setup form, session table and plots of planned shots.

    Parameters
    ----------
    om : OntologyManager
        Loaded ontology and catalog.
    history : LaunchHistory
        The recorded shots, shared with the other page.
    runner : TaskRunner
        Runs the reads and the solves.
    flow : Callable
        Returns the current :class:`~.material_bar.FlowChoice` or ``None``.
    parent : QWidget or None, optional
        Qt parent.

    Signals
    -------
    problem : pyqtSignal[str]
        Something the user has to change first, as a sentence.
    """

    problem = pyqtSignal(str)

    def __init__(
        self, om: Any, history: LaunchHistory, runner: TaskRunner,
        flow: Callable[[], FlowChoice | None], parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._om, self._history, self._runner, self._flow = om, history, runner, flow
        self._units = Units(om)
        self._count = 0
        self._shots: list = []
        self._shots_of = ""             # striker the shots belong to
        self._strikers: list[tuple[str, str, tuple[str, float] | None]] = []
        self._tests: dict[str, list[RecordedTest]] = {}     # by specimen URI
        self._build()
        self._on_start()
        self.reload()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build(self) -> None:
        self.bar_combo, self.striker_combo = QComboBox(), QComboBox()
        self.launch_label = _note()
        self.shaper_combo, self.trap_combo = QComboBox(), QComboBox()
        self.rise_spin = _spin(" µs", 1000.0, 1, 1.0)
        self.fall_spin = _spin(" µs", 1000.0, 1, 1.0)
        self.ramps_label = _note()

        self.specimen_combo = QComboBox()
        self.specimen_combo.setToolTip("Fills the size from a recorded specimen")
        self.recorded_button = QPushButton("Load recorded test")
        self.recorded_button.setToolTip(
            "Adds the specimen's analysed test to the table, measured as a plan\n"
            "is described, to set beside the plans.  Only a specimen with an\n"
            "analysed test has one.")
        self.height_spin = _spin(" mm", 1000.0, 3, 0.1)
        self.diameter_spin = _spin(" mm", 1000.0, 3, 0.1)
        self.height_spin.setValue(6.35)
        self.diameter_spin.setValue(6.35)

        self.start_combo = QComboBox()
        for start in _STARTS:
            self.start_combo.addItem(start.label, start)
        self.value_spin = _spin("", 1.0, 1, 1.0)
        self.predict_button = QPushButton("Predict")

        form = QWidget()
        column = QVBoxLayout(form)
        for title, rows in (
            ("Bars and striker", (("Incident bar:", self.bar_combo),
                                  ("Striker:", self.striker_combo),
                                  ("", self.launch_label))),
            ("Pulse", (("Pulse shaper:", self.shaper_combo),
                       ("Momentum trap:", self.trap_combo),
                       ("Rise time:", self.rise_spin),
                       ("Fall time:", self.fall_spin),
                       ("", self.ramps_label))),
            ("Specimen", (("Size from:", self.specimen_combo),
                          ("", self.recorded_button),
                          ("Height:", self.height_spin),
                          ("Diameter:", self.diameter_spin))),
            ("Shot", (("Start from:", self.start_combo),
                      ("Value:", self.value_spin),
                      ("", self.predict_button))),
        ):
            box = QGroupBox(title)
            layout = QFormLayout(box)
            for text, widget in rows:
                if text:
                    layout.addRow(text, widget)
                else:
                    layout.addRow(widget)
            column.addWidget(box)
        column.addStretch(1)
        for combo in (self.bar_combo, self.striker_combo, self.shaper_combo,
                      self.trap_combo, self.specimen_combo):
            # Long catalog names must not set the form's width.
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(24)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(form)
        scroll.setMinimumWidth(form.sizeHint().width() + 24)

        self.table = QTableWidget(0, len(_COLUMNS))
        for i, (title, tip) in enumerate(_COLUMNS):
            item = QTableWidgetItem(title)
            item.setToolTip(tip)
            self.table.setHorizontalHeaderItem(i, item)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSortingEnabled(True)
        self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        self.remove_button = QPushButton("Remove selected")
        self.notes_label = _note()

        self.plots = PlotTabs(self._om, (
            ("Stress-strain", "True strain", "True stress (MPa)"),
            ("Bar pulses", "Time (µs)", "Bar stress (MPa)"),
            ("Strain rate", "True strain", "True strain rate (1/s)"),
        ), self._controlled_materials)
        lower = QWidget()
        rows = QVBoxLayout(lower)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.addWidget(self.table, 1)
        line = QHBoxLayout()
        line.addWidget(self.notes_label, 1)
        line.addWidget(self.remove_button)
        rows.addLayout(line)
        # Form, table and plots side by side: the table keeps its rows in view
        # while the plots use the whole height.
        split = QSplitter(Qt.Orientation.Horizontal)
        for pane in (scroll, lower, self.plots):
            split.addWidget(pane)
        split.setChildrenCollapsible(False)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 1)
        split.setSizes([scroll.minimumWidth(), *TABLE_AND_PLOTS])
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(split)
        self.set_specimens([])

        self.bar_combo.currentIndexChanged.connect(self._on_bar)
        self.striker_combo.currentIndexChanged.connect(lambda _i: self._read_shots())
        self.shaper_combo.currentIndexChanged.connect(self._fill_ramps)
        self.specimen_combo.currentIndexChanged.connect(self._on_specimen)
        self.recorded_button.clicked.connect(self.load_recorded)
        self.start_combo.currentIndexChanged.connect(self._on_start)
        self.predict_button.clicked.connect(self.predict)
        self.remove_button.clicked.connect(self._remove_selected)
        self.table.itemSelectionChanged.connect(self._draw)

    # ------------------------------------------------------------------
    # Bars, striker, pulse
    # ------------------------------------------------------------------

    def reload(self) -> None:
        """Read the catalog and the recorded shots again; keep the choices.

        Rise and fall times stay as they are unless striker or shaper had to
        change.
        """
        om = self._om
        self._strikers = [
            (label, uri, self._family_or_none(uri))
            for label, uri in instance_items(om, "dyn:StrikerBar")]
        fill_combo(self.bar_combo, instance_items(om, "dyn:IncidentBar"))
        fill_combo(self.trap_combo, [("None", None), *instance_items(om, "dyn:MomentumTrap")])
        same_shaper = fill_combo(
            self.shaper_combo, [("None", None), *instance_items(om, "dyn:PulseShaper")])
        same_striker = self._fill_strikers()
        self._read_shots(fill=not (same_shaper and same_striker))

    def _family_or_none(self, uri: str) -> tuple[str, float] | None:
        try:
            return bar_family(self._om, uri)
        except MissingCatalogValue:
            return None

    def _fill_strikers(self) -> bool:
        """Offer the strikers that match the bar; whether the choice stayed."""
        bar = self.bar_combo.currentData()
        family = self._family_or_none(bar) if bar else None
        return fill_combo(self.striker_combo, [
            (label, uri) for label, uri, own in self._strikers
            if family is not None and own == family])

    def _on_bar(self) -> None:
        self._fill_strikers()
        self._read_shots()

    def _read_shots(self, fill: bool = True) -> None:
        """Read the recorded shots of the striker's family.

        *fill* puts their rise and fall times into the form.
        """
        striker = self.striker_combo.currentData()
        self._shots, self._shots_of = [], ""
        if striker is None:
            self.launch_label.setText(
                "The catalog has no striker of this bar's material and diameter.")
            self._fill_ramps()
            return
        self.launch_label.setText("Reading the recorded shots ...")

        def read(_worker) -> tuple[list, LaunchCurve | None]:
            length = read_si(self._om, striker, "hasOriginalLength")["hasOriginalLength"]
            if length is None:
                raise MissingCatalogValue(striker, ("hasOriginalLength",))
            family = self._history.family(striker)
            return family, fit_launch(family, striker, length)

        self._runner.run("shots", "Reading the recorded shots ...", read,
                         lambda found: self._on_shots(striker, fill, *found))

    def _on_shots(
        self, striker: str, fill: bool, shots: list, curve: LaunchCurve | None,
    ) -> None:
        if striker != self.striker_combo.currentData():
            return
        self._shots, self._shots_of = shots, striker
        self.launch_label.setText(self._describe_launch(curve))
        if fill:
            self._fill_ramps()

    def _describe_launch(self, curve: LaunchCurve | None) -> str:
        if curve is None:
            return "No recorded shots: the launch pressure stays unknown."
        low, high = (self._units.show(p, "unit:PSI") for p in curve.pressure_range)
        whose = "" if curve.basis == "striker" else " of strikers like it"
        return (f"Pressure from {curve.n_shots} recorded shots{whose}, {low:.0f} to "
                f"{high:.0f} psi; velocity within {200.0 * curve.spread:.0f} % "
                f"(2 standard deviations).")

    def _fill_ramps(self) -> None:
        """Fill rise and fall from the recorded shots with this shaper."""
        striker = self._shots_of
        ramps = typical_ramps(
            self._shots, striker, self.shaper_combo.currentData()) if striker else None
        for spin, seconds in ((self.rise_spin, ramps and ramps.rise_time),
                              (self.fall_spin, ramps and ramps.fall_time)):
            spin.setValue(self._units.show(seconds, "unit:MicroSEC") or 0.0)
        if ramps is not None:
            self.ramps_label.setText(
                f"Median of {ramps.n_shots} recorded shots with this shaper; "
                "type other values to change them.")
        else:
            self.ramps_label.setText(
                "No recorded shot used this shaper: enter the rise and fall times."
                if striker else "")

    # ------------------------------------------------------------------
    # Specimen
    # ------------------------------------------------------------------

    def set_specimens(
        self, specimens: list[SpecimenRef], tests: Sequence[RecordedTest] = (),
    ) -> None:
        """Offer the recorded specimens of the chosen material.

        *tests* are their analysed tests, which "Load recorded test" adds.
        """
        self._tests = {}
        for test in tests:
            self._tests.setdefault(test.specimen, []).append(test)
        fill_combo(self.specimen_combo, [
            ("Typed values", None), *((ref.specimen_id, ref.uri) for ref in specimens)])
        self._offer_recorded()

    def _offer_recorded(self) -> None:
        self.recorded_button.setEnabled(
            bool(self._tests.get(self.specimen_combo.currentData())))

    def _on_specimen(self) -> None:
        """Fill the size from a recorded specimen."""
        self._offer_recorded()
        uri = self.specimen_combo.currentData()
        if uri is None:
            return
        try:
            size = read_specimen(self._om, uri)
        except ValueError as exc:
            self.problem.emit(describe_error(self._om, exc))
            return
        self.height_spin.setValue(self._units.show(size.height, "unit:MilliM"))
        self.diameter_spin.setValue(
            self._units.show(2.0 * math.sqrt(size.area / math.pi), "unit:MilliM"))

    def _size(self) -> SpecimenGeometry:
        height = self._units.si(self.height_spin.value(), "unit:MilliM")
        radius = 0.5 * self._units.si(self.diameter_spin.value(), "unit:MilliM")
        return SpecimenGeometry(height=height, area=math.pi * radius ** 2)

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def _on_start(self) -> None:
        start: _Start = self.start_combo.currentData()
        self.value_spin.setDecimals(start.decimals)
        self.value_spin.setSingleStep(start.step)
        self.value_spin.setMaximum(start.maximum)
        self.value_spin.setSuffix(start.suffix)
        self.value_spin.setValue(start.default)

    def _missing_input(self) -> str:
        """What the user still has to enter, ``""`` if nothing."""
        if self._flow() is None:
            return "Select a material and its flow stress first."
        if self.striker_combo.currentData() is None:
            return "Select an incident bar that has a matching striker."
        if not (self.height_spin.value() and self.diameter_spin.value()):
            return "Enter the specimen's height and diameter."
        if not (self.rise_spin.value() and self.fall_spin.value()):
            return "Enter the rise and fall times of the pulse."
        if not self.value_spin.value():
            return "Enter the value to start from."
        if (self.start_combo.currentData().target == "trap_gap"
                and trap_closed(self.trap_combo.currentData())):
            return "This momentum trap is closed at impact: it has no gap to start from."
        return ""

    def predict(self) -> None:
        """Plan the shot that the form describes and add it to the table."""
        missing = self._missing_input()
        if missing:
            self.problem.emit(missing)
            return
        choice, start, units = self._flow(), self.start_combo.currentData(), self._units
        value = start.to_si(self.value_spin.value(), units)
        inputs = {
            "bar": self.bar_combo.currentData(),
            "striker": self.striker_combo.currentData(),
            "shaper": self.shaper_combo.currentData(),
            "trap": self.trap_combo.currentData(),
            "specimen": self._size(),
            "ramps": PulseRamps(units.si(self.rise_spin.value(), "unit:MicroSEC"),
                                units.si(self.fall_spin.value(), "unit:MicroSEC")),
        }
        labels = (
            self._om.namespace_manager.extract_local_name(choice.material),
            self.striker_combo.currentText(), self.shaper_combo.currentText(),
            f"{self.height_spin.value():g} x {self.diameter_spin.value():g}",
        )

        def plan(_worker) -> Shot:
            material, source = choice.resolve(self._om)
            setup = prepare_setup(
                self._om, self._history, material=material, source=source,
                ranges=choice.ranges, **inputs)
            return plan_shot(setup, start.target, value)

        self._runner.run("predict", "Predicting the shot ...", plan,
                         lambda shot: self._add(choice, labels, shot))

    def _add(self, choice: FlowChoice, labels: tuple[str, str, str, str], shot: Shot) -> None:
        self._count += 1
        self._add_row(Plan(self._count, labels, shot, choice.name, choice.material))

    # ------------------------------------------------------------------
    # Recorded tests
    # ------------------------------------------------------------------

    def load_recorded(self) -> None:
        """Add the analysed tests of the chosen specimen to the table.

        A test already in the table is selected instead.
        """
        tests = [test for test in self._tests.get(self.specimen_combo.currentData(), [])
                 if not self._select_recorded(test)]
        if not tests:
            return
        choice = self._flow()
        uri = "" if choice is None else choice.material
        material = self._om.namespace_manager.extract_local_name(uri) if uri else ""
        names = {uri: label for cls in ("dyn:StrikerBar", "dyn:PulseShaper")
                 for label, uri in instance_items(self._om, cls)}

        def name(uri: str | None) -> str:
            if uri is None:
                return "None"
            return names.get(uri) or self._om.namespace_manager.extract_local_name(uri)

        def read(_worker) -> list[RecordedShot]:
            return [read_recorded_shot(self._om, test) for test in tests]

        def add(shots: list[RecordedShot]) -> None:
            for shot in shots:
                if self._select_recorded(shot.test):
                    continue                # loaded twice meanwhile
                self._count += 1
                labels = (material, name(shot.test.striker), name(shot.test.shaper),
                          self._size_label(shot))
                self._add_row(Plan(self._count, labels, shot,
                                   f"Measured, {_short(shot.test.test_id)}", uri),
                              keep_selection=True)

        self._runner.run("recorded", "Reading the recorded test ...", read, add)

    def _select_recorded(self, test: RecordedTest) -> bool:
        """Add the row of *test* to the selection; whether it has one."""
        for row in range(self.table.rowCount()):
            plan = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            if plan.recorded and plan.shot.test.test_id == test.test_id:
                self._select(row, keep_selection=True)
                return True
        return False

    def _size_label(self, shot: RecordedShot) -> str:
        height = self._units.show(shot.specimen.height, "unit:MilliM")
        diameter = self._units.show(
            2.0 * math.sqrt(shot.specimen.area / math.pi), "unit:MilliM")
        return f"{height:.3g} x {diameter:.3g}"

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------

    def _add_row(self, plan: Plan, keep_selection: bool = False) -> None:
        """Add *plan* to the table and select it.

        *keep_selection* adds it to the rows selected; otherwise it
        replaces them.
        """
        shot, show = plan.shot, self._units.show
        material, striker, shaper, size = plan.labels
        travel = shot.travel
        cells = (
            number_item(plan.number),
            QTableWidgetItem(material),
            number_item(show(shot.pressure, "unit:PSI"), 1),
            number_item(shot.velocity, 1),
            number_item(show(shot.incident_stress, "unit:MegaPA")),
            number_item(show(shot.applied_stress, "unit:MegaPA")),
            number_item(100.0 * shot.peak_strain, 1),
            number_item(-100.0 * math.expm1(-shot.peak_strain), 1),
            number_item(shot.peak_stress),
            number_item(shot.strain_rate),
            number_item(show(travel and travel.to_fall, "unit:MilliM"), 2),
            number_item(show(travel and travel.whole, "unit:MilliM"), 2),
            number_item(show(shot.trap_gap, "unit:MilliM"), 2),
            QTableWidgetItem(striker), QTableWidgetItem(shaper), QTableWidgetItem(size),
            QTableWidgetItem(plan.source),
            QTableWidgetItem(" ".join(shot.warnings)),
        )
        # The plan travels with its row: sorting moves rows, not a list.
        cells[0].setData(Qt.ItemDataRole.UserRole, plan)
        self.table.setSortingEnabled(False)
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, cell in enumerate(cells):
            self.table.setItem(row, column, cell)
        self.table.setSortingEnabled(True)
        self._select(cells[0].row(), keep_selection)
        self.table.scrollToItem(cells[0])

    def _select(self, row: int, keep_selection: bool) -> None:
        if keep_selection:
            self.table.selectionModel().select(
                self.table.model().index(row, 0),
                QItemSelectionModel.SelectionFlag.Select
                | QItemSelectionModel.SelectionFlag.Rows)
        else:
            self.table.selectRow(row)

    # ------------------------------------------------------------------
    # Table and plots
    # ------------------------------------------------------------------

    def selected_plans(self) -> list[Plan]:
        """Return the plans of the selected rows, by number."""
        rows = {index.row() for index in self.table.selectedIndexes()}
        plans = [self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows]
        return sorted(plans, key=lambda plan: plan.number)

    def _remove_selected(self) -> None:
        for row in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)
        self._draw()

    def _controlled_materials(self) -> list[str]:
        """Export-controlled materials of the selected rows."""
        plans = self.selected_plans()
        local_name = self._om.namespace_manager.extract_local_name
        return export_controlled_names(
            self._om, [plan.material for plan in plans],
            specimens=[local_name(p.shot.test.specimen) for p in plans if p.recorded])

    def _draw(self) -> None:
        """Plot the selected rows over each other."""
        plans = self.selected_plans()
        self.notes_label.setText("\n".join(
            f"#{p.number}: {' '.join(p.shot.warnings)}" for p in plans if p.shot.warnings))
        to_us = self._units.show(1.0, "unit:MicroSEC")
        to_mpa = self._units.show(1.0, "unit:MegaPA")
        curves, pulses, rates = [], [], []
        for plan in plans:
            shot, response = plan.shot, plan.shot.response
            style = {"color": shot_color(plan.number)}
            if plan.recorded:
                name = f"#{plan.number} {_short(shot.test.test_id)}, recorded"
                style.update(_RECORDED_STYLE)
                kind_of = " (recorded)"
                in_mpa = to_mpa * shot.bar_stress(1.0)
            else:
                name = f"#{plan.number} {plan.labels[0]}, {shot.velocity:.1f} m/s"
                kind_of = ""
                # Strain pulses to bar stress: the plateau is the incident stress.
                in_mpa = to_mpa * shot.incident_stress / float(np.max(response.incident))
            curves.append(TraceSpec(response.strain, response.stress, label=name, style=style))
            rates.append(TraceSpec(
                response.strain, response.strain_rate, label=name, style=style))
            for pulse, kind, line in (
                (response.incident, "incident", "-"),
                (response.reflected, "reflected", ":"),
                (response.transmitted, "transmitted", "--"),
            ):
                pulses.append(TraceSpec(
                    to_us * response.time, in_mpa * pulse,
                    label=f"#{plan.number} {kind}{kind_of}",
                    style={**style, "linestyle": line}))
        self.plots.draw(curves, pulses, rates)


def _short(test_id: str) -> str:
    """A test's name as the user knows it."""
    return test_id.removesuffix("_SHPBTest")
