"""The Shot Predictor activity: material bar, two pages, status line.

Role
----
:class:`ShotPredictorWidget` ties the parts together: the material and flow
stress above, "Plan a shot" and "Recorded tests" below, and one line that
says what is running or what went wrong.  It owns the launch history and the
task runner both pages share.

Ontology Terms
--------------
None directly; see the pages.

Related Modules
---------------
- :mod:`dynamat.gui.main_window` — opens it from the ribbon.
- :mod:`dynamat.mechanical.shpb.planning` — the planner it is a view of.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from dynamat.gui.widgets.base.tasks import TaskRunner
from dynamat.mechanical.shpb.planning import LaunchHistory, list_specimens

from .display import describe_error
from .material_bar import MaterialBar
from .plan_page import PlanPage
from .tests_page import TestsPage


class ShotPredictorWidget(QWidget):
    """Plan SHPB shots and compare recorded ones with their predictions.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loaded ontology and catalog.
    parent : QWidget or None, optional
        Qt parent.
    """

    def __init__(self, ontology_manager: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._om = ontology_manager
        self.runner = TaskRunner(self)
        history = LaunchHistory(ontology_manager)
        self._history = history
        self._seen = self._versions()

        self.material_bar = MaterialBar(ontology_manager, self.runner)
        flow = self.material_bar.choice
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.problem_label = QLabel()
        self.problem_label.setWordWrap(True)
        self.problem_label.setStyleSheet("color: #ff8a65;")
        self.problem_label.setVisible(False)

        # Connected before the pages exist: they start reading at once.
        self.runner.requested.connect(lambda: self._show_problem(""))
        self.runner.failed.connect(
            lambda error: self._show_problem(describe_error(self._om, error)))
        self.runner.busy.connect(self._on_busy)

        self.plan_page = PlanPage(ontology_manager, history, self.runner, flow)
        self.tests_page = TestsPage(ontology_manager, history, self.runner, flow)
        self.pages = QTabWidget()
        self.pages.addTab(self.plan_page, "Plan a shot")
        self.pages.addTab(self.tests_page, "Recorded tests")

        layout = QVBoxLayout(self)
        layout.addWidget(self.material_bar)
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.problem_label)
        layout.addWidget(self.status_label)

        self.plan_page.problem.connect(self._show_problem)
        self.tests_page.problem.connect(self._show_problem)
        self.material_bar.material_changed.connect(self._on_material)
        self.material_bar.flow_changed.connect(self.tests_page.drop_results)

    def _versions(self) -> tuple[int, int]:
        """Counters that move when the catalog or a record was saved."""
        return self._om.reload_count, self._om.disk_reload_count

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        """Catch up with what other tabs saved since this one was last shown."""
        super().showEvent(event)
        if self._versions() != self._seen:
            self._seen = self._versions()
            self.plan_page.reload()
            self.material_bar.reload()

    def _on_material(self, material: str) -> None:
        """Read the recorded specimens and tests of the new material."""
        self.plan_page.set_specimens([])
        self.tests_page.set_tests([])
        if not material:
            return

        def read(_worker) -> tuple[list, list]:
            specimens = list_specimens(self._om, material)
            return specimens, self._history.tests([s.uri for s in specimens])

        def show(found: tuple[list, list]) -> None:
            if material == self.material_bar.material:
                self.plan_page.set_specimens(*found)
                self.tests_page.set_tests(found[1])

        self.runner.run("records", "Reading the recorded tests ...", read, show)

    def _on_busy(self, message: str) -> None:
        self.status_label.setText(message)
        if hasattr(self, "tests_page"):
            self.tests_page.set_busy(bool(message))

    def _show_problem(self, text: str) -> None:
        self.problem_label.setText(text)
        self.problem_label.setVisible(bool(text))
