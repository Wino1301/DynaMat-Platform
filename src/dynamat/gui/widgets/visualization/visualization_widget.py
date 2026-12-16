"""
Top-level "Visualize" activity widget: browse saved experiments and plot them.

Role
----
The Visualize activity.  The user checks tests of the saved data tree in a
table (:class:`~.experiment_table.ExperimentTable`), any combination of data kinds
(**Raw**, **Processed**, **Simulation** — independent checkboxes, so processed
+ simulation overlay experiment vs sim), then selects an X column and one *or
more* Y columns; the plot redraws with ontology-resolved axis labels and
units.  One trace is drawn per (source, checked-Y) pair — so a raw file's
incident and transmitted pulses overlay against time, and a specimen's
experimental and simulated stress-strain curves overlay on one axis (the sim
drawn dashed).  A "Show uncertainty" toggle shades each experiment series'
relative standard uncertainty (read from the saved test TTL) as a
``y ± |y|·u`` ribbon.  The platform's existing plotting stack does the
rendering and the settings dialog, so this widget is mostly orchestration:
discovery, file load, the X/Y selectors, and a redraw callback.

Looking for tests and reading their files run on a worker thread
(:class:`~dynamat.gui.widgets.base.tasks.TaskRunner`).  Checking a test
reads only that test; what is loaded stays loaded while it is checked, and
a file that changed on disk is read again when the tab is next opened
(:meth:`VisualizationWidget.refresh`).

"Color by" colors the curves by a value that differs between the checked
tests (strain rate, striker velocity, material, ...; see
:mod:`dynamat.ontology.query.comparison_fields`) instead of one color per
curve.  The value belongs to the test, so its raw, processed and simulated
curves share a color, and several Y columns are told apart by line style.
One selected table row highlights that test's curves and dims the others.

The internal state is a ``list[PlotDataSource]`` (one per checked test x
checked kind x chosen sim run).  Simulation curves use the ontology's *base*
series-type column names (``true_stress``, not ``true_stress_1w``), so they
carry the same ``series_type`` URIs as the experiment columns; the redraw loop
resolves each selected column to a source's own column by name, falling back
to a shared series type, which is what lets an experiment ``true_stress_1w``
pick also draw a sim's ``true_stress``.  Selectors populate from the *union* of
columns across loaded sources and preserve the current X/Y choice across
reloads.

The "Aggregate..." action (enabled with 2+ sources, one X, one Y) pops the
settings dialog, groups the loaded sources by ``(material, experiment /
simulation)``, reduces each group with
:func:`dynamat.analysis.aggregate.aggregate_by_interp`, and renders one
median +/-1 sigma band per group via
:func:`dynamat.gui.widgets.plotting.plot_aggregate_band` — so an experiment
band and a simulation band are drawn side by side per material (each resolved
to its own columns, so the two schemas never mix).  Changing the checked
tests, the highlight or the axes reverts to the normal per-trace overlay.

Ontology Terms
--------------
- ``dyn:SeriesType`` — column metadata (label / unit / quantity kind) is
  resolved per column via :mod:`dynamat.gui.widgets.visualization.data_source`

Related Modules
---------------
- :mod:`dynamat.gui.widgets.visualization.data_source` — discovery + load
- :mod:`dynamat.gui.widgets.visualization.experiment_table` — the test selector
- :mod:`dynamat.gui.widgets.base.tasks` — the worker thread
- :mod:`dynamat.gui.widgets.plotting` — :func:`create_plot_widget` and the
  ontology-aware trace / settings API
- :mod:`dynamat.gui.main_window` — constructs this widget for the
  ``visualize`` activity and refreshes it each time the tab is opened
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ....analysis import aggregate_by_interp, gating_mask
from ....config import config
from ....ontology.payload_checksum import DIFFERS, shorten_names
from ....ontology.query.comparison_fields import differing_fields
from ....ontology.query.export_control import export_controlled_names
from ..base.tasks import TaskRunner, TaskWorker
# NOTE: ``create_plot_widget`` / ``plot_aggregate_band`` are imported at
# their call sites, not here.  ``main_window`` imports this widget at
# module level, so a top-level ``from ..plotting import ...`` forces the
# plotting package to resolve those symbols during startup — dragging in
# pandas (via ``aggregate_band`` → ``dynamat.analysis``) and matplotlib
# before the window can paint.  See the lazy-import contract in
# ``dynamat/gui/widgets/plotting/__init__.py``.
from . import data_source as ds
from .aggregate_dialog import AggregateConfig, AggregateSettingsDialog
from .experiment_table import ExperimentTable

if TYPE_CHECKING:
    from ...main_window import MainWindow
    from ....ontology import OntologyManager

logger = logging.getLogger(__name__)

# Preferred default X column per source kind, first match wins.
_DEFAULT_X = {
    "raw": ("time",),
    "processed": ("strain_1w", "true_strain_1w", "strain_3w", "time_windowed"),
    "simulation": ("true_strain", "strain"),
}
# Preferred default Y columns per source kind.  For "raw" every listed
# column present is checked (so both pulses overlay out of the box); for
# "processed" only the first present column is checked.
_DEFAULT_Y = {
    "raw": ("incident", "transmitted"),
    "processed": ("stress_1w", "true_stress_1w", "stress_3w"),
    "simulation": ("true_stress", "stress"),
}
# Kinds whose defaults should all be checked rather than just the first.
_CHECK_ALL_DEFAULTS = {"raw"}
# Which kind's defaults to apply when several are loaded at once: the most
# "derived" present wins, so an experiment+sim overlay opens on stress-strain.
_KIND_PRIORITY = ("processed", "simulation", "raw")
# Series-type local-name fragments whose canonical wave variant the cross-kind
# fallback prefers when a source offers both (matches the platform's standard
# SHPB pairing: 1-wave stress vs 3-wave strain).
_CANONICAL_WAVE = {"Stress": "1-wave", "Strain": "3-wave"}

# Per-material colour cycle for aggregate bands (one colour per group).
_AGG_COLORS = (
    "tab:blue", "tab:red", "tab:green", "tab:olive", "tab:purple",
    "tab:orange", "tab:brown", "tab:cyan", "tab:pink", "tab:gray",
)
# Line styles of the Y columns while color stands for a value; the dashed
# one is the simulations'.
_COLUMN_STYLES = ("-", ":", "-.")
# Most curves the plot's own legend lists: with more it hides them, their
# colors no longer say which is which, and placing it takes most of the time
# of a redraw.  The table's highlight tells the curves apart then.
_MAX_LEGEND_CURVES = 8
# Curves of the highlighted test, and of the others beside it, as on the
# calibration wizard's Dataset page.
_HIGHLIGHT_STYLE = {"linewidth": 2.5, "alpha": 1.0}
_DIMMED_STYLE = {"linewidth": 0.8, "alpha": 0.2}

_NOTHING_CHECKED = "Check one or more tests to plot them."


class VisualizationWidget(QWidget):
    """
    Browse-and-plot activity for saved experiment data.

    See the module docstring for the overall flow.  Construction starts
    looking for tests; checking one loads the files of the checked kinds and
    draws default axes.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Shared manager, forwarded to the plot factory and column-metadata
        resolution.
    main_window : MainWindow, optional
        Back-reference (unused in v1; kept for parity with sibling
        activities and future status/logging hooks).
    parent : QWidget, optional
    """

    def __init__(
        self,
        ontology_manager: OntologyManager,
        main_window: "MainWindow | None" = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.ontology_manager = ontology_manager
        self.qudt_manager = ontology_manager.qudt_manager
        self.main_window = main_window

        # What is drawn: one entry per (checked test x checked kind x sim
        # run), or one opened file.
        self._sources: list[ds.PlotDataSource] = []
        # What the checked tests and kinds ask for, in table order, and what
        # of it is loaded (``None``: unreadable).  The worker thread reads
        # both, so ``_wanted`` is replaced, never changed.
        self._wanted: dict[ds.SourceRequest, None] = {}
        self._loaded: dict[ds.SourceRequest, ds.PlotDataSource | None] = {}
        # Shown above the plot when nothing is being read.
        self._idle_text = ""
        # Sources drawn highlighted; empty when none is.
        self._lit: list[ds.PlotDataSource] = []
        # column name -> series_type URI, unioned across loaded sources; drives
        # the cross-kind fallback that lets an experiment column and a sim
        # column of the same series type overlay.
        self._series_type_by_column: dict[str, str] = {}
        # column name -> the loaded source that owns it (for selector labels).
        self._column_owner: dict[str, ds.PlotDataSource] = {}

        self._build_ui()
        self.runner = TaskRunner(self)
        self.runner.busy.connect(self._on_busy)
        self.runner.failed.connect(self._on_task_failed)
        self._show_placeholder("Looking for tests…")
        self.refresh()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        splitter.addWidget(self._build_source_panel())
        splitter.addWidget(self._build_plot_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([440, 900])

    def _build_source_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        self.table = ExperimentTable()
        self.table.checkedChanged.connect(self._on_checked_changed)
        self.table.highlightChanged.connect(self._on_highlight_changed)
        layout.addWidget(self.table, stretch=3)

        # Data kinds are independent checkboxes (not radios), so processed +
        # simulation can be checked together to overlay experiment vs sim.
        kind_box = QGroupBox("Data (check any; combine to overlay)")
        kind_layout = QHBoxLayout(kind_box)
        self.raw_check = QCheckBox("Raw")
        self.processed_check = QCheckBox("Processed")
        self.simulation_check = QCheckBox("Simulation")
        self.processed_check.setChecked(True)
        for chk in (self.raw_check, self.processed_check, self.simulation_check):
            chk.toggled.connect(self._on_kind_changed)
            kind_layout.addWidget(chk)
        layout.addWidget(kind_box)

        # Per-run picker, shown only when Simulation is active.  Latest run is
        # checked by default; earlier runs can be added to compare.
        self.runs_box = QGroupBox("Sim runs")
        runs_layout = QVBoxLayout(self.runs_box)
        self.runs_list = QListWidget()
        self.runs_list.setMaximumHeight(90)
        self.runs_list.itemChanged.connect(self._on_runs_changed)
        runs_layout.addWidget(self.runs_list)
        self.runs_box.setVisible(False)
        layout.addWidget(self.runs_box)

        layout.addWidget(QLabel("X axis"))
        self.x_combo = QComboBox()
        self.x_combo.currentIndexChanged.connect(self._redraw)
        layout.addWidget(self.x_combo)

        layout.addWidget(QLabel("Y axis (check one or more)"))
        self.y_list = QListWidget()
        self.y_list.itemChanged.connect(self._on_y_item_changed)
        layout.addWidget(self.y_list, stretch=1)

        # Deferred — see the module-header note on the plotting import.
        from ..plotting import ColorByCombo

        layout.addWidget(QLabel("Color by"))
        self.color_combo = ColorByCombo(plain="One color per curve")
        self.color_combo.fieldChanged.connect(self._redraw)
        layout.addWidget(self.color_combo)

        self.uncertainty_check = QCheckBox("Show uncertainty (±)")
        self.uncertainty_check.setToolTip(
            "Shade each series' relative standard uncertainty (from the saved "
            "test TTL) as a y ± |y|·u ribbon.  No ribbon for raw signals or "
            "simulation curves, which carry no series uncertainty."
        )
        self.uncertainty_check.toggled.connect(self._redraw)
        layout.addWidget(self.uncertainty_check)

        self.open_file_btn = QPushButton("Open File…")
        self.open_file_btn.setToolTip(
            "Load an arbitrary CSV / parquet file outside the specimen tree"
        )
        self.open_file_btn.clicked.connect(self._on_open_file)
        layout.addWidget(self.open_file_btn)

        return panel

    def _build_plot_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # Actions row (axis selectors live in the left source panel).
        controls = QHBoxLayout()
        self.aggregate_btn = QPushButton("Aggregate…")
        self.aggregate_btn.setToolTip(
            "Median ±1σ band per material over 2+ checked tests "
            "(one X, one Y)"
        )
        self.aggregate_btn.setEnabled(False)
        self.aggregate_btn.clicked.connect(self._on_aggregate)
        controls.addWidget(self.aggregate_btn)
        self.load_label = QLabel()
        controls.addWidget(self.load_label)
        controls.addStretch(1)
        self.settings_btn = QPushButton("Plot Settings…")
        self.settings_btn.clicked.connect(self._on_settings)
        self.save_btn = QPushButton("Save Image…")
        self.save_btn.clicked.connect(self._on_save_image)
        self.export_btn = QPushButton("Export Data…")
        self.export_btn.setToolTip("Write the plotted curves to a CSV file")
        controls.addWidget(self.settings_btn)
        controls.addWidget(self.save_btn)
        controls.addWidget(self.export_btn)
        layout.addLayout(controls)

        # Shown only when a plotted file is not the one its record describes.
        self.file_notice = QLabel()
        self.file_notice.setWordWrap(True)
        self.file_notice.hide()
        layout.addWidget(self.file_notice)

        # Deferred — see the module-header note on the plotting import.
        from ..plotting import ColorByLegend, create_plot_widget

        self.plot = create_plot_widget(self.ontology_manager, self.qudt_manager)
        self.plot.controlled_materials = self._controlled_materials
        if hasattr(self.plot, "open_export_dialog"):
            self.export_btn.clicked.connect(self.plot.open_export_dialog)
        else:
            self.export_btn.setEnabled(False)       # plotly has no data export
        layout.addWidget(self.plot, stretch=1)
        self.color_legend = ColorByLegend(parent=panel)
        layout.addWidget(self.color_legend)

        return panel

    # --------------------------------------------------------------- tests
    def refresh(self) -> None:
        """Look for tests again; checked ones whose files changed are read again."""
        self.runner.run(
            "scan", "Looking for tests…", lambda _worker: ds.discover_tests(),
            self._on_tests_found)

    def _on_tests_found(self, tests: list[ds.TestFiles]) -> None:
        checked = self.table.checked_tests()
        self.table.set_tests(tests)
        if checked:
            if self.table.checked_tests() != checked:
                self._on_checked_changed()
        elif not self._sources:             # an opened file stays in view
            self._show_placeholder(
                _NOTHING_CHECKED if tests else "No saved experiments found in the data tree.")

    def _selected_kinds(self) -> list[str]:
        """The checked-and-enabled data kinds, in display order."""
        pairs = (
            ("raw", self.raw_check),
            ("processed", self.processed_check),
            ("simulation", self.simulation_check),
        )
        return [k for k, chk in pairs if chk.isChecked() and chk.isEnabled()]

    def _on_checked_changed(self) -> None:
        tests = self.table.checked_tests()
        if not tests:
            self._load_checked()
            return
        # Enable only the kinds at least one checked test provides.
        avail = {
            "raw": any(t.has_raw for t in tests),
            "processed": any(t.has_processed for t in tests),
            "simulation": any(t.has_sim for t in tests),
        }
        checks = {
            "raw": self.raw_check,
            "processed": self.processed_check,
            "simulation": self.simulation_check,
        }
        for kind, chk in checks.items():
            chk.setEnabled(avail[kind])
        # If no checked kind is available but another is, fall back so the
        # user always sees data on checking a test.
        if not self._selected_kinds():
            for kind in _KIND_PRIORITY:
                if avail[kind]:
                    checks[kind].blockSignals(True)
                    checks[kind].setChecked(True)
                    checks[kind].blockSignals(False)
                    break
        self._populate_runs(tests)
        self._load_checked()

    def _on_kind_changed(self, _checked: bool) -> None:
        self.runs_box.setVisible(self.simulation_check.isChecked())
        self._load_checked()

    def _on_runs_changed(self, _item: QListWidgetItem) -> None:
        self._load_checked()

    def _populate_runs(self, tests: list[ds.TestFiles]) -> None:
        """Fill the sim-run picker with the run tags across *tests* (latest on)."""
        prev = self._selected_runs()
        tags = sorted({self._run_tag(t.specimen_id, c) for t in tests for c in t.sim_csvs})
        self.runs_list.blockSignals(True)
        self.runs_list.clear()
        for tag in tags:
            item = QListWidgetItem(tag)
            item.setData(Qt.ItemDataRole.UserRole, tag)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            # Preserve prior choice; otherwise default to the latest run only.
            want = tag in prev if prev else (tag == tags[-1])
            item.setCheckState(
                Qt.CheckState.Checked if want else Qt.CheckState.Unchecked
            )
            self.runs_list.addItem(item)
        self.runs_list.blockSignals(False)
        self.runs_box.setVisible(self.simulation_check.isChecked() and bool(tags))

    def _selected_runs(self) -> set[str]:
        return {
            self.runs_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.runs_list.count())
            if self.runs_list.item(i).checkState() == Qt.CheckState.Checked
        }

    @staticmethod
    def _run_tag(specimen_id: str, sim_csv: Any) -> str:
        """``SimRun_NNN`` tag from a sim CSV path (its run folder name)."""
        return sim_csv.parents[1].name.removeprefix(f"{specimen_id}_")

    # ------------------------------------------------------------- loading
    def _requests(self) -> list[ds.SourceRequest]:
        """Every (checked test x checked kind x chosen sim run) there is a file for."""
        kinds = self._selected_kinds()
        wanted_runs = self._selected_runs()
        requests = []
        for test in self.table.checked_tests():
            if "raw" in kinds and test.has_raw:
                requests.append(ds.SourceRequest(test, "raw"))
            if "processed" in kinds and test.has_processed:
                requests.append(ds.SourceRequest(test, "processed"))
            if "simulation" in kinds:
                requests += [
                    ds.SourceRequest(test, "simulation", csv) for csv in test.sim_csvs
                    if not wanted_runs or self._run_tag(test.specimen_id, csv) in wanted_runs
                ]
        return requests

    def _load_checked(self) -> None:
        """Read what is missing for the checked tests, drop what is not, draw.

        A source that is no longer wanted leaves the plot at once; new ones
        appear together when the last of them is read.
        """
        self._wanted = dict.fromkeys(self._requests())
        self._idle_text = ""
        dropped = [request for request in self._loaded if request not in self._wanted]
        self._loaded = {
            request: source for request, source in self._loaded.items()
            if request in self._wanted
        }
        complete = len(self._loaded) == len(self._wanted)
        if complete or dropped:
            self._show_loaded()
        if complete:
            self.load_label.setText("")
        else:
            self.runner.run(
                "load", self._progress_text(), self._read_missing,
                self._on_load_finished, self._on_source_read)

    def _read_missing(self, worker: TaskWorker) -> None:
        """Worker thread: read the wanted files that are not loaded yet.

        Asks again before each file, so that unchecking a test stops its load.
        """
        values = {
            request.test: source.values
            for request, source in list(self._loaded.items()) if source is not None
        }
        for request in self._wanted:
            if worker.isInterruptionRequested():
                return
            if request in self._loaded or request not in self._wanted:
                continue
            try:
                source = ds.load_request(request, self.ontology_manager)
            except (ValueError, OSError) as exc:
                logger.error(
                    "Failed to load %s (%s): %s", request.test.test_id, request.kind, exc)
                worker.progress.emit((request, None))
                continue
            if request.test not in values:
                values[request.test] = ds.test_values(request.test, self.ontology_manager)
            source.values = values[request.test]
            worker.progress.emit((request, source))

    def _on_source_read(
        self, result: tuple[ds.SourceRequest, ds.PlotDataSource | None],
    ) -> None:
        request, source = result
        if request in self._wanted:
            self._loaded[request] = source
            self.load_label.setText(self._progress_text())

    def _on_load_finished(self, _result: None) -> None:
        """Draw, unless more was checked meanwhile and a further read is due."""
        if not self._wanted or len(self._loaded) < len(self._wanted):
            return
        failed = sum(source is None for source in self._loaded.values())
        if failed:
            self._idle_text = f"{failed} of {len(self._wanted)} files could not be read (see the log)"
        self._show_loaded()

    def _progress_text(self) -> str:
        return f"Loading {len(self._loaded)} of {len(self._wanted)} files…"

    def _on_busy(self, message: str) -> None:
        self.load_label.setText(message or self._idle_text)

    def _on_task_failed(self, exc: Exception) -> None:
        logger.error("Reading the saved tests failed", exc_info=exc)
        self._idle_text = f"Reading the tests failed: {exc}"
        if len(self._loaded) < len(self._wanted):
            self._show_loaded()             # what was read before it

    def _show_loaded(self) -> None:
        """Draw the loaded sources of the checked tests."""
        sources = [source for request in self._wanted
                   if (source := self._loaded.get(request)) is not None]
        if sources:
            self._show_sources(sources)
            return
        self._sources = []
        if not self.table.checked_tests():
            self._show_placeholder(_NOTHING_CHECKED)
        elif not self._selected_kinds():
            self._show_placeholder("Check a data kind to plot the checked tests.")
        else:
            self._show_placeholder("No data of the chosen kind(s) for the checked tests.")

    def _show_sources(self, sources: list[ds.PlotDataSource]) -> None:
        """Make *sources* the loaded ones and draw them."""
        # Deferred — see the module-header note on the plotting import.
        from ..plotting.color_by import CATEGORY_COLORS

        self._sources = sources
        self._show_file_notice(sources)
        self._index_series(sources)
        self._populate_selectors(self._union_columns(sources))
        self.color_combo.set_fields(differing_fields(
            self.ontology_manager, [source.values for source in sources],
            max_categories=len(CATEGORY_COLORS)))
        self._redraw()

    def _show_file_notice(self, sources: list[ds.PlotDataSource]) -> None:
        """Say in one line which files changed after their record was written."""
        changed = [source.path.name for source in sources if source.file_status == DIFFERS]
        self.file_notice.setVisible(bool(changed))
        if changed:
            self.file_notice.setText(
                f"{len(changed)} of {len(sources)} files changed after their record was written: "
                f"{shorten_names(changed)}")

    def _index_series(self, sources: list[ds.PlotDataSource]) -> None:
        """Rebuild the column -> series-type and column -> owner indexes."""
        self._series_type_by_column = {}
        self._column_owner = {}
        for src in sources:
            for col in src.columns:
                self._column_owner.setdefault(col, src)
                st = src.column_meta.get(col, {}).get("series_type")
                if st and col not in self._series_type_by_column:
                    self._series_type_by_column[col] = st

    @staticmethod
    def _union_columns(sources: list[ds.PlotDataSource]) -> list[str]:
        """Every column across sources, first-source order then newcomers."""
        ordered: list[str] = []
        seen: set[str] = set()
        for src in sources:
            for col in src.columns:
                if col not in seen:
                    seen.add(col)
                    ordered.append(col)
        return ordered

    def _on_open_file(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open data file",
            "",
            "Data files (*.csv *.parquet);;All files (*)",
        )
        if not path_str:
            return
        from pathlib import Path

        path = Path(path_str)
        kind = "raw" if path.suffix == ".csv" and "_raw" in path.stem else "processed"
        synthetic = ds.TestFiles(
            specimen_id=path.stem,
            test_id=path.stem,
            raw_csv=path if path.suffix == ".csv" else None,
            processed_csv=path if path.suffix == ".csv" else None,
            processed_parquet=path if path.suffix == ".parquet" else None,
        )
        try:
            source = ds.load_source(synthetic, kind, self.ontology_manager)
        except (ValueError, OSError) as exc:
            logger.error("Failed to open %s: %s", path, exc)
            self._show_placeholder(f"Could not load file:\n{exc}")
            return
        self.table.uncheck_all()
        self._wanted, self._loaded = {}, {}
        self._show_sources([source])

    # ----------------------------------------------------- axis selectors
    def _unit_symbol(self, unit_uri: str | None) -> str | None:
        """QUDT unit symbol for *unit_uri*, or None when absent/unitless."""
        if not unit_uri or unit_uri.rstrip("/").upper().endswith("UNITLESS"):
            return None
        try:
            unit = self.qudt_manager.get_unit_by_uri(unit_uri)
            return getattr(unit, "symbol", None) or None
        except Exception:  # noqa: BLE001 - label decoration is best-effort
            logger.debug("Unit symbol lookup failed for %s", unit_uri)
            return None

    def _column_label(self, source: ds.PlotDataSource, column: str) -> str:
        """Human combo/list label for *column*: legend name + unit symbol when known."""
        meta = source.column_meta.get(column)
        if not meta:
            return column.replace("_", " ").title()
        text = meta.get("legend_name", column)
        symbol = self._unit_symbol(meta.get("unit"))
        return f"{text} [{symbol}]" if symbol else text

    def _dominant_kind(self) -> str:
        """The kind whose defaults apply when several are loaded together."""
        kinds = {src.kind for src in self._sources}
        for kind in _KIND_PRIORITY:
            if kind in kinds:
                return kind
        return next(iter(kinds), "processed")

    def _label_for(self, column: str) -> str:
        """Selector label for *column*, using whichever source owns it."""
        owner = self._column_owner.get(column)
        return self._column_label(owner, column) if owner else column

    def _populate_selectors(self, columns: list[str]) -> None:
        """
        Fill the X combo and checkable Y list over *columns*.

        *columns* is the union across all loaded sources (kinds can differ, so
        experiment and simulation columns coexist); each label comes from the
        source that owns the column.  Prior X and Y selections are preserved
        across reloads; a fresh load with no prior selection applies the
        dominant kind's defaults.
        """
        kind = self._dominant_kind()
        prev_x = self.x_combo.currentData()
        prev_y = set(self._selected_y_columns())

        self.x_combo.blockSignals(True)
        self.x_combo.clear()
        for column in columns:
            self.x_combo.addItem(self._label_for(column), column)
        if prev_x in columns:
            self.x_combo.setCurrentIndex(self.x_combo.findData(prev_x))
        else:
            self._select_default_x(kind, columns)
        self.x_combo.blockSignals(False)

        keep_y = prev_y & set(columns)
        self.y_list.blockSignals(True)
        self.y_list.clear()
        defaults = _DEFAULT_Y.get(kind, ())
        check_all = kind in _CHECK_ALL_DEFAULTS
        checked_any = False
        for column in columns:
            item = QListWidgetItem(self._label_for(column))
            item.setData(Qt.ItemDataRole.UserRole, column)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            if keep_y:
                want = column in keep_y
            else:
                want = column in defaults and (check_all or not checked_any)
            item.setCheckState(
                Qt.CheckState.Checked if want else Qt.CheckState.Unchecked
            )
            checked_any = checked_any or want
            self.y_list.addItem(item)
        self.y_list.blockSignals(False)

    def _select_default_x(self, kind: str, columns: list[str]) -> None:
        for candidate in _DEFAULT_X.get(kind, ()):
            if candidate in columns:
                self.x_combo.setCurrentIndex(self.x_combo.findData(candidate))
                return
        # No preferred column present — leave on the first entry.

    def _selected_y_columns(self) -> list[str]:
        return [
            self.y_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.y_list.count())
            if self.y_list.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _on_y_item_changed(self, _item: QListWidgetItem) -> None:
        self._redraw()

    # ------------------------------------------------------------- drawing
    def _redraw(self, *_args: Any) -> None:
        self._refresh_aggregate_button()
        if not self._sources:
            return
        x_sel = self.x_combo.currentData()
        y_sels = self._selected_y_columns()
        if not x_sel or not y_sels:
            return

        # Deferred — see the module-header note on the plotting import.
        from ..plotting import field_colors

        field = self.color_combo.field()
        self.color_legend.show_field(field)
        value_colors = field_colors(field) if field else None
        self._lit = self._highlighted_sources()
        multi_source = len(self._sources) > 1
        show_unc = self.uncertainty_check.isChecked()
        trace_count = 0
        color_idx = 0
        self.plot.clear()
        for i, source in enumerate(self._sources):
            # Resolve the selected columns to this source's own columns — by
            # name when present, else by shared series type (so a sim source
            # contributes true_stress for an experiment's true_stress_1w pick).
            x_col = self._column_for(source, x_sel)
            if x_col is None:
                continue
            x_meta = source.column_meta.get(x_col, {})
            for column_idx, y_sel in enumerate(y_sels):
                y_col = self._column_for(source, y_sel)
                if y_col is None:
                    continue
                y_meta = source.column_meta.get(y_col, {})
                label = self._trace_label(source, y_col, multi_source)
                dimmed = bool(self._lit) and source not in self._lit
                emphasis = (
                    {} if not self._lit else _DIMMED_STYLE if dimmed else _HIGHLIGHT_STYLE)
                style = "--" if source.kind == "simulation" else "-"
                if field:
                    color = value_colors[i]
                    label = field.tag(label, i)
                    if style == "-":
                        style = _COLUMN_STYLES[column_idx % len(_COLUMN_STYLES)]
                else:
                    # An explicit color only when shading uncertainty, so the
                    # ribbon matches its trace; else the backend cycles.
                    color = _AGG_COLORS[color_idx % len(_AGG_COLORS)] if show_unc else None
                    color_idx += 1
                self.plot.add_ontology_trace(
                    source.dataframe[x_col].to_numpy(),
                    source.dataframe[y_col].to_numpy(),
                    x_series_type_uri=x_meta.get("series_type"),
                    y_series_type_uri=y_meta.get("series_type"),
                    x_unit_uri=x_meta.get("unit"),
                    y_unit_uri=y_meta.get("unit"),
                    analysis_method=y_meta.get("analysis_method"),
                    linestyle=style,
                    color=color,
                    label=label,
                    **emphasis,
                )
                if show_unc and not dimmed:
                    self._draw_uncertainty_band(source, x_col, y_col, color)
                trace_count += 1

        self._apply_axis_labels(x_sel, y_sels)
        self.plot.enable_legend(1 < trace_count <= _MAX_LEGEND_CURVES)
        self.plot.refresh()

    def _highlighted_sources(self) -> list[ds.PlotDataSource]:
        """The drawn sources of the test whose row is selected."""
        test = self.table.highlighted_test()
        if test is None:
            return []
        # A simulation carries its run's name; it belongs to the specimen.
        return [
            source for source in self._sources
            if source.specimen_id == test.specimen_id
            and (source.kind == "simulation" or source.test_id == test.test_id)
        ]

    def _on_highlight_changed(self) -> None:
        if self._highlighted_sources() != self._lit:
            self._redraw()

    def _draw_uncertainty_band(
        self, source: ds.PlotDataSource, x_col: str, y_col: str, color: str | None
    ) -> None:
        """Shade *y_col*'s relative-uncertainty ribbon ``y ± |y|·u`` for *source*.

        No-op when the series carries no uncertainty (raw / windowed / sim).
        """
        u = source.uncertainty_of(y_col)
        if not u:
            return
        x = source.dataframe[x_col].to_numpy()
        y = source.dataframe[y_col]
        spread = y.abs() * u
        self.plot.fill_between(
            x, (y - spread).to_numpy(), (y + spread).to_numpy(),
            color=color, alpha=0.2,
        )

    def _column_for(self, source: ds.PlotDataSource, selected: str) -> str | None:
        """This source's column for the selected one: exact name, else same series type."""
        if selected in source.dataframe.columns:
            return selected
        series_type = self._series_type_by_column.get(selected)
        if not series_type:
            return None
        candidates = [
            c for c in source.columns
            if source.column_meta.get(c, {}).get("series_type") == series_type
        ]
        if not candidates:
            return None
        return self._canonical_pick(series_type, candidates, source)

    @staticmethod
    def _canonical_pick(
        series_type: str, candidates: list[str], source: ds.PlotDataSource
    ) -> str:
        """Pick one of several same-series-type columns by canonical wave preference."""
        if len(candidates) == 1:
            return candidates[0]
        by_method = {
            source.column_meta.get(c, {}).get("analysis_method"): c for c in candidates
        }
        preferred = [
            wave for frag, wave in _CANONICAL_WAVE.items() if frag in (series_type or "")
        ]
        for method in [*preferred, None, "1-wave", "3-wave"]:
            if method in by_method:
                return by_method[method]
        return candidates[0]

    def _trace_label(
        self, source: ds.PlotDataSource, y_col: str, multi_source: bool
    ) -> str:
        """Legend label for one trace: column name, source-qualified when needed."""
        meta = source.column_meta.get(y_col)
        base = meta.get("legend_name", y_col) if meta else y_col.replace("_", " ").title()
        return f"{source.label} — {base}" if multi_source else base

    def _apply_axis_labels(self, x_col: str, y_cols: list[str]) -> None:
        """
        Set axis labels deterministically.

        ``add_ontology_trace`` sets the Y label from each trace's series type,
        so with several Y columns the last one wins.  That is only correct
        when every selected Y column maps to the *same* series type.  The
        rules, in order:

        * one Y column, ontology-resolved -> keep the auto label (e.g.
          ``"Stress (MPa)"``);
        * all selected Y share one series type -> keep the auto label (every
          trace set the same string anyway);
        * otherwise, if they share a single unit -> label the axis with that
          unit symbol (``"(V)"``) and let the legend name each series;
        * mixed units, or any column the ontology does not recognise ->
          neutral ``"Value"``.

        X always reflects its own column.
        """
        x_owner = self._column_owner.get(x_col)
        if not x_owner or x_col not in x_owner.column_meta:
            self.plot.set_xlabel(self.x_combo.currentText())

        metas = [
            (self._column_owner.get(c).column_meta.get(c)
             if self._column_owner.get(c) else None)
            for c in y_cols
        ]
        if any(m is None for m in metas):
            self.plot.set_ylabel("Value")
            return
        series_types = {m.get("series_type") for m in metas}
        if len(series_types) == 1:
            return  # auto label is already correct for every trace
        units = {m.get("unit") for m in metas}
        if len(units) == 1:
            symbol = self._unit_symbol(next(iter(units)))
            self.plot.set_ylabel(f"({symbol})" if symbol else "Value")
        else:
            self.plot.set_ylabel("Value")

    def _on_settings(self) -> None:
        self.plot.open_settings_dialog()

    def _on_save_image(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save plot image", "", "PNG image (*.png);;PDF (*.pdf)"
        )
        if path_str:
            self.plot.save_figure(path_str)

    def _controlled_materials(self) -> list[str]:
        """Export-controlled materials among the loaded sources.

        A file opened from the restricted tree whose name gives no specimen
        is named itself.
        """
        names = export_controlled_names(
            self.ontology_manager, specimens=[s.specimen_id for s in self._sources])
        restricted = config.RESTRICTED_DATA_DIR.resolve()
        return names or sorted({
            source.path.name for source in self._sources
            if source.path.resolve().is_relative_to(restricted)
        })

    def _show_placeholder(self, message: str) -> None:
        """Clear the plot and show *message* as the axis title.

        The axis selectors keep their choice for the next tests checked.
        """
        self.file_notice.hide()
        self._lit = []
        self.color_combo.set_fields([])
        self.color_legend.show_field(None)
        self.plot.clear()
        self.plot.set_title(message)
        self.plot.refresh()
        self._refresh_aggregate_button()

    # ----------------------------------------------------------- aggregate
    def _refresh_aggregate_button(self) -> None:
        """Enable Aggregate only with 2+ sources, an X, and exactly one Y."""
        ok = (
            len(self._sources) >= 2
            and bool(self.x_combo.currentData())
            and len(self._selected_y_columns()) == 1
        )
        self.aggregate_btn.setEnabled(ok)

    def _default_aggregate_config(self) -> AggregateConfig:
        """
        Seed the dialog with the standard defaults.

        The grid bound is intentionally *not* derived from the data: the
        1-wave strain integral saturates and then sits at its maximum for the
        rest of the recording (the unloading drift), so the column's max — or
        any high percentile — reflects that plateau, not the useful loading
        range.  Each test's response end (``dyn:hasResponseEndIndex``) cuts
        that tail where the source is read; a test without one keeps it.  We
        open at the conventional ``[0, 0.8]`` and let the user set the bound
        there.
        """
        return AggregateConfig()

    @staticmethod
    def _aggregate_groups(
        sources: list[ds.PlotDataSource],
    ) -> list[tuple[str, str, list[ds.PlotDataSource]]]:
        """Group sources by ``(material, experiment|simulation)``, first-seen order.

        Experiment (raw / processed) and simulation curves form *separate*
        groups so each reduces to its own band — and so a group never mixes
        sources with different column schemas (which is what crashed the
        aggregate when a sim curve was grouped with its experiment).
        """
        groups: dict[tuple[str, str], list[ds.PlotDataSource]] = {}
        order: list[tuple[str, str]] = []
        for source in sources:
            kind_group = "simulation" if source.kind == "simulation" else "experiment"
            key = (source.material, kind_group)
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(source)
        return [(material, kind, groups[(material, kind)]) for material, kind in order]

    def _on_aggregate(self) -> None:
        x_col = self.x_combo.currentData()
        y_cols = self._selected_y_columns()
        if len(self._sources) < 2 or not x_col or len(y_cols) != 1:
            return  # guarded by button enablement, re-checked here
        y_col = y_cols[0]

        dialog = AggregateSettingsDialog(self._default_aggregate_config(), parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._render_aggregate(x_col, y_col, dialog.config())

    def _render_aggregate(self, x_sel: str, y_sel: str, cfg: AggregateConfig) -> None:
        """Draw one band per (material, experiment/simulation) group.

        The selected columns are resolved to each group's *own* columns (an
        experiment group keeps ``true_stress_1w``; a simulation group resolves
        to ``true_stress`` via the shared series type), so experiment and sim
        curves aggregate independently on the shared strain axis.
        """
        # Deferred — see the module-header note on the plotting import.
        from ..plotting import plot_aggregate_band

        grid = cfg.make_grid()
        self.plot.clear()
        self.color_legend.show_field(None)      # a band stands for a material
        drawn = 0
        color_idx = 0
        for material, kind_group, srcs in self._aggregate_groups(self._sources):
            gx = self._column_for(srcs[0], x_sel)
            gy = self._column_for(srcs[0], y_sel)
            if gx is None or gy is None:
                logger.info(
                    "Aggregate: %s %s lacks the selected quantity; skipped",
                    material, kind_group,
                )
                continue
            color = _AGG_COLORS[color_idx % len(_AGG_COLORS)]
            color_idx += 1
            runs = [s.dataframe for s in srcs]
            if cfg.show_runs:
                for df in runs:
                    if gx in df.columns and gy in df.columns:
                        self.plot.add_trace(
                            df[gx].to_numpy(), df[gy].to_numpy(),
                            color=color, linewidth=0.6, alpha=0.25,
                        )
            result = aggregate_by_interp(
                runs, grid, x_col=gx, y_col=gy,
                statistic=cfg.statistic, smoothing=cfg.smoothing,
                std_smoothing=cfg.std_smoothing, ddof=cfg.ddof,
                trim=cfg.trim,
            )
            mask = gating_mask(result, cfg.min_runs(len(runs)))
            tag = "sim" if kind_group == "simulation" else "exp"
            drawn += plot_aggregate_band(
                self.plot, result, mask, color=color,
                label=f"{material} {tag} (n={len(runs)})",
                show_band=cfg.show_band, show_extrapolated=cfg.show_extrapolated,
                band_alpha=0.15 if kind_group == "simulation" else 0.25,
            )

        self._set_aggregate_axis_labels(x_sel, y_sel)
        self.plot.enable_legend(drawn > 0)
        self.plot.enable_grid(True)
        self.plot.refresh()

    def _meta_of(self, column: str) -> dict[str, Any] | None:
        """Series metadata for *column* from whichever loaded source owns it."""
        owner = self._column_owner.get(column)
        return owner.column_meta.get(column) if owner else None

    def _set_aggregate_axis_labels(self, x_col: str, y_col: str) -> None:
        """Label both axes from the ontology (bands carry no per-trace label)."""
        self.plot.set_xlabel(self._axis_label(x_col, self._meta_of(x_col)))
        self.plot.set_ylabel(self._axis_label(y_col, self._meta_of(y_col)))

    def _axis_label(self, column: str, col_meta: dict[str, Any] | None) -> str:
        """Ontology axis label for a column, falling back to a titled name."""
        if col_meta and col_meta.get("series_type"):
            uri = col_meta["series_type"]
            unit = col_meta.get("unit")
            try:
                if unit:
                    return self.plot.resolver.get_axis_label_with_custom_unit(uri, unit)
                return self.plot.resolver.get_axis_label(uri)
            except Exception:  # noqa: BLE001 - label is best-effort
                logger.debug("Axis label resolution failed for %s", uri)
        return column.replace("_", " ").title()
