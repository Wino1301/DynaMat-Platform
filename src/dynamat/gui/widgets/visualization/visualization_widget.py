"""
Top-level "Visualize" activity widget: browse a saved experiment and plot it.

Role
----
Fills the previously-empty Visualize activity.  The user picks a specimen
from the saved data tree, chooses its raw or processed file, then selects an
X and a Y column; the plot redraws with ontology-resolved axis labels and
units.  The platform's existing plotting stack does the rendering and the
settings dialog, so this widget is mostly orchestration: discovery, file
load, two axis combos, and a redraw callback.

The internal state holds a ``list[PlotDataSource]`` even though the v1 UI
loads exactly one source at a time.  Overlaying multiple experiments (the
next step) becomes additive: append more sources and let the redraw loop
iterate them.

Ontology Terms
--------------
- ``dyn:SeriesType`` — column metadata (label / unit / quantity kind) is
  resolved per column via :mod:`dynamat.gui.widgets.visualization.data_source`

Related Modules
---------------
- :mod:`dynamat.gui.widgets.visualization.data_source` — discovery + load
- :mod:`dynamat.gui.widgets.plotting` — :func:`create_plot_widget` and the
  ontology-aware trace / settings API
- :mod:`dynamat.gui.main_window` — constructs this widget for the
  ``visualize`` activity
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..plotting import create_plot_widget
from . import data_source as ds

if TYPE_CHECKING:
    from ...main_window import MainWindow
    from ....ontology import OntologyManager

logger = logging.getLogger(__name__)

# Preferred default axes per source kind, first match wins.
_DEFAULT_X = {
    "raw": ("time",),
    "processed": ("strain_1w", "true_strain_1w", "strain_3w", "time_windowed"),
}
_DEFAULT_Y = {
    "raw": ("incident", "transmitted"),
    "processed": ("stress_1w", "true_stress_1w", "stress_3w"),
}


class VisualizationWidget(QWidget):
    """
    Browse-and-plot activity for saved experiment data.

    See the module docstring for the overall flow.  Construction discovers
    available tests immediately and populates the specimen list; selecting a
    specimen + kind loads the file and draws default axes.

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

        # Multi-source-ready state; v1 holds 0 or 1 entries.
        self._sources: list[ds.PlotDataSource] = []
        self._tests: list[ds.TestFiles] = []

        self._build_ui()
        self._populate_specimens()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        splitter.addWidget(self._build_source_panel())
        splitter.addWidget(self._build_plot_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 900])

    def _build_source_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        layout.addWidget(QLabel("Specimen"))
        self.specimen_list = QListWidget()
        self.specimen_list.currentItemChanged.connect(self._on_specimen_changed)
        layout.addWidget(self.specimen_list, stretch=1)

        kind_box = QGroupBox("Data")
        kind_layout = QHBoxLayout(kind_box)
        self.raw_radio = QRadioButton("Raw")
        self.processed_radio = QRadioButton("Processed")
        self.processed_radio.setChecked(True)
        self.raw_radio.toggled.connect(self._on_kind_changed)
        kind_layout.addWidget(self.raw_radio)
        kind_layout.addWidget(self.processed_radio)
        layout.addWidget(kind_box)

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

        # Axis selectors + actions row.
        controls = QHBoxLayout()
        form = QFormLayout()
        self.x_combo = QComboBox()
        self.y_combo = QComboBox()
        self.x_combo.currentIndexChanged.connect(self._redraw)
        self.y_combo.currentIndexChanged.connect(self._redraw)
        form.addRow("X axis", self.x_combo)
        form.addRow("Y axis", self.y_combo)
        controls.addLayout(form, stretch=1)

        self.settings_btn = QPushButton("Plot Settings…")
        self.settings_btn.clicked.connect(self._on_settings)
        self.save_btn = QPushButton("Save Image…")
        self.save_btn.clicked.connect(self._on_save_image)
        controls.addWidget(self.settings_btn, alignment=Qt.AlignmentFlag.AlignTop)
        controls.addWidget(self.save_btn, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(controls)

        self.plot = create_plot_widget(self.ontology_manager, self.qudt_manager)
        layout.addWidget(self.plot, stretch=1)

        return panel

    # ----------------------------------------------------------- discovery
    def _populate_specimens(self) -> None:
        self._tests = ds.discover_tests()
        self.specimen_list.clear()
        for test in self._tests:
            item = QListWidgetItem(test.specimen_id)
            item.setData(Qt.ItemDataRole.UserRole, test)
            self.specimen_list.addItem(item)
        if self._tests:
            self.specimen_list.setCurrentRow(0)
        else:
            self._show_placeholder("No saved experiments found in the data tree.")

    # ------------------------------------------------------------- actions
    def _current_test(self) -> ds.TestFiles | None:
        item = self.specimen_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _current_kind(self) -> str:
        return "raw" if self.raw_radio.isChecked() else "processed"

    def _on_specimen_changed(self, *_args: Any) -> None:
        test = self._current_test()
        if test is None:
            return
        # Enable kinds the test actually has; prefer processed.
        self.raw_radio.setEnabled(test.has_raw)
        self.processed_radio.setEnabled(test.has_processed)
        if self._current_kind() == "raw" and not test.has_raw:
            self.processed_radio.setChecked(True)
        elif self._current_kind() == "processed" and not test.has_processed:
            self.raw_radio.setChecked(True)
        self._load_current()

    def _on_kind_changed(self, _checked: bool) -> None:
        # Only react to the radio that became active to avoid double loads.
        self._load_current()

    def _load_current(self) -> None:
        test = self._current_test()
        if test is None:
            return
        kind = self._current_kind()
        try:
            source = ds.load_source(test, kind, self.ontology_manager)
        except (ValueError, OSError) as exc:
            logger.error("Failed to load %s (%s): %s", test.test_id, kind, exc)
            self._show_placeholder(f"Could not load {kind} data:\n{exc}")
            return
        self._sources = [source]
        self._populate_axis_combos(source)
        self._redraw()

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
        self.specimen_list.setCurrentItem(None)
        self._sources = [source]
        self._populate_axis_combos(source)
        self._redraw()

    # -------------------------------------------------------- axis combos
    def _column_label(self, source: ds.PlotDataSource, column: str) -> str:
        """Human combo label for *column*: legend name + unit symbol when known."""
        meta = source.column_meta.get(column)
        if not meta:
            return column.replace("_", " ").title()
        text = meta.get("legend_name", column)
        unit_uri = meta.get("unit")
        if unit_uri and not unit_uri.rstrip("/").upper().endswith("UNITLESS"):
            try:
                unit = self.qudt_manager.get_unit_by_uri(unit_uri)
                symbol = getattr(unit, "symbol", None)
                if symbol:
                    text = f"{text} [{symbol}]"
            except Exception:  # noqa: BLE001 - label decoration is best-effort
                logger.debug("Unit symbol lookup failed for %s", unit_uri)
        return text

    def _populate_axis_combos(self, source: ds.PlotDataSource) -> None:
        for combo, defaults in (
            (self.x_combo, _DEFAULT_X.get(source.kind, ())),
            (self.y_combo, _DEFAULT_Y.get(source.kind, ())),
        ):
            combo.blockSignals(True)
            combo.clear()
            for column in source.columns:
                combo.addItem(self._column_label(source, column), column)
            self._select_default(combo, source, defaults)
            combo.blockSignals(False)

    @staticmethod
    def _select_default(
        combo: QComboBox, source: ds.PlotDataSource, defaults: tuple[str, ...]
    ) -> None:
        for candidate in defaults:
            idx = combo.findData(candidate)
            if idx >= 0:
                combo.setCurrentIndex(idx)
                return
        # No preferred column present — leave on the first entry.

    # ------------------------------------------------------------- drawing
    def _redraw(self, *_args: Any) -> None:
        if not self._sources:
            return
        x_col = self.x_combo.currentData()
        y_col = self.y_combo.currentData()
        if not x_col or not y_col:
            return

        self.plot.clear()
        for source in self._sources:
            df = source.dataframe
            if x_col not in df.columns or y_col not in df.columns:
                continue
            x_meta = source.column_meta.get(x_col, {})
            y_meta = source.column_meta.get(y_col, {})
            self.plot.add_ontology_trace(
                df[x_col].to_numpy(),
                df[y_col].to_numpy(),
                x_series_type_uri=x_meta.get("series_type"),
                y_series_type_uri=y_meta.get("series_type"),
                x_unit_uri=x_meta.get("unit"),
                y_unit_uri=y_meta.get("unit"),
                analysis_method=y_meta.get("analysis_method"),
                label=source.label if len(self._sources) > 1 else None,
            )
        # Bare-column fallback labels when the ontology had no metadata.
        if x_col not in self._sources[0].column_meta:
            self.plot.set_xlabel(self.x_combo.currentText())
        if y_col not in self._sources[0].column_meta:
            self.plot.set_ylabel(self.y_combo.currentText())
        self.plot.refresh()

    def _on_settings(self) -> None:
        self.plot.open_settings_dialog()

    def _on_save_image(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self, "Save plot image", "", "PNG image (*.png);;PDF (*.pdf)"
        )
        if path_str:
            self.plot.save_figure(path_str)

    def _show_placeholder(self, message: str) -> None:
        """Clear the plot and show *message* as the axis title."""
        self.x_combo.clear()
        self.y_combo.clear()
        self.plot.clear()
        self.plot.set_title(message)
        self.plot.refresh()
