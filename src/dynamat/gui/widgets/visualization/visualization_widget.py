"""
Top-level "Visualize" activity widget: browse a saved experiment and plot it.

Role
----
Fills the previously-empty Visualize activity.  The user picks one *or more*
specimens from the saved data tree, chooses raw or processed data, then
selects an X column and one *or more* Y columns; the plot redraws with
ontology-resolved axis labels and units.  One trace is drawn per
(source, checked-Y) pair — so a raw file's incident and transmitted pulses
overlay against time, and several specimens' stress-strain curves overlay on
one axis.  The platform's existing plotting stack does the rendering and the
settings dialog, so this widget is mostly orchestration: discovery, file
load, the X/Y selectors, and a redraw callback.

The internal state is a ``list[PlotDataSource]`` (one per selected test under
the active kind).  The redraw loop iterates ``sources x checked-Y``; legend
labels are source-qualified once more than one source is loaded.  Selectors
populate from the columns common to every selected source and preserve the
current X/Y choice across reloads.

The "Aggregate..." action (enabled with 2+ sources, one X, one Y) pops the
settings dialog, groups the selected tests by material, reduces each group
with :func:`dynamat.analysis.aggregate.aggregate_by_interp`, and renders one
median +/-1 sigma band per material via
:func:`dynamat.gui.widgets.plotting.plot_aggregate_band`.  Changing the
selection or axes reverts to the normal per-trace overlay.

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
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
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

from ....analysis import aggregate_by_interp, gating_mask
from ..plotting import create_plot_widget, plot_aggregate_band
from . import data_source as ds
from .aggregate_dialog import AggregateConfig, AggregateSettingsDialog

if TYPE_CHECKING:
    from ...main_window import MainWindow
    from ....ontology import OntologyManager

logger = logging.getLogger(__name__)

# Preferred default X column per source kind, first match wins.
_DEFAULT_X = {
    "raw": ("time",),
    "processed": ("strain_1w", "true_strain_1w", "strain_3w", "time_windowed"),
}
# Preferred default Y columns per source kind.  For "raw" every listed
# column present is checked (so both pulses overlay out of the box); for
# "processed" only the first present column is checked.
_DEFAULT_Y = {
    "raw": ("incident", "transmitted"),
    "processed": ("stress_1w", "true_stress_1w", "stress_3w"),
}
# Kinds whose defaults should all be checked rather than just the first.
_CHECK_ALL_DEFAULTS = {"raw"}

# Per-material colour cycle for aggregate bands (one colour per group).
_AGG_COLORS = (
    "tab:blue", "tab:red", "tab:green", "tab:olive", "tab:purple",
    "tab:orange", "tab:brown", "tab:cyan", "tab:pink", "tab:gray",
)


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
        outer.setContentsMargins(0, 0, 0, 0)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        source_panel = self._build_source_panel()
        source_panel.setMaximumWidth(360)
        splitter.addWidget(source_panel)
        splitter.addWidget(self._build_plot_panel())
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([300, 900])

    def _build_source_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)

        layout.addWidget(QLabel("Specimens (Ctrl/Shift-click for several)"))
        self.specimen_list = QListWidget()
        self.specimen_list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.specimen_list.itemSelectionChanged.connect(self._on_selection_changed)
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

        layout.addWidget(QLabel("X axis"))
        self.x_combo = QComboBox()
        self.x_combo.currentIndexChanged.connect(self._redraw)
        layout.addWidget(self.x_combo)

        layout.addWidget(QLabel("Y axis (check one or more)"))
        self.y_list = QListWidget()
        self.y_list.itemChanged.connect(self._on_y_item_changed)
        layout.addWidget(self.y_list, stretch=1)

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
            "Median ±1σ band per material over 2+ selected specimens "
            "(one X, one Y)"
        )
        self.aggregate_btn.setEnabled(False)
        self.aggregate_btn.clicked.connect(self._on_aggregate)
        controls.addWidget(self.aggregate_btn)
        controls.addStretch(1)
        self.settings_btn = QPushButton("Plot Settings…")
        self.settings_btn.clicked.connect(self._on_settings)
        self.save_btn = QPushButton("Save Image…")
        self.save_btn.clicked.connect(self._on_save_image)
        controls.addWidget(self.settings_btn)
        controls.addWidget(self.save_btn)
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
    def _selected_tests(self) -> list[ds.TestFiles]:
        return [
            item.data(Qt.ItemDataRole.UserRole)
            for item in self.specimen_list.selectedItems()
        ]

    def _current_kind(self) -> str:
        return "raw" if self.raw_radio.isChecked() else "processed"

    def _on_selection_changed(self, *_args: Any) -> None:
        tests = self._selected_tests()
        if not tests:
            self._sources = []
            self._show_placeholder("Select one or more specimens.")
            return
        # Enable the kinds at least one selected test provides; if the
        # current kind is unavailable across the whole selection, flip to
        # the other (without re-triggering a second load).
        any_raw = any(t.has_raw for t in tests)
        any_proc = any(t.has_processed for t in tests)
        self.raw_radio.blockSignals(True)
        self.processed_radio.blockSignals(True)
        self.raw_radio.setEnabled(any_raw)
        self.processed_radio.setEnabled(any_proc)
        if self._current_kind() == "raw" and not any_raw and any_proc:
            self.processed_radio.setChecked(True)
        elif self._current_kind() == "processed" and not any_proc and any_raw:
            self.raw_radio.setChecked(True)
        self.raw_radio.blockSignals(False)
        self.processed_radio.blockSignals(False)
        self._load_selected()

    def _on_kind_changed(self, _checked: bool) -> None:
        # raw_radio.toggled fires once per change (the off->on of one radio);
        # reload the current selection under the new kind.
        self._load_selected()

    def _load_selected(self) -> None:
        """Load every selected test under the current kind into ``_sources``."""
        tests = self._selected_tests()
        if not tests:
            return
        kind = self._current_kind()
        sources: list[ds.PlotDataSource] = []
        for test in tests:
            if (kind == "raw" and not test.has_raw) or (
                kind == "processed" and not test.has_processed
            ):
                continue
            try:
                sources.append(ds.load_source(test, kind, self.ontology_manager))
            except (ValueError, OSError) as exc:
                logger.error("Failed to load %s (%s): %s", test.test_id, kind, exc)
        if not sources:
            self._sources = []
            self._show_placeholder(f"No {kind} data for the selected specimen(s).")
            return
        self._sources = sources
        self._populate_selectors(self._common_columns(sources))
        self._redraw()

    @staticmethod
    def _common_columns(sources: list[ds.PlotDataSource]) -> list[str]:
        """Columns present in every source, ordered by the first source."""
        if not sources:
            return []
        shared = set(sources[0].columns)
        for src in sources[1:]:
            shared &= set(src.columns)
        return [c for c in sources[0].columns if c in shared]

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
        self.specimen_list.blockSignals(True)
        self.specimen_list.clearSelection()
        self.specimen_list.blockSignals(False)
        self._sources = [source]
        self._populate_selectors(source.columns)
        self._redraw()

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

    def _populate_selectors(self, columns: list[str]) -> None:
        """
        Fill the X combo and checkable Y list over *columns*.

        *columns* is the set common to all loaded sources; labels come from
        the first source (sources of one kind share a schema).  Prior X and
        Y selections are preserved across reloads (adding/removing a test);
        only a fresh load with no prior selection applies the kind defaults.
        """
        primary = self._sources[0]
        prev_x = self.x_combo.currentData()
        prev_y = set(self._selected_y_columns())

        self.x_combo.blockSignals(True)
        self.x_combo.clear()
        for column in columns:
            self.x_combo.addItem(self._column_label(primary, column), column)
        if prev_x in columns:
            self.x_combo.setCurrentIndex(self.x_combo.findData(prev_x))
        else:
            self._select_default_x(primary.kind, columns)
        self.x_combo.blockSignals(False)

        keep_y = prev_y & set(columns)
        self.y_list.blockSignals(True)
        self.y_list.clear()
        defaults = _DEFAULT_Y.get(primary.kind, ())
        check_all = primary.kind in _CHECK_ALL_DEFAULTS
        checked_any = False
        for column in columns:
            item = QListWidgetItem(self._column_label(primary, column))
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
        x_col = self.x_combo.currentData()
        y_cols = self._selected_y_columns()
        if not x_col or not y_cols:
            return

        multi_source = len(self._sources) > 1
        trace_count = 0
        self.plot.clear()
        for source in self._sources:
            df = source.dataframe
            if x_col not in df.columns:
                continue
            x_meta = source.column_meta.get(x_col, {})
            for y_col in y_cols:
                if y_col not in df.columns:
                    continue
                y_meta = source.column_meta.get(y_col, {})
                self.plot.add_ontology_trace(
                    df[x_col].to_numpy(),
                    df[y_col].to_numpy(),
                    x_series_type_uri=x_meta.get("series_type"),
                    y_series_type_uri=y_meta.get("series_type"),
                    x_unit_uri=x_meta.get("unit"),
                    y_unit_uri=y_meta.get("unit"),
                    analysis_method=y_meta.get("analysis_method"),
                    label=self._trace_label(source, y_col, multi_source),
                )
                trace_count += 1

        self._apply_axis_labels(x_col, y_cols)
        self.plot.enable_legend(trace_count > 1)
        self.plot.refresh()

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
        primary = self._sources[0]
        if x_col not in primary.column_meta:
            self.plot.set_xlabel(self.x_combo.currentText())

        metas = [primary.column_meta.get(c) for c in y_cols]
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

    def _show_placeholder(self, message: str) -> None:
        """Clear the plot and show *message* as the axis title."""
        self.x_combo.clear()
        self.y_list.clear()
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
        range.  Untangling it needs ``max_points``, which is campaign-specific
        and lives in the dialog.  We open at the conventional ``[0, 0.8]`` and
        let the user set the bound and row cap there.
        """
        return AggregateConfig()

    @staticmethod
    def _group_by_material(
        sources: list[ds.PlotDataSource],
    ) -> dict[str, list[ds.PlotDataSource]]:
        """Group sources by material code, preserving first-seen order."""
        groups: dict[str, list[ds.PlotDataSource]] = {}
        for source in sources:
            groups.setdefault(source.material, []).append(source)
        return groups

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

    def _render_aggregate(self, x_col: str, y_col: str, cfg: AggregateConfig) -> None:
        """Reduce the selection per material and draw one band per group."""
        groups = self._group_by_material(self._sources)
        grid = cfg.make_grid()

        self.plot.clear()
        drawn = 0
        for i, (material, srcs) in enumerate(groups.items()):
            runs = [s.dataframe for s in srcs]
            color = _AGG_COLORS[i % len(_AGG_COLORS)]
            if cfg.show_runs:
                for df in runs:
                    if x_col in df.columns and y_col in df.columns:
                        self.plot.add_trace(
                            df[x_col].to_numpy(), df[y_col].to_numpy(),
                            color=color, linewidth=0.6, alpha=0.25,
                        )
            result = aggregate_by_interp(
                runs, grid, x_col=x_col, y_col=y_col,
                statistic=cfg.statistic, smoothing=cfg.smoothing,
                std_smoothing=cfg.std_smoothing, ddof=cfg.ddof,
                trim=cfg.trim, max_points=cfg.resolved_max_points(),
            )
            mask = gating_mask(result, cfg.min_runs(len(runs)))
            drawn += plot_aggregate_band(
                self.plot, result, mask, color=color,
                label=f"{material} (n={len(runs)})",
                show_band=cfg.show_band, show_extrapolated=cfg.show_extrapolated,
            )

        self._set_aggregate_axis_labels(x_col, y_col)
        self.plot.enable_legend(drawn > 0)
        self.plot.enable_grid(True)
        self.plot.refresh()

    def _set_aggregate_axis_labels(self, x_col: str, y_col: str) -> None:
        """Label both axes from the ontology (bands carry no per-trace label)."""
        meta = self._sources[0].column_meta
        self.plot.set_xlabel(self._axis_label(x_col, meta.get(x_col)))
        self.plot.set_ylabel(self._axis_label(y_col, meta.get(y_col)))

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
