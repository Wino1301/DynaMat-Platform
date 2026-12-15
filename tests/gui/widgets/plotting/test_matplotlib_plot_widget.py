"""Tests for dynamat.gui.widgets.plotting.matplotlib_plot_widget.

``MatplotlibPlotWidget`` is the matplotlib backend adapter for
``BasePlotWidget``.  Embeds a ``FigureCanvasQTAgg`` + optional
``NavigationToolbar2QT`` in a Qt layout.  Tests use ``qtbot``
fixtures + the shared ``ontology_manager`` / ``qudt_manager``
session fixtures.

Validates that:
- Construction with default args: figure + canvas + axes built,
  navigation toolbar present, ``_axes`` has one entry, layout
  shape ``(1, 1)``.
- ``show_toolbar=False`` omits the toolbar.
- ``set_axis_series``: stores axis config under the active /
  supplied subplot index, sets ``ax.get_xlabel`` / ``ax.get_ylabel``
  from the resolver.
- ``set_xlabel`` / ``set_ylabel`` set the labels directly on the
  active subplot.
- ``add_trace``: adds a Line2D to the axes, returns an 8-character
  trace ID, records the trace in ``_traces`` with the documented
  fields (line, uri, label, subplot_idx, x_data, y_data,
  explicit_color, explicit_linewidth).
- ``add_trace_from_container``: looks up x/y series via
  ``get_series``, dispatches to ``add_trace``, sets axis labels;
  returns ``None`` when either series is missing.
- ``remove_trace``: returns True when present + drops from
  ``_traces`` + removes the matplotlib line; returns False on
  unknown ID without raising.
- ``clear_traces``: drops all when ``subplot_idx is None``; drops
  per-subplot otherwise; bands, reference lines and spans go with the
  traces, so redrawing with ``plot_traces`` leaves one of each.
- ``export_data`` writes what is drawn, bands included, also axes a page
  made itself; it refuses an empty plot.
- ``open_export_dialog``: the file type chosen decides between the visible
  range and all points; an export-controlled material brings a warning and
  the export goes on; cancelling writes nothing; a failure is shown.
- ``add_reference_line``: dispatches to ``axhline`` /
  ``axvline`` for 'h'/'horizontal' / 'v'/'vertical'; unknown
  orientation warns + does nothing.
- ``add_horizontal_span`` / ``add_vertical_span`` produce a Patch
  on the axes.
- ``fill_between`` produces a PolyCollection on the axes.
- ``configure_subplot`` recreates the axes array; clears traces +
  axis config.
- ``set_active_subplot``: in-range index updates ``_active_subplot``;
  out-of-range warns + leaves state untouched.
- ``get_subplot_count`` reflects the actual axes count (overrides
  the base rows×cols formula).
- ``set_title`` / ``set_xlim`` / ``set_ylim`` propagate to the axes.
- ``enable_legend(visible=False)`` removes an existing legend.
- ``enable_grid``: visible=True turns the grid on, False turns it off.
- ``apply_style_preset``: bad preset name swallowed + warning logged
  (documented graceful fallback).
- ``set_style`` is an alias for ``apply_style_preset``.
- ``_apply_config_to_plot`` re-styles every axes + traces from the
  current config; explicit color / linewidth on traces is preserved.
- ``refresh`` emits ``plotUpdated`` exactly once.
- ``save_figure`` writes to disk.
- ``clear`` empties ``_traces`` + ``_axis_config`` and clears axes.
- ``DataSeriesPlotWidget`` is the documented backwards-compatibility
  alias for ``MatplotlibPlotWidget``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from dynamat.gui.widgets.plotting.matplotlib_plot_widget import (
    DataSeriesPlotWidget,
    MatplotlibPlotWidget,
)
from dynamat.gui.widgets.plotting.plotting_config import PlottingConfig
from dynamat.gui.widgets.plotting.trace_spec import TraceSpec


@pytest.fixture
def widget(qtbot, ontology_manager, qudt_manager):
    w = MatplotlibPlotWidget(ontology_manager, qudt_manager)
    qtbot.addWidget(w)
    return w


def _make_stub_container(arrays: dict[str, np.ndarray]):
    """Minimal stub for DataSeriesWidget.get_series."""

    def get_series(uri: Any) -> Optional[dict[str, Any]]:
        key = str(uri)
        if key in arrays:
            return {
                'array': arrays[key],
                'unit': 'unit:UNITLESS',
                'ref_unit': 'unit:UNITLESS',
                'legend': f'Legend for {key}',
                'metadata': {},
            }
        return None

    return SimpleNamespace(get_series=get_series)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_default_creates_figure_and_canvas(self, widget):
        assert isinstance(widget.figure, Figure)
        assert widget.canvas is not None

    def test_default_creates_one_subplot(self, widget):
        assert len(widget._axes) == 1
        assert isinstance(widget._axes[0], Axes)

    def test_default_layout_is_1x1(self, widget):
        assert widget._subplot_rows == 1
        assert widget._subplot_cols == 1
        assert widget._active_subplot == 0

    def test_default_shows_toolbar(self, widget):
        assert widget.toolbar is not None

    def test_show_toolbar_false_omits_toolbar(
        self, qtbot, ontology_manager, qudt_manager,
    ):
        w = MatplotlibPlotWidget(
            ontology_manager, qudt_manager, show_toolbar=False,
        )
        qtbot.addWidget(w)
        assert w.toolbar is None

    def test_explicit_config_used(self, qtbot, ontology_manager, qudt_manager):
        cfg = PlottingConfig()
        w = MatplotlibPlotWidget(ontology_manager, qudt_manager, config=cfg)
        qtbot.addWidget(w)
        assert w.config is cfg


# ============================================================================
# Axis labels
# ============================================================================

class TestAxisLabels:

    def test_set_axis_series_stores_config(self, widget):
        widget.set_axis_series("dyn:Strain", "dyn:Stress")
        assert 0 in widget._axis_config
        assert widget._axis_config[0]["x_series"] == "dyn:Strain"
        assert widget._axis_config[0]["y_series"] == "dyn:Stress"

    def test_set_axis_series_sets_labels(self, widget):
        widget.set_axis_series("dyn:Strain", "dyn:Stress")
        ax = widget._axes[0]
        # Resolver populates non-empty labels.
        assert ax.get_xlabel() != ""
        assert ax.get_ylabel() != ""

    def test_set_xlabel_propagates_to_axes(self, widget):
        widget.set_xlabel("Strain")
        assert widget._axes[0].get_xlabel() == "Strain"

    def test_set_ylabel_propagates_to_axes(self, widget):
        widget.set_ylabel("Stress (MPa)")
        assert widget._axes[0].get_ylabel() == "Stress (MPa)"


# ============================================================================
# add_trace
# ============================================================================

class TestAddTrace:

    def test_returns_trace_id(self, widget):
        trace_id = widget.add_trace(
            np.array([0.0, 0.1]), np.array([0.0, 100.0]),
        )
        assert isinstance(trace_id, str)
        assert len(trace_id) == 8

    def test_records_trace_info(self, widget):
        trace_id = widget.add_trace(
            np.array([0.0, 0.1]), np.array([0.0, 100.0]),
            label="1-wave", color="blue",
        )
        info = widget._traces[trace_id]
        for key in (
            "line", "uri", "label", "subplot_idx",
            "x_data", "y_data",
            "explicit_color", "explicit_linewidth",
        ):
            assert key in info
        assert info["label"] == "1-wave"
        assert info["explicit_color"] == "blue"

    def test_adds_line_to_axes(self, widget):
        before = len(widget._axes[0].lines)
        widget.add_trace(np.array([0.0]), np.array([0.0]))
        assert len(widget._axes[0].lines) == before + 1

    def test_records_active_subplot_when_idx_none(self, widget):
        widget._active_subplot = 0
        trace_id = widget.add_trace(np.array([0.0]), np.array([0.0]))
        assert widget._traces[trace_id]["subplot_idx"] == 0


# ============================================================================
# add_trace_from_container
# ============================================================================

class TestAddTraceFromContainer:

    def test_returns_none_when_x_series_missing(self, widget):
        container = _make_stub_container({})
        result = widget.add_trace_from_container(
            container, x_uri="dyn:Strain", y_uri="dyn:Stress",
        )
        assert result is None

    def test_returns_none_when_y_series_missing(self, widget):
        container = _make_stub_container(
            {"dyn:Strain": np.array([0.0, 0.1])},
        )
        result = widget.add_trace_from_container(
            container, x_uri="dyn:Strain", y_uri="dyn:Stress",
        )
        assert result is None

    def test_returns_trace_id_when_both_series_present(self, widget):
        container = _make_stub_container({
            "dyn:Strain": np.array([0.0, 0.1, 0.2]),
            "dyn:Stress": np.array([0.0, 100.0, 200.0]),
        })
        result = widget.add_trace_from_container(
            container, x_uri="dyn:Strain", y_uri="dyn:Stress",
        )
        assert result is not None
        assert isinstance(result, str)

    def test_uses_y_series_legend_when_label_none(self, widget):
        container = _make_stub_container({
            "dyn:Strain": np.array([0.0]),
            "dyn:Stress": np.array([0.0]),
        })
        trace_id = widget.add_trace_from_container(
            container, x_uri="dyn:Strain", y_uri="dyn:Stress",
        )
        # Stub container sets legend = "Legend for <uri>".
        assert widget._traces[trace_id]["label"] == "Legend for dyn:Stress"


# ============================================================================
# remove_trace
# ============================================================================

class TestRemoveTrace:

    def test_returns_true_and_drops_from_traces(self, widget):
        trace_id = widget.add_trace(np.array([0.0]), np.array([0.0]))
        assert widget.remove_trace(trace_id) is True
        assert trace_id not in widget._traces

    def test_returns_false_for_unknown_id(self, widget):
        assert widget.remove_trace("nope0000") is False

    def test_removes_line_from_axes(self, widget):
        trace_id = widget.add_trace(np.array([0.0]), np.array([0.0]))
        line_count_with = len(widget._axes[0].lines)
        widget.remove_trace(trace_id)
        # Line dropped from the axes.
        assert len(widget._axes[0].lines) == line_count_with - 1


# ============================================================================
# clear_traces
# ============================================================================

class TestClearTraces:

    def test_clears_all_when_subplot_none(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]))
        widget.add_trace(np.array([1.0]), np.array([1.0]))
        widget.clear_traces()
        assert widget._traces == {}

    def test_clears_only_one_subplot(self, qtbot, ontology_manager, qudt_manager):
        w = MatplotlibPlotWidget(ontology_manager, qudt_manager)
        qtbot.addWidget(w)
        w.configure_subplot(1, 2)
        w.set_active_subplot(0)
        w.add_trace(np.array([0.0]), np.array([0.0]))
        w.set_active_subplot(1)
        w.add_trace(np.array([1.0]), np.array([1.0]))
        # Clear only subplot 0.
        w.clear_traces(subplot_idx=0)
        # One trace remains on subplot 1.
        remaining = [info for info in w._traces.values()
                     if info["subplot_idx"] == 1]
        assert len(remaining) == 1
        assert not any(info["subplot_idx"] == 0
                       for info in w._traces.values())


    @staticmethod
    def _counts(ax):
        return len(ax.lines), len(ax.collections), len(ax.patches)

    def test_bands_lines_and_spans_go_with_the_traces(self, widget):
        """Redrawing used to stack a new band and reference line each time."""
        x = np.linspace(0.0, 1.0, 5)
        for _ in range(3):
            widget.plot_traces([TraceSpec(x=x, y=x, uncertainty=(x - 0.1, x + 0.1))])
            widget.add_reference_line("v", 0.5)
            widget.add_horizontal_span(0.1, 0.2)
            assert self._counts(widget._axes[0]) == (2, 1, 1)
        widget.clear_traces()
        assert self._counts(widget._axes[0]) == (0, 0, 0)
        assert widget._decorations == {} and widget._bands == {}

    def test_another_subplot_keeps_its_lines(self, widget):
        widget.configure_subplot(1, 2)
        for idx in (0, 1):
            widget.add_reference_line("v", 0.5, subplot_idx=idx)
        widget.clear_traces(subplot_idx=0)
        assert [len(ax.lines) for ax in widget._axes] == [0, 1]

    def test_clearing_twice_after_clear_is_safe(self, widget):
        widget.add_reference_line("v", 0.5)
        widget.clear()
        widget.clear_traces()
        assert widget._decorations == {}


# ============================================================================
# Reference lines + spans
# ============================================================================

class TestReferenceLinesAndSpans:

    def test_horizontal_reference_line_added(self, widget):
        before = len(widget._axes[0].lines)
        widget.add_reference_line("h", 100.0)
        assert len(widget._axes[0].lines) == before + 1

    def test_vertical_reference_line_added(self, widget):
        before = len(widget._axes[0].lines)
        widget.add_reference_line("v", 0.5)
        assert len(widget._axes[0].lines) == before + 1

    def test_alias_horizontal(self, widget):
        before = len(widget._axes[0].lines)
        widget.add_reference_line("horizontal", 0.0)
        assert len(widget._axes[0].lines) == before + 1

    def test_alias_vertical(self, widget):
        before = len(widget._axes[0].lines)
        widget.add_reference_line("vertical", 0.0)
        assert len(widget._axes[0].lines) == before + 1

    def test_unknown_orientation_warns_and_skips(self, widget, caplog):
        import logging
        before = len(widget._axes[0].lines)
        with caplog.at_level(logging.WARNING):
            widget.add_reference_line("diagonal", 0.0)
        assert len(widget._axes[0].lines) == before
        assert any("orientation" in r.message.lower()
                   for r in caplog.records)

    def test_horizontal_span_adds_patch(self, widget):
        before = len(widget._axes[0].patches)
        widget.add_horizontal_span(10.0, 20.0)
        assert len(widget._axes[0].patches) == before + 1

    def test_vertical_span_adds_patch(self, widget):
        before = len(widget._axes[0].patches)
        widget.add_vertical_span(0.1, 0.2)
        assert len(widget._axes[0].patches) == before + 1


# ============================================================================
# fill_between
# ============================================================================

class TestFillBetween:

    def test_fill_between_adds_collection(self, widget):
        before = len(widget._axes[0].collections)
        x = np.linspace(0.0, 1.0, 10)
        widget.fill_between(x, x * 0.9, x * 1.1, color="blue", alpha=0.2)
        assert len(widget._axes[0].collections) == before + 1


# ============================================================================
# Subplot management
# ============================================================================

class TestSubplotManagement:

    def test_configure_subplot_creates_axes_array(self, widget):
        widget.configure_subplot(2, 3)
        assert len(widget._axes) == 6
        assert widget._subplot_rows == 2
        assert widget._subplot_cols == 3

    def test_configure_subplot_resets_active_to_zero(self, widget):
        widget._active_subplot = 5  # impossible in 1x1; reset on reconfig
        widget.configure_subplot(2, 2)
        assert widget._active_subplot == 0

    def test_configure_subplot_clears_traces(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]))
        widget.configure_subplot(2, 2)
        assert widget._traces == {}

    def test_configure_subplot_clears_axis_config(self, widget):
        widget.set_axis_series("dyn:Strain", "dyn:Stress")
        assert widget._axis_config != {}
        widget.configure_subplot(2, 2)
        assert widget._axis_config == {}

    def test_set_active_subplot_in_range(self, widget):
        widget.configure_subplot(1, 2)
        widget.set_active_subplot(1)
        assert widget._active_subplot == 1

    def test_set_active_subplot_out_of_range_warns(self, widget, caplog):
        import logging
        widget.configure_subplot(1, 2)
        with caplog.at_level(logging.WARNING):
            widget.set_active_subplot(10)
        # State unchanged from before the bad call.
        assert widget._active_subplot == 0
        assert any("invalid" in r.message.lower() for r in caplog.records)

    def test_get_subplot_count_reflects_axes_array(self, widget):
        widget.configure_subplot(3, 2)
        assert widget.get_subplot_count() == 6


# ============================================================================
# Styling
# ============================================================================

class TestStyling:

    def test_set_title(self, widget):
        widget.set_title("MyPlot")
        assert widget._axes[0].get_title() == "MyPlot"

    def test_set_xlim(self, widget):
        widget.set_xlim(0.0, 1.0)
        assert widget._axes[0].get_xlim() == (0.0, 1.0)

    def test_set_ylim(self, widget):
        widget.set_ylim(-1.0, 1.0)
        assert widget._axes[0].get_ylim() == (-1.0, 1.0)

    def test_plot_traces_autoscales_over_stale_ylim(self, widget):
        """Pin the 2026-05-28 fix for the SHPB pulse-detection cap:
        ``plot_traces`` must refit the view to the new data even when
        a prior ``set_ylim`` (or a toolbar zoom) left ylim narrower than
        the data range.  Without ``autoscale_view``, matplotlib's
        autoscale flag stayed disabled and voltage signals beyond ±4V
        rendered as flat-topped traces.
        """
        from dynamat.gui.widgets.plotting import TraceSpec

        # Stale narrow ylim from a prior render or a toolbar zoom.
        widget.set_ylim(-4.0, 4.0)
        assert widget._axes[0].get_ylim() == (-4.0, 4.0)

        # New data extends beyond the stale range on both sides.
        x = np.linspace(0.0, 1.0, 100)
        y = np.array([-6.0, 6.0] + [0.0] * 98)
        widget.plot_traces([TraceSpec(x=x, y=y, label="signal")])

        ymin, ymax = widget._axes[0].get_ylim()
        assert ymin <= -6.0, f"ylim lower={ymin} did not expand to fit -6.0"
        assert ymax >= 6.0, f"ylim upper={ymax} did not expand to fit 6.0"

    def test_plot_traces_autoscale_false_preserves_ylim(self, widget):
        """Opt-out path: ``autoscale=False`` keeps the existing view."""
        from dynamat.gui.widgets.plotting import TraceSpec

        widget.set_ylim(-4.0, 4.0)
        x = np.linspace(0.0, 1.0, 100)
        y = np.array([-6.0, 6.0] + [0.0] * 98)
        widget.plot_traces(
            [TraceSpec(x=x, y=y, label="signal")], autoscale=False,
        )
        assert widget._axes[0].get_ylim() == (-4.0, 4.0)

    def test_autoscale_view_resets_data_limits(self, widget):
        """``autoscale_view`` recomputes from current artists, not the
        cumulative dataLim — so removed traces stop influencing the
        view.  Pin this so a future change to clear_traces (which
        does not currently call ``ax.relim``) cannot regress here."""
        widget.add_trace(
            np.array([0.0, 1.0]), np.array([-10.0, 10.0]), label="wide",
        )
        widget.clear_traces()
        widget.add_trace(
            np.array([0.0, 1.0]), np.array([-1.0, 1.0]), label="narrow",
        )
        widget.autoscale_view()
        ymin, ymax = widget._axes[0].get_ylim()
        # The wide trace was removed; view should fit the narrow one,
        # not the union of both.
        assert ymin > -10.0
        assert ymax < 10.0

    def test_enable_legend_creates_legend_when_labels_exist(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]), label="A")
        widget.enable_legend(visible=True)
        assert widget._axes[0].get_legend() is not None

    def test_disable_legend_removes_existing(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]), label="A")
        widget.enable_legend(visible=True)
        widget.enable_legend(visible=False)
        assert widget._axes[0].get_legend() is None

    def test_enable_grid_true(self, widget):
        widget.enable_grid(visible=True)
        # Major xaxis gridline visibility is the canonical check.
        gridlines = widget._axes[0].xaxis.get_gridlines()
        assert any(line.get_visible() for line in gridlines)

    def test_set_tick_params(self, widget):
        # Should not raise.
        widget.set_tick_params(axis="x", labelsize=14.0)


# ============================================================================
# Style preset
# ============================================================================

class TestStylePreset:

    def test_apply_style_preset_with_unknown_swallows_exception(self, widget, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            widget.apply_style_preset("not-a-real-style")
        # Documented graceful fallback: warning logged, no exception.
        assert any("not-a-real-style" in r.message or "style"
                   in r.message.lower() for r in caplog.records)

    def test_set_style_is_alias_for_apply_style_preset(self, widget):
        # Both methods call into pyplot.style.use under the same try block.
        widget.set_style("ggplot")  # Real style — must not raise.

    def test_apply_known_style_does_not_raise(self, widget):
        widget.apply_style_preset("ggplot")


# ============================================================================
# Config application
# ============================================================================

class TestApplyConfig:

    def test_apply_config_updates_attribute(self, widget):
        cfg = PlottingConfig()
        widget.apply_config(cfg)
        assert widget.config is cfg

    def test_apply_config_to_plot_does_not_raise(self, widget):
        widget.set_xlabel("x")
        widget.set_ylabel("y")
        widget.set_title("t")
        widget.add_trace(np.array([0.0]), np.array([0.0]), label="A")
        widget._apply_config_to_plot()

    def test_explicit_color_preserved_through_config(self, widget):
        trace_id = widget.add_trace(
            np.array([0.0]), np.array([0.0]),
            color="red",
        )
        before = widget._traces[trace_id]["line"].get_color()
        widget._apply_config_to_plot()
        # Explicit color must survive the config refresh.
        after = widget._traces[trace_id]["line"].get_color()
        assert after == before

    def test_explicit_linewidth_overridden_by_config(self, widget):
        trace_id = widget.add_trace(
            np.array([0.0]), np.array([0.0]),
            linewidth=4.0,
        )
        widget._apply_config_to_plot()
        # Contract: apply_config is the settings-dialog action; its single
        # Width control overrides every line globally, including traces whose
        # width was set explicitly at add_trace time. Per-call widths still
        # apply at draw time; only apply_config flattens them to the config.
        assert widget._traces[trace_id]["line"].get_linewidth() == 1.5

    def test_config_title_overrides_subplot_title(self, widget):
        widget.set_title("Page Title")
        widget.apply_config(PlottingConfig(title="Custom Title"))
        assert widget._get_active_ax().get_title() == "Custom Title"

    def test_config_title_none_keeps_page_title(self, widget):
        widget.set_title("Page Title")
        widget.apply_config(PlottingConfig(title=None))
        assert widget._get_active_ax().get_title() == "Page Title"


# ============================================================================
# Refresh + save + clear
# ============================================================================

class TestRefreshSaveClear:

    def test_refresh_emits_plot_updated(self, widget, qtbot):
        with qtbot.waitSignal(widget.plotUpdated, timeout=1000):
            widget.refresh()

    def test_save_figure_writes_to_disk(self, widget, tmp_path):
        widget.add_trace(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        out = tmp_path / "fig.png"
        widget.save_figure(str(out))
        assert out.exists()
        assert out.stat().st_size > 0

    def test_get_figure_returns_figure(self, widget):
        assert widget.get_figure() is widget.figure

    def test_get_axes_returns_axes(self, widget):
        assert widget.get_axes() is widget._axes[0]

    def test_clear_empties_traces(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]))
        widget.set_axis_series("dyn:Strain", "dyn:Stress")
        widget.clear()
        assert widget._traces == {}
        assert widget._axis_config == {}


# ============================================================================
# Data export
# ============================================================================

class TestExport:

    @pytest.fixture
    def asked(self, monkeypatch, tmp_path):
        """Answer the export's dialogs; returns what was shown."""
        shown = {"file_type": "CSV, visible range (*.csv)", "path": tmp_path / "out.csv",
                 "boxes": []}

        def choose(_parent, _title, suggested, filters):
            shown.update(suggested=suggested, filters=filters.split(";;"))
            return (str(shown["path"]), shown["file_type"]) if shown["path"] else ("", "")

        monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
        for kind in ("warning", "information"):
            monkeypatch.setattr(
                QMessageBox, kind,
                lambda _p, title, text, *a, _kind=kind: shown["boxes"].append((title, text)))
        monkeypatch.setitem(matplotlib.rcParams, "savefig.directory", str(tmp_path))
        return shown

    def test_the_toolbar_offers_it(self, widget, asked):
        widget.add_trace(np.array([0.0, 1.0]), np.array([0.0, 1.0]), label="a")
        action, = (a for a in widget.toolbar.actions() if a.text() == "CSV")
        action.trigger()
        assert list(pd.read_csv(asked["path"]).columns) == ["a | x", "a | y"]
        assert asked["boxes"] == []

    def test_bands_are_written_as_they_were_given(self, widget, tmp_path):
        x = np.array([0.0, 0.2, 0.1])
        widget.plot_traces([TraceSpec(
            x=x, y=x, label="a", uncertainty=(x - 1.0, x + 1.0),
            uncertainty_style={"label": "spread"})])
        assert widget.export_data(tmp_path / "out.csv") == []
        table = pd.read_csv(tmp_path / "out.csv")
        assert table["spread | x"].tolist() == [0.0, 0.2, 0.1]
        assert table["spread | y high"].tolist() == [1.0, 1.2, 1.1]

    def test_axes_a_page_made_itself_are_exported(self, widget, tmp_path):
        """The manufacturing preview replaces the widget's axes."""
        widget.figure.clear()
        for ax in widget.figure.subplots(1, 2):
            ax.imshow([[1.0, 2.0]])
        widget.export_data(tmp_path / "out.csv")
        assert "panel 2: map 1 | value" in pd.read_csv(tmp_path / "out.csv").columns

    def test_an_empty_plot_is_refused(self, widget, tmp_path):
        with pytest.raises(ValueError, match="no data"):
            widget.export_data(tmp_path / "out.csv")
        assert not (tmp_path / "out.csv").exists()

    def test_the_file_type_chooses_the_points(self, widget, asked):
        widget.add_trace(np.arange(10.0), np.arange(10.0), label="a")
        widget.set_xlim(2.5, 5.5)
        widget.open_export_dialog()
        assert len(pd.read_csv(asked["path"])) == 5
        asked["file_type"] = asked["filters"][1]
        widget.open_export_dialog()
        assert len(pd.read_csv(asked["path"])) == 10

    def test_the_title_suggests_the_name(self, widget, asked):
        widget.set_title("σ vs ε: DYNML-A356-0001 / run 2")
        widget.open_export_dialog()
        assert asked["suggested"].endswith("σ_vs_ε_DYNML-A356-0001_run_2.csv")

    def test_a_controlled_material_warns_and_goes_on(self, widget, asked):
        widget.add_trace(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        widget.controlled_materials = lambda: ["SecretAlloy"]
        widget.open_export_dialog()
        (title, text), = asked["boxes"]
        assert title == "Export-controlled material" and "SecretAlloy" in text
        assert asked["path"].exists()

    def test_cancelling_writes_nothing(self, widget, asked, tmp_path):
        widget.add_trace(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        asked["path"] = None
        widget.open_export_dialog()
        assert list(tmp_path.iterdir()) == [] and asked["boxes"] == []

    def test_a_file_that_cannot_be_written_is_shown(self, widget, asked, tmp_path):
        widget.add_trace(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        asked["path"] = tmp_path / "missing" / "out.csv"
        widget.open_export_dialog()
        assert asked["boxes"][0][0] == "Not exported"

    def test_what_is_left_out_is_named(self, widget, asked):
        widget.add_trace(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        widget.get_axes().scatter([0.5], [0.5])
        widget.open_export_dialog()
        assert "PathCollection" in asked["boxes"][0][1]


# ============================================================================
# Backwards-compat alias
# ============================================================================

class TestBackwardsCompatAlias:

    def test_data_series_plot_widget_is_matplotlib(self):
        # Documented alias for legacy import paths.
        assert DataSeriesPlotWidget is MatplotlibPlotWidget
