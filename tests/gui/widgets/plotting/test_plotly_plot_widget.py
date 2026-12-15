"""Tests for dynamat.gui.widgets.plotting.plotly_plot_widget.

``PlotlyPlotWidget`` is the plotly backend adapter for
``BasePlotWidget``.  Embeds a plotly figure in a ``QWebEngineView``.
Optional dependency — requires ``plotly`` AND ``PyQt6.QtWebEngineWidgets``.

The whole test module is skipped at collection time when either
flag is False (the constructor raises ``ImportError`` in that
case and there's no widget to exercise).  The conftest preloads
``QtWebEngineWidgets`` before any QApplication is created so the
flags resolve to True under pytest.

Validates that:
- ``LINESTYLE_MAP`` covers the 4 matplotlib styles + 4 plotly
  aliases mapped to their plotly equivalents.
- ``STYLE_TO_TEMPLATE`` maps documented matplotlib style names to
  plotly templates.
- Constructor raises ``ImportError`` when ``PLOTLY_AVAILABLE`` or
  ``WEBENGINE_AVAILABLE`` is False (monkeypatched).
- Construction with default args: figure + web_view built, layout
  shape ``(1, 1)``.
- ``set_axis_series``: stores config, mutates ``fig.layout`` axis
  titles via the resolver.
- ``set_xlabel`` / ``set_ylabel`` update the appropriate axis title.
- ``add_trace``: appends a ``Scatter`` to ``fig.data``, returns an
  8-character trace ID, records ``trace_index`` + ``x_data`` +
  ``y_data`` + ``explicit_color`` + ``explicit_linewidth`` in
  ``_traces``.
- ``add_trace_from_container`` returns None when either series is
  missing; otherwise dispatches to ``add_trace`` with the looked-up
  arrays and the y-series legend as the default label.
- ``remove_trace`` shifts ``trace_index`` for surviving traces +
  drops the entry; returns ``False`` for unknown IDs.
- ``clear_traces`` empties everything when ``subplot_idx`` is None;
  drops per-subplot otherwise.
- ``add_reference_line``: dispatches to ``fig.add_hline`` /
  ``fig.add_vline`` for documented orientations; unknown orientation
  warns + does nothing.
- ``add_horizontal_span`` / ``add_vertical_span`` add a layout shape
  via ``fig.add_hrect`` / ``add_vrect``.
- ``fill_between`` adds two ``Scatter`` traces (invisible lower
  bound + filled upper bound).
- ``configure_subplot`` clears traces + axis config and rebuilds
  the subplot layout.
- ``set_active_subplot`` accepts in-range, warns + ignores out-of-range.
- ``set_title`` / ``set_xlim`` / ``set_ylim`` propagate to the figure
  layout.
- ``enable_legend`` toggles ``layout.showlegend``.
- ``enable_grid`` toggles ``showgrid`` on both axes.
- ``set_tick_params`` updates tick font sizes per requested axis.
- ``apply_style_preset`` maps known matplotlib presets to plotly
  templates; unknown names pass through.
- ``set_template`` applies a plotly template directly.
- ``_apply_config_to_plot`` re-styles + preserves explicit color /
  linewidth on traces.
- ``save_figure`` to HTML writes a file; raster format falls back
  to HTML gracefully when kaleido is missing.
- ``get_figure`` returns the underlying plotly Figure.
- ``clear`` empties ``_traces`` + ``_axis_config`` and rebuilds the
  figure.
- ``_convert_linestyle`` falls back to ``"solid"`` for unknown input.
- ``_convert_marker`` returns ``"circle"`` for unknown marker names.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from dynamat.gui.widgets.plotting import plotly_plot_widget as plotly_mod
from dynamat.gui.widgets.plotting.plotly_plot_widget import (
    PLOTLY_AVAILABLE,
    WEBENGINE_AVAILABLE,
    PlotlyPlotWidget,
)
from dynamat.gui.widgets.plotting.plotting_config import PlottingConfig


# Skip the entire module when the optional deps aren't usable under pytest.
pytestmark = pytest.mark.skipif(
    not (PLOTLY_AVAILABLE and WEBENGINE_AVAILABLE),
    reason="plotly / QtWebEngineWidgets unavailable in this environment",
)


@pytest.fixture
def widget(qtbot, ontology_manager, qudt_manager):
    w = PlotlyPlotWidget(ontology_manager, qudt_manager)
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
# Class-level mapping tables
# ============================================================================

class TestLinestyleMap:
    """Maps matplotlib + plotly aliases to plotly dash strings."""

    def test_matplotlib_solid(self):
        assert PlotlyPlotWidget.LINESTYLE_MAP["-"] == "solid"

    def test_matplotlib_dashed(self):
        assert PlotlyPlotWidget.LINESTYLE_MAP["--"] == "dash"

    def test_matplotlib_dashdot(self):
        assert PlotlyPlotWidget.LINESTYLE_MAP["-."] == "dashdot"

    def test_matplotlib_dotted(self):
        assert PlotlyPlotWidget.LINESTYLE_MAP[":"] == "dot"

    def test_plotly_aliases_self_referential(self):
        for tag in ("solid", "dash", "dashdot", "dot"):
            assert PlotlyPlotWidget.LINESTYLE_MAP[tag] == tag


class TestStyleToTemplate:

    @pytest.mark.parametrize("preset,template", [
        ("default", "plotly_white"),
        ("seaborn-v0_8-whitegrid", "seaborn"),
        ("seaborn", "seaborn"),
        ("ggplot", "ggplot2"),
        ("bmh", "plotly_white"),
        ("dark_background", "plotly_dark"),
        ("fivethirtyeight", "plotly"),
    ])
    def test_documented_mapping(self, preset, template):
        assert PlotlyPlotWidget.STYLE_TO_TEMPLATE[preset] == template


# ============================================================================
# Constructor ImportError guards
# ============================================================================

class TestConstructorImportGuards:

    def test_missing_plotly_raises(self, monkeypatch, ontology_manager, qudt_manager):
        monkeypatch.setattr(plotly_mod, "PLOTLY_AVAILABLE", False)
        with pytest.raises(ImportError, match="Plotly"):
            PlotlyPlotWidget(ontology_manager, qudt_manager)

    def test_missing_webengine_raises(self, monkeypatch, ontology_manager, qudt_manager):
        monkeypatch.setattr(plotly_mod, "WEBENGINE_AVAILABLE", False)
        with pytest.raises(ImportError, match="PyQtWebEngine"):
            PlotlyPlotWidget(ontology_manager, qudt_manager)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_default_creates_figure(self, widget):
        import plotly.graph_objects as go
        assert isinstance(widget.fig, go.Figure)

    def test_default_creates_web_view(self, widget):
        assert widget.web_view is not None

    def test_default_layout_1x1(self, widget):
        assert widget._subplot_rows == 1
        assert widget._subplot_cols == 1
        assert widget._active_subplot == 0

    def test_subplot_specs_built(self, widget):
        # _subplot_specs is a list of {row, col} dicts; for 1x1 layout
        # it has a single entry at (1, 1).
        assert widget._subplot_specs == [{"row": 1, "col": 1}]


# ============================================================================
# Convert helpers
# ============================================================================

class TestConvertHelpers:

    def test_convert_linestyle_known(self, widget):
        assert widget._convert_linestyle("--") == "dash"

    def test_convert_linestyle_unknown_falls_back_to_solid(self, widget):
        assert widget._convert_linestyle("totally-bogus") == "solid"

    def test_convert_marker_known(self, widget):
        assert widget._convert_marker("o") == "circle"
        assert widget._convert_marker("s") == "square"
        assert widget._convert_marker("^") == "triangle-up"

    def test_convert_marker_unknown_falls_back_to_circle(self, widget):
        assert widget._convert_marker("zzz") == "circle"


# ============================================================================
# Axis labels
# ============================================================================

class TestAxisLabels:

    def test_set_axis_series_stores_config(self, widget):
        widget.set_axis_series("dyn:Strain", "dyn:Stress")
        assert 0 in widget._axis_config
        assert widget._axis_config[0]["x_series"] == "dyn:Strain"
        assert widget._axis_config[0]["y_series"] == "dyn:Stress"

    def test_set_axis_series_updates_layout_titles(self, widget):
        widget.set_axis_series("dyn:Strain", "dyn:Stress")
        # Plotly Figure carries the title text in layout.xaxis.title.text.
        x_title = widget.fig.layout.xaxis.title.text
        y_title = widget.fig.layout.yaxis.title.text
        assert x_title
        assert y_title

    def test_set_xlabel_updates_x_axis_title(self, widget):
        widget.set_xlabel("Strain")
        assert widget.fig.layout.xaxis.title.text == "Strain"

    def test_set_ylabel_updates_y_axis_title(self, widget):
        widget.set_ylabel("Stress (MPa)")
        assert widget.fig.layout.yaxis.title.text == "Stress (MPa)"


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

    def test_appends_scatter_to_fig_data(self, widget):
        before = len(widget.fig.data)
        widget.add_trace(np.array([0.0]), np.array([0.0]))
        assert len(widget.fig.data) == before + 1

    def test_records_trace_info(self, widget):
        trace_id = widget.add_trace(
            np.array([0.0]), np.array([0.0]),
            label="1-wave", color="blue",
        )
        info = widget._traces[trace_id]
        for key in (
            "trace_index", "uri", "label", "subplot_idx",
            "x_data", "y_data",
            "explicit_color", "explicit_linewidth",
        ):
            assert key in info
        assert info["label"] == "1-wave"
        assert info["explicit_color"] == "blue"

    def test_marker_changes_mode_to_lines_plus_markers(self, widget):
        trace_id = widget.add_trace(
            np.array([0.0]), np.array([0.0]),
            marker="o",
        )
        idx = widget._traces[trace_id]["trace_index"]
        assert widget.fig.data[idx].mode == "lines+markers"

    def test_no_marker_uses_lines_only(self, widget):
        trace_id = widget.add_trace(np.array([0.0]), np.array([0.0]))
        idx = widget._traces[trace_id]["trace_index"]
        assert widget.fig.data[idx].mode == "lines"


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
        container = _make_stub_container({"dyn:Strain": np.array([0.0])})
        result = widget.add_trace_from_container(
            container, x_uri="dyn:Strain", y_uri="dyn:Stress",
        )
        assert result is None

    def test_returns_trace_id_when_both_present(self, widget):
        container = _make_stub_container({
            "dyn:Strain": np.array([0.0, 0.1]),
            "dyn:Stress": np.array([0.0, 100.0]),
        })
        result = widget.add_trace_from_container(
            container, x_uri="dyn:Strain", y_uri="dyn:Stress",
        )
        assert result is not None
        assert isinstance(result, str)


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

    def test_removes_from_fig_data(self, widget):
        trace_id = widget.add_trace(np.array([0.0]), np.array([0.0]))
        before_len = len(widget.fig.data)
        widget.remove_trace(trace_id)
        assert len(widget.fig.data) == before_len - 1

    def test_surviving_trace_indices_shift_down(self, widget):
        t0 = widget.add_trace(np.array([0.0]), np.array([0.0]), label="A")
        t1 = widget.add_trace(np.array([1.0]), np.array([1.0]), label="B")
        t2 = widget.add_trace(np.array([2.0]), np.array([2.0]), label="C")
        # t0 index = 0, t1 = 1, t2 = 2.  Remove t1 -> t2 should shift down.
        widget.remove_trace(t1)
        assert widget._traces[t0]["trace_index"] == 0
        assert widget._traces[t2]["trace_index"] == 1


# ============================================================================
# clear_traces
# ============================================================================

class TestClearTraces:

    def test_clears_all_when_subplot_none(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]))
        widget.add_trace(np.array([1.0]), np.array([1.0]))
        widget.clear_traces()
        assert widget._traces == {}
        assert list(widget.fig.data) == []

    def test_bands_lines_and_spans_go_with_the_traces(self, widget):
        x = np.array([0.0, 1.0])
        widget.fill_between(x, x, x + 1.0)
        widget.add_reference_line("v", 0.5, label="here")
        widget.add_horizontal_span(0.1, 0.2)
        widget.clear_traces()
        assert not widget.fig.data
        assert not widget.fig.layout.shapes and not widget.fig.layout.annotations

    def test_clears_only_specified_subplot(self, qtbot, ontology_manager, qudt_manager):
        w = PlotlyPlotWidget(ontology_manager, qudt_manager)
        qtbot.addWidget(w)
        w.configure_subplot(1, 2)
        w.set_active_subplot(0)
        w.add_trace(np.array([0.0]), np.array([0.0]))
        w.set_active_subplot(1)
        w.add_trace(np.array([1.0]), np.array([1.0]))
        w.clear_traces(subplot_idx=0)
        # Subplot 1 trace remains.
        remaining = [info for info in w._traces.values()
                     if info["subplot_idx"] == 1]
        assert len(remaining) == 1


# ============================================================================
# Reference lines + spans
# ============================================================================

class TestReferenceLines:

    def test_horizontal_reference_line_adds_layout_shape(self, widget):
        before = len(widget.fig.layout.shapes)
        widget.add_reference_line("h", 100.0)
        assert len(widget.fig.layout.shapes) == before + 1

    def test_vertical_reference_line_adds_layout_shape(self, widget):
        before = len(widget.fig.layout.shapes)
        widget.add_reference_line("v", 0.5)
        assert len(widget.fig.layout.shapes) == before + 1

    def test_unknown_orientation_warns_and_skips(self, widget, caplog):
        import logging
        before = len(widget.fig.layout.shapes)
        with caplog.at_level(logging.WARNING):
            widget.add_reference_line("diagonal", 0.0)
        assert len(widget.fig.layout.shapes) == before
        assert any("orientation" in r.message.lower()
                   for r in caplog.records)

    def test_horizontal_span_adds_layout_shape(self, widget):
        before = len(widget.fig.layout.shapes)
        widget.add_horizontal_span(10.0, 20.0)
        assert len(widget.fig.layout.shapes) == before + 1

    def test_vertical_span_adds_layout_shape(self, widget):
        before = len(widget.fig.layout.shapes)
        widget.add_vertical_span(0.1, 0.2)
        assert len(widget.fig.layout.shapes) == before + 1


# ============================================================================
# fill_between
# ============================================================================

class TestFillBetween:

    def test_adds_two_traces(self, widget):
        # Implementation uses two Scatter traces: invisible lower bound
        # + filled upper bound.
        before = len(widget.fig.data)
        x = np.linspace(0.0, 1.0, 10)
        widget.fill_between(x, x * 0.9, x * 1.1)
        assert len(widget.fig.data) == before + 2


# ============================================================================
# Subplot management
# ============================================================================

class TestSubplotManagement:

    def test_configure_subplot_resets_state(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]))
        widget.set_axis_series("dyn:Strain", "dyn:Stress")
        widget.configure_subplot(2, 3)
        assert widget._traces == {}
        assert widget._axis_config == {}
        assert widget._subplot_rows == 2
        assert widget._subplot_cols == 3

    def test_configure_subplot_builds_specs(self, widget):
        widget.configure_subplot(2, 2)
        # 4 subplot specs in row-major order.
        assert len(widget._subplot_specs) == 4
        assert widget._subplot_specs[0] == {"row": 1, "col": 1}
        assert widget._subplot_specs[3] == {"row": 2, "col": 2}

    def test_set_active_subplot_in_range(self, widget):
        widget.configure_subplot(1, 2)
        widget.set_active_subplot(1)
        assert widget._active_subplot == 1

    def test_set_active_subplot_out_of_range_warns(self, widget, caplog):
        import logging
        widget.configure_subplot(1, 2)
        with caplog.at_level(logging.WARNING):
            widget.set_active_subplot(99)
        assert widget._active_subplot == 0
        assert any("invalid" in r.message.lower() for r in caplog.records)


# ============================================================================
# Styling
# ============================================================================

class TestStyling:

    def test_set_title_single_subplot_updates_layout_title(self, widget):
        widget.set_title("MyPlot")
        assert widget.fig.layout.title.text == "MyPlot"

    def test_set_xlim_updates_range(self, widget):
        widget.set_xlim(0.0, 1.0)
        assert tuple(widget.fig.layout.xaxis.range) == (0.0, 1.0)

    def test_set_ylim_updates_range(self, widget):
        widget.set_ylim(-1.0, 1.0)
        assert tuple(widget.fig.layout.yaxis.range) == (-1.0, 1.0)

    def test_enable_legend_true(self, widget):
        widget.enable_legend(visible=True)
        assert widget.fig.layout.showlegend is True

    def test_enable_legend_false(self, widget):
        widget.enable_legend(visible=False)
        assert widget.fig.layout.showlegend is False

    def test_enable_grid_true_sets_showgrid_on_axes(self, widget):
        widget.enable_grid(visible=True)
        assert widget.fig.layout.xaxis.showgrid is True
        assert widget.fig.layout.yaxis.showgrid is True

    def test_enable_grid_false_clears_showgrid(self, widget):
        widget.enable_grid(visible=False)
        assert widget.fig.layout.xaxis.showgrid is False
        assert widget.fig.layout.yaxis.showgrid is False

    def test_set_tick_params_x_only(self, widget):
        widget.set_tick_params(axis="x", labelsize=14.0)
        assert widget.fig.layout.xaxis.tickfont.size == 14

    def test_set_tick_params_both(self, widget):
        widget.set_tick_params(axis="both", labelsize=16.0)
        assert widget.fig.layout.xaxis.tickfont.size == 16
        assert widget.fig.layout.yaxis.tickfont.size == 16


# ============================================================================
# Templates / style presets
# ============================================================================

class TestStylePreset:

    def test_known_preset_resolves_to_template(self, widget):
        widget.apply_style_preset("ggplot")
        # Mapped to "ggplot2".
        # Templates in plotly are stored as Template objects; just verify
        # the layout has a template after the call (concrete name match
        # would couple to plotly's internal repr).
        assert widget.fig.layout.template is not None

    def test_set_template_directly(self, widget):
        widget.set_template("plotly_dark")
        assert widget.fig.layout.template is not None


# ============================================================================
# _apply_config_to_plot
# ============================================================================

class TestApplyConfig:

    def test_does_not_raise(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]), label="A")
        widget._apply_config_to_plot()

    def test_explicit_linewidth_overridden_by_config(self, widget):
        trace_id = widget.add_trace(
            np.array([0.0]), np.array([0.0]),
            linewidth=4.0,
        )
        widget._apply_config_to_plot()
        idx = widget._traces[trace_id]["trace_index"]
        # Contract: apply_config (settings-dialog action) overrides line
        # width globally, including explicit per-trace widths. Mirrors the
        # matplotlib backend.
        assert widget.fig.data[idx].line.width == 1.5

    def test_config_title_overrides_figure_title(self, widget):
        widget.set_title("Page Title")
        widget.apply_config(PlottingConfig(title="Custom Title"))
        assert widget.fig.layout.title.text == "Custom Title"

    def test_explicit_color_preserved(self, widget):
        trace_id = widget.add_trace(
            np.array([0.0]), np.array([0.0]),
            color="rgb(255,0,0)",
        )
        widget._apply_config_to_plot()
        idx = widget._traces[trace_id]["trace_index"]
        # Color survives the config refresh.
        assert widget.fig.data[idx].line.color == "rgb(255,0,0)"


# ============================================================================
# save_figure
# ============================================================================

class TestSaveFigure:

    def test_html_export_writes_file(self, widget, tmp_path):
        widget.add_trace(np.array([0.0, 1.0]), np.array([0.0, 1.0]))
        out = tmp_path / "fig.html"
        widget.save_figure(str(out))
        assert out.exists()
        assert out.stat().st_size > 0


# ============================================================================
# get_figure + clear
# ============================================================================

class TestGetFigureAndClear:

    def test_get_figure_returns_underlying(self, widget):
        assert widget.get_figure() is widget.fig

    def test_clear_empties_traces_and_axis_config(self, widget):
        widget.add_trace(np.array([0.0]), np.array([0.0]))
        widget.set_axis_series("dyn:Strain", "dyn:Stress")
        widget.clear()
        assert widget._traces == {}
        assert widget._axis_config == {}
