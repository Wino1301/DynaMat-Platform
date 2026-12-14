"""Tests for dynamat.gui.widgets.plotting.figure_export.

``read_figure`` turns what a matplotlib figure shows into named columns,
``FigureTable.write_csv`` writes them.  Plain figures suffice; the widget
side (button, dialog, warning) is in ``test_matplotlib_plot_widget.py``.

Validates that:
- a trace gives its own x and y under ``<label> | <axis label>``; traces
  of different length, unlabelled ones and repeated labels all stay apart;
- zoomed in, only the part in view is written: the line still reaches the
  edges, a segment that crosses the view between two points outside it is
  kept, and pieces that do not follow each other are separated by NaN;
  ``visible_only=False`` writes every point;
- points without a line keep no neighbour outside the view;
- a band gives x, low and high as drawn, also where x turns back; without
  a label it is named after the trace inside it; one whose arrays are
  unknown gives its outline;
- reference lines and spans end at the axis limits, on log axes too, and
  one out of view is left out;
- ``pcolormesh`` cells get the x and y they were drawn with, on an uneven
  grid too; ``imshow`` cells follow the origin; both take tick names and
  the colorbar's label, and the colorbar is no panel of its own;
- bars give tick names or edges, value and the ends of the error bars,
  without the caps showing up as traces;
- several panels are told apart, and hidden axes and artists left out;
- artists without a column form are reported, an empty figure gives an
  empty table;
- the CSV reads back with pandas to the same columns, keeps the Greek
  letters and starts with the byte-order mark Excel needs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dynamat.gui.widgets.plotting.figure_export import read_figure


@pytest.fixture
def fig():
    figure = Figure()
    FigureCanvasAgg(figure)
    return figure


@pytest.fixture
def ax(fig):
    axes = fig.add_subplot()
    axes.set_xlabel("Strain")
    axes.set_ylabel("Stress (MPa)")
    return axes


# ============================================================================
# Traces
# ============================================================================

class TestTraces:

    def test_each_trace_has_its_own_columns(self, fig, ax):
        ax.plot([0.0, 0.1, 0.2], [0.0, 10.0, 20.0], label="1-wave")
        ax.plot([0.0, 0.2], [1.0, 2.0], label="3-wave")
        columns = read_figure(fig).columns
        assert list(columns) == [
            "1-wave | Strain", "1-wave | Stress (MPa)",
            "3-wave | Strain", "3-wave | Stress (MPa)",
        ]
        assert columns["1-wave | Stress (MPa)"].tolist() == [0.0, 10.0, 20.0]
        assert columns["3-wave | Strain"].tolist() == [0.0, 0.2]

    def test_unlabelled_and_repeated_labels_stay_apart(self, fig, ax):
        for label in (None, None, "run", "run"):
            ax.plot([0.0, 1.0], [0.0, 1.0], label=label)
        names = [header.split(" | ")[0] for header in read_figure(fig).columns]
        assert names[::2] == ["trace 1", "trace 2", "run", "run (2)"]

    def test_axes_without_labels_fall_back_to_x_and_y(self, fig):
        fig.add_subplot().plot([0.0, 1.0], [0.0, 1.0], label="a")
        assert list(read_figure(fig).columns) == ["a | x", "a | y"]

    def test_hidden_lines_are_left_out(self, fig, ax):
        line, = ax.plot([0.0, 1.0], [0.0, 1.0])
        line.set_visible(False)
        assert read_figure(fig).columns == {}

    def test_an_empty_figure_gives_an_empty_table(self, fig, ax):
        table = read_figure(fig)
        assert table.columns == {} and table.skipped == []


class TestVisibleRange:

    def test_zoom_keeps_the_view_and_the_point_beyond_each_edge(self, fig, ax):
        ax.plot(np.arange(10.0), np.arange(10.0), label="a")
        ax.set_xlim(2.5, 5.5)
        assert read_figure(fig).columns["a | Strain"].tolist() == [2, 3, 4, 5, 6]
        everything = read_figure(fig, visible_only=False).columns
        assert everything["a | Strain"].tolist() == list(range(10))

    def test_a_segment_crossing_the_view_is_kept(self, fig, ax):
        # No point in view, but the line runs right through it.
        ax.plot([0.0, 10.0], [0.0, 10.0], label="a")
        ax.set(xlim=(4.0, 6.0), ylim=(4.0, 6.0))
        assert read_figure(fig).columns["a | Strain"].tolist() == [0.0, 10.0]

    def test_pieces_are_separated_by_a_blank_row(self, fig, ax):
        # Leaves through the top for several points, then comes back.
        ax.plot(np.arange(8.0), [0, 1, 9, 9, 9, 9, 1, 0], label="a")
        ax.set(xlim=(0.0, 7.0), ylim=(0.0, 2.0))
        x = read_figure(fig).columns["a | Strain"]
        np.testing.assert_array_equal(x, [0, 1, 2, np.nan, 5, 6, 7])

    def test_a_trace_out_of_view_is_left_out(self, fig, ax):
        ax.plot([0.0, 1.0], [0.0, 1.0], label="far")
        ax.plot([5.0, 6.0], [0.0, 1.0], label="near")
        ax.set_xlim(4.5, 6.5)
        assert {h.split(" | ")[0] for h in read_figure(fig).columns} == {"near"}

    def test_gaps_in_the_data_stay_gaps(self, fig, ax):
        ax.plot([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, np.nan, 1.0, 0.0], label="a")
        y = read_figure(fig).columns["a | Stress (MPa)"]
        np.testing.assert_array_equal(y, [0, 1, np.nan, 1, 0])

    def test_points_without_a_line_keep_no_neighbours(self, fig, ax):
        ax.plot(np.arange(6.0), np.zeros(6), "o", label="a")
        ax.set_xlim(1.5, 3.5)
        assert read_figure(fig).columns["a | Strain"].tolist() == [2.0, 3.0]

    def test_an_inverted_axis_counts_the_same(self, fig, ax):
        ax.plot(np.arange(10.0), np.arange(10.0), label="a")
        ax.set_xlim(5.5, 2.5)
        assert read_figure(fig).columns["a | Strain"].tolist() == [2, 3, 4, 5, 6]


# ============================================================================
# Bands, reference lines, spans
# ============================================================================

class TestBandsAndLines:

    def test_a_band_keeps_its_arrays_where_x_turns_back(self, fig, ax):
        # Unloading: the strain decreases again.
        x = np.array([0.0, 0.1, 0.2, 0.1])
        low, high = np.array([0.0, 1.0, 2.0, 0.5]), np.array([0.0, 3.0, 4.0, 1.5])
        band = ax.fill_between(x, low, high, label="spread")
        columns = read_figure(fig, {band: (x, low, high)}).columns
        assert list(columns) == [
            "spread | Strain", "spread | Stress (MPa) low", "spread | Stress (MPa) high"]
        np.testing.assert_array_equal(columns["spread | Strain"], x)
        np.testing.assert_array_equal(columns["spread | Stress (MPa) high"], high)

    def test_an_unlabelled_band_is_named_after_its_trace(self, fig, ax):
        x = np.linspace(0.0, 1.0, 4)
        bands = {}
        for label, offset in (("A", 0.0), ("B", 5.0)):
            y = x + offset
            ax.plot(x, y, label=label)
            bands[ax.fill_between(x, y - 0.1, y + 0.1)] = (x, y - 0.1, y + 0.1)
        # Holds both traces, so it belongs to neither.
        bands[ax.fill_between(x, 0 * x - 9.0, 0 * x + 9.0)] = (x, 0 * x - 9.0, 0 * x + 9.0)
        names = [h.split(" | ")[0] for h in read_figure(fig, bands).columns]
        assert list(dict.fromkeys(names)) == ["A", "B", "A band", "B band", "band 1"]

    def test_masked_points_of_a_band_stay_blank(self, fig, ax):
        x = np.arange(3.0)
        high = np.ma.masked_array([1.0, 99.0, 1.0], mask=[False, True, False])
        band = ax.fill_between(x, 0.0 * x, high, label="b")
        columns = read_figure(fig, {band: (x, 0.0 * x, high)}, visible_only=False).columns
        np.testing.assert_array_equal(
            columns["b | Stress (MPa) high"], [1.0, np.nan, 1.0])

    def test_an_unknown_filled_area_gives_its_outline(self, fig, ax):
        ax.fill_betweenx([0.0, 4.0], 0.05, 0.95)
        columns = read_figure(fig).columns
        assert list(columns) == ["area 1 | Strain", "area 1 | Stress (MPa)"]
        assert set(columns["area 1 | Strain"]) == {0.05, 0.95}

    @pytest.mark.parametrize("scale", ["linear", "log"])
    def test_reference_lines_end_at_the_limits(self, fig, ax, scale):
        ax.set(xscale=scale, yscale=scale)
        ax.set(xlim=(1.0, 1000.0), ylim=(0.5, 50.0))
        ax.axvline(30.0)
        ax.axhline(5.0, label="Yield")
        columns = read_figure(fig).columns
        assert columns["x = 30 | Strain"].tolist() == [30.0, 30.0]
        assert columns["x = 30 | Stress (MPa)"] == pytest.approx([0.5, 50.0])
        assert columns["Yield | Strain"] == pytest.approx([1.0, 1000.0])
        assert columns["Yield | Stress (MPa)"].tolist() == [5.0, 5.0]

    def test_a_reference_line_out_of_view_is_left_out(self, fig, ax):
        ax.axvline(30.0)
        ax.set_xlim(0.0, 1.0)
        assert read_figure(fig).columns == {}

    def test_spans_read_like_bands(self, fig, ax):
        ax.set(xlim=(0.0, 1.0), ylim=(0.0, 10.0))
        ax.axvspan(0.2, 0.4)
        ax.axhspan(2.0, 3.0)
        columns = read_figure(fig).columns
        upright = "shaded x = 0.2 to 0.4"
        assert columns[f"{upright} | Strain"] == pytest.approx([0.2, 0.4])
        assert columns[f"{upright} | Stress (MPa) low"] == pytest.approx([0.0, 0.0])
        assert columns[f"{upright} | Stress (MPa) high"] == pytest.approx([10.0, 10.0])
        level = "shaded y = 2 to 3"
        assert columns[f"{level} | Strain"] == pytest.approx([0.0, 1.0])
        assert columns[f"{level} | Stress (MPa) high"] == pytest.approx([3.0, 3.0])


# ============================================================================
# Heatmaps
# ============================================================================

class TestHeatmaps:

    def test_pcolormesh_gives_back_an_uneven_grid(self, fig, ax):
        """The OOD page's residual heatmap: log-spaced rates, log x axis."""
        rates = np.geomspace(1.0, 1e4, 13)
        strains = np.array([0.0, 0.05, 0.2, 0.5])
        values = np.arange(52.0).reshape(4, 13)
        values[1, 2] = np.nan
        mesh = ax.pcolormesh(rates, strains, values, shading="auto")
        ax.set_xscale("log")
        ax.set_title("Residual")
        fig.colorbar(mesh, ax=ax, label="MPa")
        columns = read_figure(fig).columns
        assert list(columns) == [
            "Residual | Strain", "Residual | Stress (MPa)", "Residual | MPa"]
        assert columns["Residual | Strain"] == pytest.approx(np.tile(rates, 4))
        assert columns["Residual | Stress (MPa)"] == pytest.approx(
            np.repeat(strains, 13), abs=1e-12)
        np.testing.assert_array_equal(columns["Residual | MPa"], values.ravel())

    def test_cells_given_by_their_edges_use_their_middles(self, fig, ax):
        ax.pcolormesh([0.0, 1.0, 10.0], [0.0, 1.0], [[1.0, 2.0]], shading="flat")
        assert read_figure(fig).columns["map 1 | Strain"].tolist() == [0.5, 5.5]

    def test_a_matrix_takes_the_names_on_its_ticks(self, fig, ax):
        """The correlation matrices: imshow with the parameter names."""
        image = ax.imshow([[1.0, -0.5], [-0.5, 1.0]])
        ax.set(xlabel="", ylabel="")
        ax.set_xticks([0, 1], ["A", "B"])
        ax.set_yticks([0, 1], ["A", "B"])
        fig.colorbar(image, ax=ax).set_label("Correlation")
        columns = read_figure(fig).columns
        assert columns["map 1 | x"].tolist() == ["A", "B", "A", "B"]
        assert columns["map 1 | y"].tolist() == ["A", "A", "B", "B"]
        assert columns["map 1 | Correlation"].tolist() == [1.0, -0.5, -0.5, 1.0]

    @pytest.mark.parametrize("origin", ["upper", "lower"])
    def test_imshow_rows_follow_the_origin(self, fig, ax, origin):
        ax.imshow([[1.0, 2.0], [3.0, 4.0]], origin=origin)
        columns = read_figure(fig).columns
        # Without an extent row 0 is y = 0 either way; only the view flips.
        assert columns["map 1 | Stress (MPa)"].tolist() == [0.0, 0.0, 1.0, 1.0]
        assert columns["map 1 | value"].tolist() == [1.0, 2.0, 3.0, 4.0]

    def test_zoom_keeps_the_cells_partly_in_view(self, fig, ax):
        ax.imshow(np.arange(16.0).reshape(4, 4))
        ax.set(xlim=(0.6, 1.4), ylim=(1.6, -0.4))
        columns = read_figure(fig).columns
        assert columns["map 1 | value"].tolist() == [1.0, 5.0, 9.0]

    def test_a_colour_picture_is_reported(self, fig, ax):
        ax.imshow(np.zeros((2, 2, 3)))
        table = read_figure(fig)
        assert table.columns == {} and table.skipped == ["picture"]


# ============================================================================
# Bars
# ============================================================================

class TestBars:

    def test_a_histogram_gives_bin_edges_and_counts(self, fig, ax):
        """The assessor's adequacy histogram."""
        ax.hist([0.1, 0.2, 0.9], bins=2, range=(0.0, 1.0))
        columns = read_figure(fig).columns
        assert columns["bars | Strain from"] == pytest.approx([0.0, 0.5])
        assert columns["bars | Strain to"] == pytest.approx([0.5, 1.0])
        assert columns["bars | Stress (MPa)"].tolist() == [2.0, 1.0]

    def test_named_bars_with_errors(self, fig, ax):
        """The parameter-uncertainty chart: barh, names on the y ticks."""
        ax.set(xlabel="Position", ylabel="", title="Parameters")
        ax.barh([0, 1], [0.3, 0.6], xerr=[0.1, 0.2], capsize=4)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["A", "B"])
        table = read_figure(fig)
        assert list(table.columns) == [
            "Parameters | y", "Parameters | Position",
            "Parameters | Position low", "Parameters | Position high"]
        assert table.columns["Parameters | y"].tolist() == ["A", "B"]
        assert table.columns["Parameters | Position"] == pytest.approx([0.3, 0.6])
        assert table.columns["Parameters | Position low"] == pytest.approx([0.2, 0.4])
        assert table.columns["Parameters | Position high"] == pytest.approx([0.4, 0.8])
        assert table.skipped == []

    def test_zoom_keeps_the_bars_in_view(self, fig, ax):
        ax.bar([0, 1, 2], [1.0, 2.0, 3.0], width=0.8)
        ax.set_xlim(0.5, 1.5)
        assert read_figure(fig).columns["bars | Stress (MPa)"].tolist() == [2.0]


# ============================================================================
# Panels and the file
# ============================================================================

class TestPanels:

    def test_panels_are_numbered_and_hidden_ones_left_out(self, fig):
        for axes, visible in zip(fig.subplots(1, 3), (True, False, True)):
            axes.plot([0.0, 1.0], [0.0, 1.0], label="a")
            axes.set_visible(visible)
        assert [h for h in read_figure(fig).columns if h.endswith("x")] == [
            "panel 1: a | x", "panel 2: a | x"]

    def test_an_artist_without_columns_is_reported(self, fig, ax):
        ax.plot([0.0, 1.0], [0.0, 1.0], label="a")
        ax.scatter([0.5], [0.5])
        table = read_figure(fig)
        assert len(table.columns) == 2 and table.skipped == ["PathCollection"]


class TestWriteCSV:

    def test_reads_back_to_the_same_columns(self, fig, ax, tmp_path):
        x = np.linspace(0.0, 1.0, 7) / 3.0
        ax.set_ylabel("σ (MPa)")
        ax.plot(x, x ** 2, label="long")
        ax.plot([0.0, 0.1], [1.0, 2.0], label="short, of 2")
        table = read_figure(fig)
        path = tmp_path / "plot.csv"
        table.write_csv(path)
        assert path.read_bytes().startswith(b"\xef\xbb\xbf")
        back = pd.read_csv(path)
        assert list(back.columns) == list(table.columns)
        for header, values in table.columns.items():
            assert back[header].dropna().to_numpy() == pytest.approx(values, rel=1e-9)
