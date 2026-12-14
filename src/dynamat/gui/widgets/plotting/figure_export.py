"""
The data a matplotlib figure shows, as a CSV table.

Role
----
Turns the current state of a plot into a table from which the same graph
can be drawn elsewhere: in a short script, a spreadsheet, or the source
data a publisher asks for.  It reads the figure's own artists, not the
traces a widget tracks, because several pages draw heatmaps, bars and
lines straight on the axes, and the toolbar can zoom and edit a plot
after it was drawn.

Every series has its own columns, named ``<series> | <axis label>``, since
the traces of a plot need not share their x values:

- a trace or a reference line: x, y;
- an uncertainty band or a shaded span: x, y low, y high;
- a bar chart: the name or the edges of each bar, its value, and the ends
  of its error bar;
- a heatmap: x, y and value, one row per cell;
- any other filled area: the x, y of its outline.

A blank row inside a trace is a break in its line.

Ontology Terms
--------------
None: the axis labels are read from the figure, already resolved.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.matplotlib_plot_widget` — offers the
  export in its toolbar and keeps the arrays of the bands it draws
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.collections import PolyCollection, QuadMesh
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedFormatter, FuncFormatter
from matplotlib.transforms import Transform

#: x, lower and upper y of a band.
Band = tuple[np.ndarray, np.ndarray, np.ndarray]
#: Columns of one series: (axis label, values).
Columns = list[tuple[str, np.ndarray]]

#: Label matplotlib gives the axes it makes for a colorbar.
_COLORBAR_LABEL = "<colorbar>"
#: Significant digits written; enough for a 0.1 us step on a 100 s clock.
_FLOAT_FORMAT = "%.10g"
#: Decimals to which a tick and the bar or cell it names must agree.
_TICK_DECIMALS = 6


@dataclass(frozen=True)
class FigureTable:
    """What a figure shows, column by column.

    Attributes
    ----------
    columns : dict of str to numpy.ndarray
        Values by header, in drawing order; the lengths differ.
    skipped : list of str
        Kinds of artists on the plot that have no column form here.
    """

    columns: dict[str, np.ndarray] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)

    def write_csv(self, path: str | Path) -> None:
        """Write the columns side by side to *path*.

        UTF-8 with a byte-order mark: without it Excel misreads the Greek
        letters of the axis labels.
        """
        # Deferred: pandas is not needed to draw a plot.
        import pandas as pd

        pd.DataFrame(
            {header: pd.Series(values) for header, values in self.columns.items()}
        ).to_csv(path, index=False, float_format=_FLOAT_FORMAT, encoding="utf-8-sig")


def read_figure(
    figure: Figure,
    bands: Mapping[Artist, Band] | None = None,
    *,
    visible_only: bool = True,
) -> FigureTable:
    """
    Read the data *figure* shows.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        The figure, as it stands.
    bands : mapping of Artist to (x, low, high), optional
        Arrays of the figure's ``fill_between`` artists.  matplotlib keeps
        only the outline of a band, so one that is missing here is written
        as an outline.
    visible_only : bool, optional
        Only what lies within the axis limits (default).  A line keeps the
        point beyond each edge, so that it still reaches the edge.

    Returns
    -------
    FigureTable
        Empty when the figure shows no data.
    """
    panels = [ax for ax in figure.axes
              if ax.get_visible() and ax.get_label() != _COLORBAR_LABEL]
    table = FigureTable()
    used: Counter[str] = Counter()
    for number, ax in enumerate(panels, 1):
        for name, columns in _series(ax, bands or {}, visible_only, table.skipped):
            if not columns[0][1].size:
                continue
            if len(panels) > 1:
                name = f"panel {number}: {name}"
            used[name] += 1
            if used[name] > 1:
                name = f"{name} ({used[name]})"
            table.columns.update(
                {f"{name} | {label}": values for label, values in columns})
    return table


def _series(
    ax: Axes, bands: Mapping[Artist, Band], visible_only: bool, skipped: list[str],
) -> Iterator[tuple[str, Columns]]:
    """Yield the name and columns of everything drawn on *ax*."""
    x_label, y_label = ax.get_xlabel() or "x", ax.get_ylabel() or "y"
    # The parts of a bar chart are read together, with their container.
    in_container: set[Artist] = set()
    for container in ax.containers:
        if isinstance(container, BarContainer):
            in_container.update(container.patches)
        elif isinstance(container, ErrorbarContainer):
            in_container.update(container.lines[1])     # the caps
    for bars in (c for c in ax.containers if isinstance(c, BarContainer)):
        if bars.errorbar is not None:
            in_container.update(bars.errorbar.lines[2])
        yield _label(bars) or ax.get_title() or "bars", _bar_columns(ax, bars, visible_only)

    def drawn(artists) -> Iterator[Artist]:
        return (a for a in artists if a.get_visible() and a not in in_container)

    unnamed: Counter[str] = Counter()

    def numbered(kind: str) -> str:
        unnamed[kind] += 1
        return f"{kind} {unnamed[kind]}"

    traces: list[tuple[str, np.ndarray, np.ndarray]] = []
    for line in drawn(ax.lines):
        in_data = line.get_transform().contains_branch_seperately(ax.transData)
        xy = np.column_stack([line.get_xdata(orig=False), line.get_ydata(orig=False)])
        x, y = _to_data(ax, line.get_transform(), xy.astype(float)).T
        if all(in_data):
            name = _label(line) or numbered("trace")
            traces.append((name, x, y))
        else:
            name = _label(line) or (f"x = {x[0]:g}" if in_data[0] else f"y = {y[0]:g}")
        if visible_only:
            x, y = _crop(ax, x, y, joined=_is_joined(line))
        yield name, [(x_label, x), (y_label, y)]

    for area in drawn(ax.collections):
        name = _label(area)
        if area in bands:
            x, low, high = (_plain(a) for a in bands[area])
            name = name or _band_name(traces, x, low, high) or numbered("band")
            if visible_only:
                x, low, high = _crop(ax, x, low, high)
            yield name, _band_columns(x_label, y_label, x, low, high)
        elif isinstance(area, QuadMesh):
            corners = area.get_coordinates()
            yield name or ax.get_title() or numbered("map"), _cell_columns(
                ax, area, _plain(corners[0, :, 0]), _plain(corners[:, 0, 1]), visible_only)
        elif isinstance(area, PolyCollection):
            for path in area.get_paths():
                x, y = path.vertices.T
                if visible_only:
                    x, y = _crop(ax, x, y)
                yield name or numbered("area"), [(x_label, x), (y_label, y)]
        else:
            skipped.append(type(area).__name__)

    for image in drawn(ax.images):
        if image.get_array().ndim != 2:
            skipped.append("picture")
            continue
        rows, cols = image.get_array().shape
        left, right, bottom, top = image.get_extent()
        first, last = (top, bottom) if image.origin == "upper" else (bottom, top)
        yield _label(image) or ax.get_title() or numbered("map"), _cell_columns(
            ax, image, np.linspace(left, right, cols + 1),
            np.linspace(first, last, rows + 1), visible_only)

    for patch in drawn(ax.patches):
        in_data = patch.get_data_transform().contains_branch_seperately(ax.transData)
        if all(in_data) or not isinstance(patch, Rectangle):
            skipped.append(type(patch).__name__)
            continue
        corners = np.array([patch.get_xy(), patch.get_xy()], dtype=float)
        corners[1] += patch.get_width(), patch.get_height()
        x, y = _to_data(ax, patch.get_data_transform(), corners).T
        low, high = np.full(2, y[0]), np.full(2, y[1])
        edges = f"x = {x[0]:g} to {x[1]:g}" if in_data[0] else f"y = {y[0]:g} to {y[1]:g}"
        if visible_only:
            x, low, high = _crop(ax, x, low, high)
        yield (_label(patch) or f"shaded {edges}",
               _band_columns(x_label, y_label, x, low, high))


def _label(artist: Artist | BarContainer) -> str:
    """The legend label of *artist*; ``""`` for one matplotlib made up."""
    label = str(artist.get_label() or "")
    return "" if label.startswith("_") else label


def _plain(values) -> np.ndarray:
    """*values* as floats, NaN where they are masked."""
    return np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)


def _is_joined(line: Line2D) -> bool:
    """Whether *line* connects its points."""
    return line.get_linestyle() not in ("None", "none", " ", "")


def _to_data(ax: Axes, transform: Transform, xy: np.ndarray) -> np.ndarray:
    """Points of an artist in data coordinates.

    A reference line or span gives one direction as a fraction of the axes;
    the other is returned untouched, free of the round trip's rounding.
    """
    in_data = transform.contains_branch_seperately(ax.transData)
    if all(in_data):
        return xy
    moved = (transform - ax.transData).transform(xy)
    return np.where(in_data, xy, moved)


def _crop(
    ax: Axes, x: np.ndarray, low: np.ndarray, high: np.ndarray | None = None,
    *, joined: bool = True,
) -> tuple[np.ndarray, ...]:
    """The points needed to draw a line or band within the axis limits.

    Of a *joined* line every segment that may cross the view is kept whole;
    a row of NaN separates pieces that do not follow each other.
    """
    top = low if high is None else high
    x_view, y_view = sorted(ax.get_xlim()), sorted(ax.get_ylim())
    finite = np.isfinite(x) & np.isfinite(low) & np.isfinite(top)
    beyond = (x < x_view[0], x > x_view[1], top < y_view[0], low > y_view[1])
    keep = finite & ~np.logical_or.reduce(beyond)
    if joined:
        # Out of view for certain: both ends beyond the same edge.
        segment = finite[:-1] & finite[1:]
        for side in beyond:
            segment &= ~(side[:-1] & side[1:])
        keep[:-1] |= segment
        keep[1:] |= segment
    rows = np.flatnonzero(keep)
    breaks = np.flatnonzero(np.diff(rows) > 1) + 1 if joined else []
    arrays = (x, low) if high is None else (x, low, high)
    return tuple(np.insert(a[rows], breaks, np.nan) for a in arrays)


def _band_columns(
    x_label: str, y_label: str, x: np.ndarray, low: np.ndarray, high: np.ndarray,
) -> Columns:
    return [(x_label, x), (f"{y_label} low", low), (f"{y_label} high", high)]


def _band_name(
    traces: list[tuple[str, np.ndarray, np.ndarray]],
    x: np.ndarray, low: np.ndarray, high: np.ndarray,
) -> str:
    """Name a band without a label after the one trace inside it, else ``""``."""
    inside = [name for name, trace_x, y in traces
              if np.array_equal(trace_x, x, equal_nan=True)
              and not np.any((y < np.minimum(low, high)) | (y > np.maximum(low, high)))]
    return f"{inside[0]} band" if len(inside) == 1 else ""


def _tick_names(axis: Axis, positions: np.ndarray) -> np.ndarray | None:
    """The names *axis* shows at *positions*; ``None`` when it shows numbers."""
    formatter = axis.get_major_formatter()
    if not isinstance(formatter, (FixedFormatter, FuncFormatter)):
        return None
    ticks = axis.get_ticklocs()
    names = dict(zip(np.round(ticks, _TICK_DECIMALS), formatter.format_ticks(ticks)))
    found = [names.get(p) for p in np.round(positions, _TICK_DECIMALS)]
    return None if None in found else np.array(found, dtype=object)


def _bar_columns(ax: Axes, bars: BarContainer, visible_only: bool) -> Columns:
    """Name or edges, value and error-bar ends of each bar."""
    upright = bars.orientation != "horizontal"
    boxes = np.array([[(p.get_x(), p.get_x() + p.get_width()),
                       (p.get_y(), p.get_y() + p.get_height())] for p in bars.patches],
                     dtype=float).reshape(-1, 2, 2)
    base, value = (boxes[:, 0], boxes[:, 1]) if upright else (boxes[:, 1], boxes[:, 0])
    axis = ax.xaxis if upright else ax.yaxis
    labels = [ax.get_xlabel() or "x", ax.get_ylabel() or "y"]
    base_label, value_label = labels if upright else labels[::-1]

    names = _tick_names(axis, base.mean(axis=1))
    if names is None:
        columns = [(f"{base_label} from", base[:, 0]), (f"{base_label} to", base[:, 1])]
    else:
        columns = [(base_label, names)]
    columns.append((value_label, value[:, 1]))
    if bars.errorbar is not None:
        segments = np.array(bars.errorbar.lines[2][0].get_segments(), dtype=float)
        ends = segments[:, :, 1 if upright else 0]
        columns += [(f"{value_label} low", ends[:, 0]), (f"{value_label} high", ends[:, 1])]
    if visible_only:
        seen = _overlaps(axis, base[:, 0], base[:, 1])
        columns = [(label, values[seen]) for label, values in columns]
    return columns


def _cell_columns(
    ax: Axes, cells: Artist, x_edges: np.ndarray, y_edges: np.ndarray, visible_only: bool,
) -> Columns:
    """x, y and value of each cell of a heatmap, row by row."""
    values = _plain(cells.get_array())
    along, seen = [], []
    for axis, edges in ((ax.xaxis, x_edges), (ax.yaxis, y_edges)):
        points = _cell_points(edges)
        names = _tick_names(axis, points)
        along.append(points if names is None else names)
        seen.append(_overlaps(axis, edges[:-1], edges[1:]) if visible_only
                    else np.ones(points.size, dtype=bool))
    x, y = along[0][seen[0]], along[1][seen[1]]
    bar = getattr(cells, "colorbar", None)
    value_label = bar.ax.get_ylabel() or bar.ax.get_xlabel() if bar is not None else ""
    return [
        (ax.get_xlabel() or "x", np.tile(x, y.size)),
        (ax.get_ylabel() or "y", np.repeat(y, x.size)),
        (value_label or "value", values[np.ix_(seen[1], seen[0])].ravel()),
    ]


def _cell_points(edges: np.ndarray) -> np.ndarray:
    """Where the values of a row of cells belong.

    ``pcolormesh`` given as many points as values puts the cell edges halfway
    between the points, so on an uneven grid the points are not the middles
    of their cells.  The first one is, each edge gives the next, and the last
    edge lies half a step beyond the last point.  When it does not, the cells
    were given by their edges, and the middles are used.
    """
    points = 0.5 * (edges[:-1] + edges[1:])
    if points.size < 2:
        return points
    given = points.copy()
    for i in range(1, given.size):
        given[i] = 2.0 * edges[i] - given[i - 1]
    last_edge = 1.5 * given[-1] - 0.5 * given[-2]
    return given if np.isclose(last_edge, edges[-1], rtol=1e-6) else points


def _overlaps(axis: Axis, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Which intervals lie at least partly within the limits of *axis*."""
    view = sorted(axis.get_view_interval())
    return (np.maximum(start, end) > view[0]) & (np.minimum(start, end) < view[1])
