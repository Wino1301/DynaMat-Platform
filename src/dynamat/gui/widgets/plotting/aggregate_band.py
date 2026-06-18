"""
Render an aggregate median + spread band onto a BasePlotWidget.

Role
----
Draws the output of :func:`dynamat.analysis.aggregate.aggregate_by_interp`
(a central curve, a ``+/-1 sigma`` band, and a coverage mask) onto any
:class:`BasePlotWidget`: a solid median with a translucent band over the
well-sampled (gated) region, and a dashed median past the gate where the
spread is no longer meaningful.  The Visualize tab's aggregate overlay calls
this once per material group, so the helper is deliberately *add-only* — it
neither clears nor refreshes the canvas and sets no axis labels.  The caller
clears once up front, draws each material band with its own colour, then sets
labels / legend / refresh.

Ontology Terms
--------------
None — this helper consumes plain :class:`AggregateResult` arrays.  Axis
labelling (via series URIs) is the caller's concern.

Related Modules
---------------
- :mod:`dynamat.analysis.aggregate` — produces the
  :class:`AggregateResult` + :func:`gating_mask` consumed here
- :mod:`dynamat.gui.widgets.plotting.base_plot_widget` — defines the
  :class:`BasePlotWidget` contract (``add_trace`` / ``fill_between``)
- :mod:`dynamat.gui.widgets.visualization.visualization_widget` — groups
  the selected tests by material and calls this per group
- :mod:`dynamat.gui.widgets.plotting.residual_overlay` — sibling overlay
  helper this mirrors in shape

Public API
----------
- :func:`plot_aggregate_band`
"""

from __future__ import annotations

import logging

import numpy as np

from ....analysis.aggregate import AggregateResult
from .base_plot_widget import BasePlotWidget

logger = logging.getLogger(__name__)

# Dashed extrapolated tail is drawn thinner than the solid gated median.
_EXTRAPOLATED_LW_FACTOR: float = 0.6
_EXTRAPOLATED_ALPHA: float = 0.7


def plot_aggregate_band(
    plot_widget: BasePlotWidget,
    result: AggregateResult,
    mask: np.ndarray,
    *,
    color: str | None = None,
    label: str | None = None,
    show_band: bool = True,
    show_extrapolated: bool = True,
    linewidth: float = 2.2,
    band_alpha: float = 0.25,
    linestyle: str = "-",
) -> int:
    """
    Add one aggregate band (median + spread + extrapolation) to *plot_widget*.

    Add-only: the canvas is neither cleared nor refreshed and axis labels are
    left untouched, so several bands (one per material) can be stacked on one
    axes before the caller finalises.  Over the gated region a translucent
    ``+/-1 sigma`` band is filled first and the solid median drawn on top; past
    the gate (where ``mask`` is False but the central curve is still finite)
    the median continues as a thin dashed line with no band.

    Only the median line carries ``label`` so each material contributes a
    single legend entry; the band and the dashed tail are unlabelled.

    Parameters
    ----------
    plot_widget : BasePlotWidget
        Target plot.  Must support ``add_trace`` and ``fill_between``.
    result : AggregateResult
        Reduction from :func:`dynamat.analysis.aggregate.aggregate_by_interp`
        — ``grid`` / ``central`` / ``std`` / ``n_eff``.
    mask : numpy.ndarray
        Boolean coverage gate aligned to ``result["grid"]`` (typically from
        :func:`dynamat.analysis.aggregate.gating_mask`).
    color : str, optional
        Colour for the median, band, and dashed tail.  Pass an explicit
        colour when stacking multiple bands so the band matches its median;
        ``None`` lets the backend pick from its cycle (band/median may then
        differ).
    label : str, optional
        Legend label for the median line (e.g. the material code).  ``None``
        leaves the median out of the legend.
    show_band : bool, default ``True``
        Fill the ``+/-1 sigma`` band over the gated region.
    show_extrapolated : bool, default ``True``
        Draw the dashed median past the gate.
    linewidth : float, default ``2.2``
        Solid-median line width; the dashed tail is ``0.6x`` this.
    band_alpha : float, default ``0.25``
        Opacity of the filled spread band.
    linestyle : str, default ``"-"``
        Line style for the gated (well-sampled) median.  Defaults to solid
        so existing callers are unchanged; pass ``"--"`` / ``":"`` to
        distinguish overlaid series that share a colour (e.g. a model
        median drawn dashed in its rate band's colour beside the solid
        observed median).  The extrapolated tail stays dashed regardless.

    Returns
    -------
    int
        Number of line traces added (0, 1, or 2).  The filled band is not
        counted.  ``0`` means the gate was empty and nothing was drawn.
    """
    grid = np.asarray(result["grid"], dtype=float)
    central = np.asarray(result["central"], dtype=float)
    std = np.asarray(result["std"], dtype=float)
    gated = np.asarray(mask, dtype=bool)

    traces = 0
    if gated.any():
        if show_band:
            try:
                plot_widget.fill_between(
                    grid[gated],
                    (central - std)[gated],
                    (central + std)[gated],
                    color=color,
                    alpha=band_alpha,
                )
            except Exception:  # noqa: BLE001 - band is decorative, not load-bearing
                logger.debug("fill_between failed for aggregate band", exc_info=True)
        plot_widget.add_trace(
            grid[gated],
            central[gated],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            label=label,
        )
        traces += 1

    if show_extrapolated:
        # Past the gate but still covered by some runs — drop the NaN span
        # beyond the population's reach so no stray segment is drawn.
        tail = (~gated) & np.isfinite(central)
        if tail.any():
            plot_widget.add_trace(
                grid[tail],
                central[tail],
                color=color,
                linestyle="--",
                linewidth=linewidth * _EXTRAPOLATED_LW_FACTOR,
                alpha=_EXTRAPOLATED_ALPHA,
            )
            traces += 1

    return traces
