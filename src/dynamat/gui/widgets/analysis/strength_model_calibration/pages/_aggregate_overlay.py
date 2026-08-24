"""Shared aggregate-overlay rendering for the calibration evaluation pages.

Role
----
Both the PINN evaluation page (Aggregate Stress-Strain tab) and the
SimplifiedFit summary page (Aggregate σ-ε tab) overlay an observed
cohort median ±1σ band with the model's aggregate response.  This module
holds what they share so the two surfaces stay identical and honour the
**same** settings dialog as the Visualize tab:

- :func:`seed_config` — a default :class:`AggregateConfig` whose grid
  bounds track the observed strain span.
- :func:`render_aggregate` — render N labelled series through the same
  reducer (:func:`dynamat.analysis.aggregate.aggregate_by_interp`) + band
  renderer (:func:`dynamat.gui.widgets.plotting.plot_aggregate_band`) the
  Visualize tab uses, driven entirely by an :class:`AggregateConfig`.

The config object is the one the Visualize tab's
:class:`AggregateSettingsDialog` produces, so a single dialog controls
all three aggregate surfaces.

Ontology Terms
--------------
None — operates on plain ``(strain, stress)`` frames + numeric settings.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.visualization.aggregate_dialog` —
  :class:`AggregateConfig` / :class:`AggregateSettingsDialog`.
- :mod:`dynamat.analysis.aggregate` — the reducer.
- :mod:`dynamat.gui.widgets.plotting.aggregate_band` — the band renderer.

Public API
----------
- :class:`AggregateSeries`
- :func:`seed_config`
- :func:`render_aggregate`
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dynamat.analysis import aggregate_by_interp, gating_mask
# NOTE: ``plot_aggregate_band`` is imported inside :func:`render_aggregate`.
# This module is reached from the startup path via
# ``widgets/__init__`` -> ``analysis`` -> ``strength_model_calibration``,
# and a module-level import forces the plotting facade to resolve the
# symbol immediately — pulling pandas in through
# ``aggregate_band`` -> ``dynamat.analysis`` before the window can paint.
# See the lazy-import contract in ``dynamat/gui/widgets/plotting/__init__.py``.
from dynamat.gui.widgets.visualization.aggregate_dialog import AggregateConfig

logger = logging.getLogger(__name__)

# Colour cycle for rate-decade bands (low → high rate).  Distinct hues so
# adjacent decades read apart; cycles if more than six decades appear.
_DECADE_COLORS: tuple[str, ...] = (
    "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b",
)

_SUPERSCRIPT = {
    "-": "⁻", "0": "⁰", "1": "¹", "2": "²",
    "3": "³", "4": "⁴", "5": "⁵", "6": "⁶",
    "7": "⁷", "8": "⁸", "9": "⁹",
}


def _superscript(value: int) -> str:
    return "".join(_SUPERSCRIPT[c] for c in str(value))


def _decade_label(decade: int, n: int) -> str:
    """``"10²–10³ /s (n=8)"`` for a base-10 decade exponent."""
    return f"10{_superscript(decade)}–10{_superscript(decade + 1)} /s (n={n})"


@dataclass
class AggregateSeries:
    """One labelled set of runs to reduce into a single band / median line.

    Attributes
    ----------
    label : str
        Legend label (e.g. ``"Data (median, n=24)"`` / ``"JC fit"``).
        ``None`` leaves the series out of the legend (used for the model
        lines in the rate-decade view, where only the observed band per
        decade carries a legend entry).
    color : str
        Matplotlib colour for the band + median line.
    runs : list[pandas.DataFrame]
        One frame per test, each carrying ``strain`` + ``stress`` columns.
    show_band : bool
        Whether this series draws the ±1σ band (typically only the
        observed data; model predictions render as a median line).  ANDed
        with the config's global ``show_band`` toggle at render time.
    linestyle : str
        Line style for the gated median (``"-"`` solid for observed,
        ``"--"`` / ``":"`` for model overlays so they separate from the
        observed line when they share a band colour).
    """

    label: str
    color: str
    runs: list = field(default_factory=list)
    show_band: bool = False
    linestyle: str = "-"


def group_indices_by_decade(rates: list[float]) -> list[tuple[int, list[int]]]:
    """Partition test indices by strain-rate decade (``floor(log10(rate))``).

    Parameters
    ----------
    rates : list[float]
        Per-test representative strain rate (windowed mean ``|ε̇|``),
        parallel to the run lists.  Non-positive / ``None`` rates are
        dropped (a rate ≤ 0 has no decade).

    Returns
    -------
    list[tuple[int, list[int]]]
        ``[(decade_exponent, [test indices]), …]`` sorted by decade
        ascending, so the colour cycle runs low-rate → high-rate.
    """
    groups: dict[int, list[int]] = {}
    for i, r in enumerate(rates):
        if r is None or not (r > 0):
            continue
        decade = int(math.floor(math.log10(r)))
        groups.setdefault(decade, []).append(i)
    return sorted(groups.items())


def decade_series(
    obs_runs: list[pd.DataFrame],
    model_specs: list[tuple[str, list[pd.DataFrame], str]],
    rates: list[float],
    *,
    colors: tuple[str, ...] = _DECADE_COLORS,
) -> list[AggregateSeries]:
    """Build rate-decade-grouped series: one observed band + model lines per band.

    Each decade present in ``rates`` becomes a colour group.  Within a
    group the observed runs reduce to a solid median + ±1σ band (the only
    legend-bearing series, labelled with the decade + count); each model
    reduces to a median line in the same colour but its own ``linestyle``
    so it reads apart from the data.

    Parameters
    ----------
    obs_runs : list[pandas.DataFrame]
        Observed per-test frames, parallel to ``rates``.
    model_specs : list[tuple[str, list[pandas.DataFrame], str]]
        ``(name, runs, linestyle)`` per model (e.g.
        ``[("JC fit", jc_runs, "--")]`` or
        ``[("NN", nn_runs, "--"), ("JC", jc_runs, ":")]``).  ``runs`` is
        parallel to ``obs_runs`` / ``rates``.
    rates : list[float]
        Per-test representative strain rate.
    colors : tuple[str, ...]
        Per-decade colour cycle.

    Returns
    -------
    list[AggregateSeries]
        Flat series list (observed + model lines, interleaved per decade)
        ready for :func:`render_aggregate`.
    """
    series: list[AggregateSeries] = []
    for ci, (decade, idxs) in enumerate(group_indices_by_decade(rates)):
        color = colors[ci % len(colors)]
        series.append(AggregateSeries(
            _decade_label(decade, len(idxs)), color,
            [obs_runs[i] for i in idxs], show_band=True, linestyle="-",
        ))
        for _name, runs, ls in model_specs:
            series.append(AggregateSeries(
                None, color, [runs[i] for i in idxs],
                show_band=False, linestyle=ls,
            ))
    return series


def seed_config(
    obs_runs: list[pd.DataFrame],
    *,
    gate_fraction: float = 0.6,
    grid_size: int = 1000,
) -> AggregateConfig:
    """Build a default config whose grid spans the observed strain range.

    The Visualize tab seeds ``x_min`` / ``x_max`` from the selected data
    so the interpolation grid covers exactly the data; we do the same off
    the observed runs.  The reducer defaults (median, 10 % trim, mild
    smoothing) reproduce the look the calibration aggregate shipped with
    before the dialog existed — the user can then tune any knob.

    Parameters
    ----------
    obs_runs : list[pandas.DataFrame]
        Observed per-test ``strain`` frames; their min/max strain set the
        grid bounds.  Empty / column-less frames are skipped.
    gate_fraction : float, default 0.6
        Coverage fraction required for a grid point to count as
        well-sampled (solid band vs dashed tail).
    grid_size : int, default 1000
        Number of grid points.

    Returns
    -------
    AggregateConfig
    """
    x_min, x_max = 0.0, 0.8
    lo = [float(r["strain"].min()) for r in obs_runs if len(r) and "strain" in r]
    hi = [float(r["strain"].max()) for r in obs_runs if len(r) and "strain" in r]
    if lo and hi:
        x_min, x_max = min(lo), max(hi)
    return AggregateConfig(
        x_min=x_min, x_max=x_max, grid_size=grid_size,
        statistic="median", trim=0.10, smoothing=10.0, std_smoothing=10.0,
        gate_fraction=gate_fraction,
    )


def render_aggregate(
    plot: Any,
    series: list[AggregateSeries],
    cfg: AggregateConfig,
    *,
    title: str,
    xlabel: str = "True Strain",
    ylabel: str = "Stress (MPa)",
) -> int:
    """Render every series as a median (+ optional band) under one config.

    Clears ``plot``, then for each series reduces its runs onto
    ``cfg.make_grid()`` with the config's reducer settings, gates the band
    by ``cfg.min_runs(n)``, and draws it via :func:`plot_aggregate_band`.
    When ``cfg.show_runs`` is set, the individual runs are drawn faintly
    behind their band first (mirrors the Visualize tab).

    Per-series and per-config ``show_band`` are ANDed — so the global
    "Show band" toggle can hide every band while a model series that never
    carried one stays a plain line.

    Parameters
    ----------
    plot : plot widget
        Target widget; cleared before drawing.
    series : list of AggregateSeries
        One entry per model / method series to overlay.
    cfg : AggregateConfig
        Grid, reducer, band and ``min_runs`` settings applied to all series.
    title : str, keyword-only
        Plot title.
    xlabel, ylabel : str, keyword-only
        Axis labels; default to True Strain / Stress (MPa).

    Returns
    -------
    int
        Number of band/line artists drawn (0 → empty canvas; the caller's
        legend is suppressed).
    """
    # Deferred — see the module-header note on the plotting import.
    from dynamat.gui.widgets.plotting import plot_aggregate_band

    plot.clear()
    grid = cfg.make_grid()
    drawn = 0
    for s in series:
        if not s.runs:
            continue
        if cfg.show_runs:
            for r in s.runs:
                try:
                    plot.add_trace(
                        np.asarray(r["strain"]), np.asarray(r["stress"]),
                        color=s.color, linewidth=0.6, alpha=0.25,
                    )
                except Exception:  # pragma: no cover - faint overlay is best-effort
                    pass
        try:
            result = aggregate_by_interp(
                s.runs, grid, x_col="strain", y_col="stress",
                statistic=cfg.statistic, smoothing=cfg.smoothing,
                std_smoothing=cfg.std_smoothing, ddof=cfg.ddof,
                trim=cfg.trim, max_points=cfg.resolved_max_points(),
            )
            mask = gating_mask(result, cfg.min_runs(len(s.runs)))
            drawn += plot_aggregate_band(
                plot, result, mask, color=s.color, label=s.label,
                show_band=(s.show_band and cfg.show_band),
                show_extrapolated=cfg.show_extrapolated,
                linestyle=s.linestyle,
            )
        except Exception as e:
            logger.warning("Aggregate render failed for %r: %s", s.label, e)

    plot.set_xlabel(xlabel)
    plot.set_ylabel(ylabel)
    plot.set_title(title)
    plot.enable_legend(drawn > 0)
    plot.enable_grid(True)
    plot.refresh()
    return drawn
