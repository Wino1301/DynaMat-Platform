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
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dynamat.analysis import aggregate_by_interp, gating_mask
from dynamat.gui.widgets.plotting import plot_aggregate_band
from dynamat.gui.widgets.visualization.aggregate_dialog import AggregateConfig

logger = logging.getLogger(__name__)


@dataclass
class AggregateSeries:
    """One labelled set of runs to reduce into a single band / median line.

    Attributes
    ----------
    label : str
        Legend label (e.g. ``"Data (median, n=24)"`` / ``"JC fit"``).
    color : str
        Matplotlib colour for the band + median line.
    runs : list[pandas.DataFrame]
        One frame per test, each carrying ``strain`` + ``stress`` columns.
    show_band : bool
        Whether this series draws the ±1σ band (typically only the
        observed data; model predictions render as a median line).  ANDed
        with the config's global ``show_band`` toggle at render time.
    """

    label: str
    color: str
    runs: list = field(default_factory=list)
    show_band: bool = False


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
    plot,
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

    Returns
    -------
    int
        Number of band/line artists drawn (0 → empty canvas; the caller's
        legend is suppressed).
    """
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
