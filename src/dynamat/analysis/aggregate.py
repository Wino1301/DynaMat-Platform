"""
Aggregate ragged X-Y replicate curves onto a common grid with a spread band.

Role
----
Material-agnostic statistical reduction for a *population* of measured or
simulated curves that share an abscissa quantity but are sampled on
different, ragged grids (e.g. several SHPB stress-strain repeats of one
material).  Each run is linearly interpolated onto a shared monotonic grid,
the top/bottom ``trim`` fraction of runs is dropped per grid point, and the
survivors are reduced with nanmedian/nanmean plus a nanstd spread band.
Both curves are gaussian-smoothed so the selection-bias step where coverage
thins at the population's strain limit tapers instead of jumping.  The
result carries the per-point surviving-run count (``n_eff``) so callers can
gate the band to the well-sampled region (:func:`gating_mask`).

This module is pure ``numpy`` / ``scipy`` — it imports nothing from the rest
of the platform and holds no Qt or ontology dependency.  The Visualize tab's
"Aggregate" action consumes it (grouping the selected tests by material and
calling :func:`aggregate_by_interp` once per group); notebooks call it
directly.

Ontology Terms
--------------
None — this module operates on plain DataFrames / arrays.  Column-to-unit
resolution and axis labelling are the caller's concern.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.aggregate_band` — renders an
  :class:`AggregateResult` + mask as a median / spread-band / extrapolated
  overlay on a ``BasePlotWidget``
- :mod:`dynamat.gui.widgets.visualization.visualization_widget` — groups
  selected experiments by material and drives the reduction

Notes
-----
``central`` and ``std`` are smoothed independently (``std_smoothing``
defaults to ``smoothing``) because the spread band is noisier than the
central curve and often wants a heavier sigma.  Smoothing is applied only
to the non-NaN span so out-of-coverage NaNs do not bleed inward.
"""
from __future__ import annotations

import warnings
from typing import Literal, Sequence, TypedDict

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

# Default gaussian_filter1d sigma for the central curve (grid points).
_DEFAULT_GAUSSIAN_SIGMA: float = 2.0
# Default delta-degrees-of-freedom for numpy.nanstd (1 = sample std).
_DEFAULT_DDOF: int = 1
# Default per-tail fraction of runs trimmed at each grid point.
_DEFAULT_TRIM: float = 0.10


class AggregateResult(TypedDict):
    """
    Reduced run-population payload returned by :func:`aggregate_by_interp`.

    Every array is 1-D and aligned to ``grid``; ``central`` and ``std`` carry
    NaN at grid points no surviving run covers.

    Attributes
    ----------
    grid : numpy.ndarray
        The monotonic abscissa the reduction was evaluated on (e.g. the
        true-strain axis), exactly as passed in.
    central : numpy.ndarray
        Per-point nanmedian (or nanmean) across surviving runs, then
        gaussian-smoothed with ``smoothing``.  NaN where no run covers.
    std : numpy.ndarray
        Per-point nanstd across surviving runs, gaussian-smoothed with
        ``std_smoothing`` (defaults to ``smoothing``).  NaN where no run
        covers.  Describes the spread of the run population, not the
        standard error of the median.
    n_eff : numpy.ndarray
        Float count of runs that both cover the grid point and survive the
        per-point trim.  Feeds :func:`gating_mask`.
    """

    grid: np.ndarray
    central: np.ndarray
    std: np.ndarray
    n_eff: np.ndarray


def interp_runs_onto_grid(
    runs: Sequence[pd.DataFrame],
    grid: np.ndarray,
    x_col: str = "true_strain",
    y_col: str = "true_stress",
    max_points: int | None = None,
) -> np.ndarray:
    """
    Interpolate every run's ``y_col`` vs ``x_col`` curve onto a shared grid.

    Each run is sorted by ``x_col`` and de-duplicated on equal x-values
    (``interp1d`` rejects repeats) before linear interpolation.  Grid points
    outside a run's x-range are filled with NaN so the downstream reduction
    can measure coverage rather than extrapolate.  Runs with fewer than two
    usable points contribute an all-NaN row.

    Parameters
    ----------
    runs : sequence of pandas.DataFrame
        One frame per run; each must carry ``x_col`` and ``y_col``.
    grid : numpy.ndarray
        Monotonic 1-D abscissa to evaluate every run on.
    x_col : str, default ``"true_strain"``
        Column used as the interpolation abscissa.
    y_col : str, default ``"true_stress"``
        Column used as the interpolation ordinate.
    max_points : int or None, default ``None``
        If set, keep only the first ``max_points`` rows of each run before
        interpolation — used to cut the unloading tail that would otherwise
        fold a second branch onto the same strain range.  ``None`` uses
        every row.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(runs), grid.size)``, NaN outside each run's coverage.
    """
    matrix = np.full((len(runs), grid.size), np.nan)
    for i, df in enumerate(runs):
        if max_points is not None:
            df = df.iloc[:max_points]
        x = df[x_col].to_numpy()
        y = df[y_col].to_numpy()
        order = np.argsort(x)
        x, y = x[order], y[order]
        x, idx = np.unique(x, return_index=True)
        y = y[idx]
        if x.size < 2:
            continue
        f = interp1d(x, y, kind="linear", bounds_error=False, fill_value=np.nan)
        matrix[i] = f(grid)
    return matrix


def aggregate_by_interp(
    runs: Sequence[pd.DataFrame],
    grid: np.ndarray,
    x_col: str = "true_strain",
    y_col: str = "true_stress",
    statistic: Literal["median", "mean"] = "median",
    smoothing: float = _DEFAULT_GAUSSIAN_SIGMA,
    std_smoothing: float | None = None,
    ddof: int = _DEFAULT_DDOF,
    trim: float = _DEFAULT_TRIM,
    max_points: int | None = None,
) -> AggregateResult:
    """
    Reduce a run population to a trimmed central curve and spread band.

    At every grid point the top and bottom ``trim`` fractions of *valid*
    runs are dropped before the median/mean and std are computed, so a few
    outlier runs cannot inflate the band.  ``central`` is gaussian-smoothed
    with ``smoothing`` and ``std`` with ``std_smoothing`` (which defaults to
    ``smoothing``), each over its non-NaN span only, so the band tapers
    smoothly where coverage thins at the gate edge instead of stepping.

    Parameters
    ----------
    runs : sequence of pandas.DataFrame
        One frame per run; each must carry ``x_col`` and ``y_col``.
    grid : numpy.ndarray
        Monotonic 1-D abscissa (e.g. ``numpy.linspace(0, 0.8, 4000)``).
    x_col, y_col : str
        Abscissa / ordinate column names (default true-strain / true-stress).
    statistic : {"median", "mean"}, default ``"median"``
        Central reducer applied across surviving runs.
    smoothing : float, default ``2.0``
        ``gaussian_filter1d`` sigma (in grid points) for the central curve;
        ``0`` disables central smoothing.
    std_smoothing : float or None, default ``None``
        ``gaussian_filter1d`` sigma for the std band.  ``None`` reuses
        ``smoothing``; ``0`` leaves the band unsmoothed.
    ddof : int, default ``1``
        Delta degrees of freedom for :func:`numpy.nanstd` (1 = sample std).
    trim : float, default ``0.10``
        Per-tail fraction in ``[0, 0.5)`` of runs dropped at each grid point.
        ``0`` disables trimming.
    max_points : int or None, default ``None``
        Forwarded to :func:`interp_runs_onto_grid` — first-N row cap per run.

    Returns
    -------
    AggregateResult
        ``grid`` / ``central`` / ``std`` / ``n_eff``.

    Raises
    ------
    ValueError
        If ``statistic`` is not ``"median"`` or ``"mean"``, or if ``trim``
        is not in ``[0, 0.5)``.
    """
    if not 0.0 <= trim < 0.5:
        raise ValueError(f"trim must be in [0, 0.5); got {trim!r}")

    matrix = interp_runs_onto_grid(
        runs, grid, x_col=x_col, y_col=y_col, max_points=max_points
    )
    if trim > 0.0:
        matrix = _trim_per_column(matrix, trim)

    if statistic not in ("median", "mean"):
        raise ValueError(f"statistic must be 'median' or 'mean'; got {statistic!r}")

    # Grid points past the run population's coverage reduce over an all-NaN
    # (or sub-ddof) slice and legitimately become NaN — that is the signal
    # gating_mask reads.  numpy warns on each such slice; suppress those
    # expected warnings so a normal aggregate call doesn't spam the log.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r"All-NaN slice encountered", RuntimeWarning)
        warnings.filterwarnings("ignore", r"Mean of empty slice", RuntimeWarning)
        warnings.filterwarnings("ignore", r"Degrees of freedom <= 0", RuntimeWarning)
        central = (
            np.nanmedian(matrix, axis=0)
            if statistic == "median"
            else np.nanmean(matrix, axis=0)
        )
        std = np.nanstd(matrix, axis=0, ddof=ddof)
    n_eff = np.sum(~np.isnan(matrix), axis=0).astype(float)

    if smoothing > 0:
        valid = ~np.isnan(central)
        if valid.any():
            central[valid] = gaussian_filter1d(central[valid], sigma=smoothing)

    std_sigma = smoothing if std_smoothing is None else std_smoothing
    if std_sigma > 0:
        std_valid = ~np.isnan(std)
        if std_valid.any():
            std[std_valid] = gaussian_filter1d(std[std_valid], sigma=std_sigma)

    return AggregateResult(grid=grid, central=central, std=std, n_eff=n_eff)


def _trim_per_column(matrix: np.ndarray, trim: float) -> np.ndarray:
    """
    Symmetrically trim each grid-point column by ``trim`` of its valid runs.

    NaNs sort to the end of each column, so counting valid runs and keeping
    the central ``[n_trim, n_valid - n_trim)`` band drops the same fraction
    of extreme runs at every grid point independently.

    Parameters
    ----------
    matrix : numpy.ndarray
        ``(n_runs, n_grid)`` run-vs-grid matrix with NaN outside coverage.
    trim : float
        Per-tail fraction of valid runs to drop.

    Returns
    -------
    numpy.ndarray
        Same shape as ``matrix`` with trimmed entries set to NaN.
    """
    sorted_m = np.sort(matrix, axis=0)
    n_valid = np.sum(~np.isnan(matrix), axis=0)
    n_trim = (n_valid * trim).astype(int)
    rows = np.arange(matrix.shape[0])[:, None]
    keep = (rows >= n_trim[None, :]) & (rows < (n_valid - n_trim)[None, :])
    return np.where(keep, sorted_m, np.nan)


def gating_mask(result: AggregateResult, min_runs: float) -> np.ndarray:
    """
    Boolean mask of grid points sampled by at least ``min_runs`` runs.

    Callers use the mask to draw the median + band as a solid, filled curve
    where coverage is thick and a dashed extrapolation where it is thin (the
    spread is meaningless once only a non-random handful of runs remain).

    Parameters
    ----------
    result : AggregateResult
        A reduction from :func:`aggregate_by_interp`.
    min_runs : float
        Minimum ``n_eff`` for a grid point to count as well-sampled.  With
        the default ``trim=0.10`` the surviving count is ~80 % of the input
        run count, so ``0.6 * len(runs)`` is a sensible gate.

    Returns
    -------
    numpy.ndarray
        Boolean array shaped like ``result["grid"]``.
    """
    return result["n_eff"] >= min_runs
