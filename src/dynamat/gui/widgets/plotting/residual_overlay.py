"""Reusable residual-overlay rendering for PINN evaluation pages.

Role
----
Renders the three-trace observed / NN / JC stress-strain overlay
produced by :class:`dynamat.models.calibration.pinn.assessment.model_assessor.ModelAssessor`
into any :class:`BasePlotWidget`.  The assessor writes one CSV per test
to ``<assessment_dir>/residuals/<test_id_slug>_residual.csv`` with a
fixed column layout — see :attr:`ModelAssessor.RESIDUAL_COLS`.  This
helper hides the parse + layout details so consumer pages stay focused
on selection logic and table wiring.

The Model Assessor wizard's Residual Overlay page is the first
consumer; the Checkpoint Progression page (Page 7) reuses it for the
single-test progression view; future export / report pages can call
the same helper without copying the parse-and-plot block.

Ontology Terms
--------------
None — this helper operates on assessor-side CSV files (post-ontology).
The model assessor that produced the inputs reads ``dyn:Stress`` and
``dyn:Strain`` series internally; here only the CSV column names are
in play, so there are no ontology URIs threaded through.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.assessment.model_assessor` — produces
  the per-test residual CSVs consumed here; :attr:`RESIDUAL_COLS`
  documents the canonical column layout.
- :mod:`dynamat.gui.widgets.plotting.base_plot_widget` — defines the
  :class:`BasePlotWidget` contract this helper requires from its
  target plot.
- :mod:`dynamat.gui.widgets.plotting.trace_spec` — :class:`TraceSpec`
  is the per-trace dataclass used to drive ``plot_traces``.

Public API
----------
- :func:`plot_residual_overlay`
- :func:`plot_residual_overlay_arrays`
- :func:`residual_csv_path_for`
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np

from .base_plot_widget import BasePlotWidget
from .trace_spec import TraceSpec

logger = logging.getLogger(__name__)


def residual_csv_path_for(artefact_dir: Path, test_id: str) -> Path:
    """Build the per-test residual CSV path.

    Slug rule matches
    :meth:`ModelAssessor._write_residual_csv` exactly:
    ``test_id.replace("-", "_").replace(" ", "_")``.  Centralising
    the rule here keeps consumers in sync with the assessor — if the
    slug logic ever changes only this function needs to update.

    Parameters
    ----------
    artefact_dir : Path
        Root artefact directory for the run.  Single-seed runs use
        ``state.output_dir`` directly; ensemble runs typically use the
        median-seed subdirectory.
    test_id : str
        Test identifier as recorded on the per-test metric dict.

    Returns
    -------
    Path
        ``<artefact_dir>/assessment/residuals/<slug>_residual.csv``.
        Existence is *not* checked — :func:`plot_residual_overlay`
        handles the missing-file case.
    """
    slug = test_id.replace("-", "_").replace(" ", "_")
    return artefact_dir / "assessment" / "residuals" / f"{slug}_residual.csv"


def plot_residual_overlay_arrays(
    plot_widget: BasePlotWidget,
    *,
    strain: np.ndarray,
    sigma_obs: np.ndarray,
    sigma_nn: np.ndarray,
    sigma_model: np.ndarray,
    in_window: np.ndarray | None = None,
    title: str | None = None,
    xlabel: str = "True Strain",
    ylabel: str = "Stress (MPa)",
    window_color: str = "green",
    analytic_label: str = "Model",
) -> bool:
    """Render the residual overlay from in-memory arrays.

    Core renderer shared by :func:`plot_residual_overlay` (CSV-driven)
    and by callers that already hold the prediction arrays — Page 7
    (Checkpoint Progression) runs each checkpoint's network at
    plot-time and never writes the intermediates to disk.

    The plot widget is cleared first.  On success the widget shows
    σ_obs (black, solid), σ_NN (blue, solid), σ_JC (red, dashed) and —
    if ``in_window`` is supplied with any true samples — two vertical
    reference lines at the window's start and end.

    Parameters
    ----------
    plot_widget : BasePlotWidget
        Target plot.  Must support ``clear`` / ``plot_traces`` /
        ``set_title`` / ``set_xlabel`` / ``set_ylabel`` /
        ``enable_grid`` / ``refresh``.  Loading-window markers are
        rendered via ``add_reference_line`` when available and silently
        skipped otherwise.
    strain, sigma_obs, sigma_nn, sigma_model : np.ndarray
        Common-length 1-D arrays — strain (independent axis) and the
        three stress traces in MPa.
    in_window : np.ndarray, optional
        Integer (or boolean) array same length as ``strain`` flagging
        samples inside the loading / assessment window.  ``None`` skips
        the bracketing markers.
    title : str, optional
        Plot title.  ``None`` leaves the existing title untouched —
        callers stacking multiple renders into a tabbed view often
        prefer to set the title once at construction time.
    xlabel, ylabel : str
        Axis labels.  Defaults match the PINN convention.
    window_color : str
        Colour of the two loading-window markers.

    Returns
    -------
    bool
        ``True`` on a successful render, ``False`` when arrays are
        empty or :meth:`plot_traces` raised.  ``False`` is treated as
        "leave the cleared canvas alone" — callers handle their own
        empty-state title.
    """
    plot_widget.clear()

    try:
        strain_arr = np.asarray(strain)
        if strain_arr.size == 0:
            return False

        # TraceSpec direct rather than SignalSpec — keeps this helper
        # inside the plotting layer (SignalSpec lives under analysis
        # and would create a backwards dependency).
        specs = [
            TraceSpec(
                x=strain_arr, y=np.asarray(sigma_obs),
                label="Observed",
                style={"color": "#000000", "linestyle": "-", "linewidth": 1.0},
            ),
            TraceSpec(
                x=strain_arr, y=np.asarray(sigma_nn),
                label="NN",
                style={"color": "#1f77b4", "linestyle": "-", "linewidth": 1.0},
            ),
            TraceSpec(
                x=strain_arr, y=np.asarray(sigma_model),
                label=analytic_label,
                style={"color": "#d62728", "linestyle": "--", "linewidth": 0.8},
            ),
        ]
        plot_widget.plot_traces(specs)

        # Loading-window markers — two vertical lines at the first /
        # last sample whose in_window flag is true.  The plot widget
        # has no axvspan-equivalent across backends, so bracketing
        # lines are the portable substitute.
        if in_window is not None and hasattr(plot_widget, "add_reference_line"):
            window_mask = np.asarray(in_window).astype(bool)
            if window_mask.any():
                win_strains = strain_arr[window_mask]
                try:
                    plot_widget.add_reference_line(
                        "v", float(win_strains[0]),
                        color=window_color, linestyle=":", alpha=0.5,
                    )
                    plot_widget.add_reference_line(
                        "v", float(win_strains[-1]),
                        color=window_color, linestyle=":", alpha=0.5,
                    )
                except Exception:
                    logger.debug(
                        "Window reference lines skipped (backend lacks support)",
                        exc_info=True,
                    )

        if title is not None:
            plot_widget.set_title(title)
        plot_widget.set_xlabel(xlabel)
        plot_widget.set_ylabel(ylabel)
        plot_widget.enable_grid()
        plot_widget.refresh()
        return True
    except Exception as e:
        logger.warning("Failed to render residual overlay arrays: %s", e)
        return False


def plot_residual_overlay(
    plot_widget: BasePlotWidget,
    csv_path: Path,
    *,
    title: str | None = None,
    xlabel: str = "True Strain",
    ylabel: str = "Stress (MPa)",
    window_color: str = "green",
    analytic_label: str = "Model",
) -> bool:
    """Render the three-trace residual overlay from a per-test CSV.

    Thin wrapper around :func:`plot_residual_overlay_arrays` that
    handles the parse + missing-file fallback for the assessor's
    per-test CSV format.  See that function for rendering semantics.

    Parameters
    ----------
    plot_widget : BasePlotWidget
        Target plot — see :func:`plot_residual_overlay_arrays`.
    csv_path : Path
        Per-test residual CSV — typically built by
        :func:`residual_csv_path_for`.  Expected columns:
        ``strain`` / ``sigma_obs`` / ``sigma_nn`` / ``sigma_model``
        (legacy ``sigma_jc`` accepted) / ``in_window`` (others are
        ignored; ``in_window`` is optional).
    title, xlabel, ylabel, window_color
        Forwarded to :func:`plot_residual_overlay_arrays`.

    Returns
    -------
    bool
        ``True`` on a successful render, ``False`` when the CSV is
        missing, empty, or fails to parse.  Callers handle their own
        user-facing fallback (status messages, "CSV missing" titles,
        etc).
    """
    if not csv_path.exists():
        plot_widget.clear()
        logger.warning("Residual CSV missing at %s", csv_path)
        return False

    try:
        strain: list[float] = []
        sigma_obs: list[float] = []
        sigma_nn: list[float] = []
        sigma_model: list[float] = []
        in_window: list[int] = []
        with open(csv_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                strain.append(float(row["strain"]))
                sigma_obs.append(float(row["sigma_obs"]))
                sigma_nn.append(float(row["sigma_nn"]))
                # Back-compat: pre-rename residual CSVs carry "sigma_jc".
                sigma_model.append(
                    float(row.get("sigma_model", row.get("sigma_jc", "nan")))
                )
                try:
                    in_window.append(int(float(row["in_window"])))
                except (KeyError, ValueError):
                    in_window.append(0)
    except Exception as e:
        plot_widget.clear()
        logger.warning(
            "Failed to parse residual overlay CSV %s: %s", csv_path, e,
        )
        return False

    return plot_residual_overlay_arrays(
        plot_widget,
        strain=np.asarray(strain),
        sigma_obs=np.asarray(sigma_obs),
        sigma_nn=np.asarray(sigma_nn),
        sigma_model=np.asarray(sigma_model),
        in_window=np.asarray(in_window) if in_window else None,
        title=title,
        xlabel=xlabel,
        ylabel=ylabel,
        window_color=window_color,
        analytic_label=analytic_label,
    )
