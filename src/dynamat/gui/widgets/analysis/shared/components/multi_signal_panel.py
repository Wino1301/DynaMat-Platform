"""
Universal multi-trace panel builder.

Role
----
Builds a list of :class:`TraceSpec` for any panel that shows N
labelled traces — whether they share a single x axis (e.g. raw
voltage signals on one time vector, training-loss curves on one
epoch axis) or each trace carries its own x (variant-comparison
recipes such as SHPB stress-strain with 1-wave / 3-wave / true-1w /
true-3w, or calibration with observed / NN / JC predictions per
test). The same :class:`SignalSpec` dataclass covers both modes;
panel-level ``x_series_uri`` / ``y_series_uri`` anchor the axes via
the ontology resolver and per-signal ``y_series_uri`` overrides for
mixed-quantity panels.

Empty signal lists are valid — they produce an empty trace list,
which when passed to :meth:`BasePlotWidget.plot_traces` clears the
panel and refreshes (via the default ``clear=True`` /
``refresh()``).

Ontology Terms
--------------
- ``dyn:`SeriesType`` — populated into :attr:`SignalSpec.y_series_uri`
  or the panel-level ``x_series_uri`` / ``y_series_uri`` to drive
  axis labels via the resolver

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.trace_spec` — supplies the
  :class:`TraceSpec` dataclass returned by :func:`multi_signal_specs`
- :mod:`dynamat.gui.widgets.plotting.base_plot_widget` —
  :meth:`BasePlotWidget.plot_traces` consumes the resulting list
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ....plotting import TraceSpec


@dataclass
class SignalSpec:
    """
    Per-trace description for a multi-signal panel.

    Either set :attr:`x` (per-signal x) or pass ``default_x`` to
    :func:`multi_signal_specs` (shared-x layouts). When :attr:`x`
    is ``None`` the panel falls back to ``default_x``.

    Parameters
    ----------
    label : str
        Legend label for the trace.
    y : np.ndarray
        Y-axis data.
    x : np.ndarray or None, optional
        Per-signal x array. When ``None`` the panel uses its
        ``default_x`` argument; if both are unset the panel raises.
    color : str or None, optional
        Line colour. ``None`` defers to the backend's default cycle.
    linestyle : str, optional
        Line style (``"-"``, ``"--"``, ``"-."``, ``":"``).
    linewidth : float, optional
        Line width in points.
    alpha : float, optional
        Opacity in ``[0, 1]``.
    uncertainty : tuple of (np.ndarray, np.ndarray) or None, optional
        ``(y_low, y_high)`` arrays for an uncertainty band, drawn via
        :meth:`BasePlotWidget.fill_between` between the trace and the
        next.
    uncertainty_style : dict or None, optional
        Styling kwargs for the band — recognised keys: ``color``,
        ``alpha``, ``label``.
    y_series_uri : str or None, optional
        Per-signal ``dyn:`SeriesType`` URI. Overrides the panel-level
        ``y_series_uri`` for THIS trace's axis label resolution. Use
        when traces in the same panel describe different quantities
        (e.g. multi-signal panel with one stress + one velocity
        trace).

    See Also
    --------
    multi_signal_specs : Consumer.
    """

    label: str
    y: np.ndarray
    x: Optional[np.ndarray] = None
    color: Optional[str] = None
    linestyle: str = "-"
    linewidth: float = 1.5
    alpha: float = 1.0
    uncertainty: Optional[Tuple[np.ndarray, np.ndarray]] = None
    uncertainty_style: Optional[Dict[str, Any]] = None
    y_series_uri: Optional[str] = None


def multi_signal_specs(
    signals: Iterable[SignalSpec],
    *,
    default_x: Optional[np.ndarray] = None,
    x_series_uri: Optional[str] = None,
    y_series_uri: Optional[str] = None,
) -> List[TraceSpec]:
    """
    Build TraceSpecs for a multi-trace panel.

    The first trace anchors the panel-level ontology URIs so the plot
    widget's resolver sets the axis labels once. Subsequent traces
    inherit the axes (their ``x_series_uri`` / ``y_series_uri`` are
    set to ``None``) unless a :attr:`SignalSpec.y_series_uri` is set
    on the individual signal — that takes precedence for that
    trace's y-axis label.

    Parameters
    ----------
    signals : iterable of SignalSpec
        Per-trace descriptions. Empty is valid and produces ``[]``.
    default_x : np.ndarray or None, optional
        Fallback x array used when a signal's :attr:`SignalSpec.x` is
        ``None``. Sliced to ``y``'s length.
    x_series_uri : str or None, optional
        Panel-level x-axis ``dyn:`SeriesType`` URI. Applied to the
        first trace only.
    y_series_uri : str or None, optional
        Panel-level y-axis ``dyn:`SeriesType`` URI. Applied to the
        first trace only (subsequent traces may override per-signal).

    Returns
    -------
    list of TraceSpec
        Ready to pass to :meth:`BasePlotWidget.plot_traces`.

    Raises
    ------
    ValueError
        If a signal has neither a per-signal x nor a panel-level
        ``default_x``.

    Examples
    --------
    Velocity panel — three signals share the time vector::

        from dynamat.gui.widgets.analysis.shared.components import (
            SignalSpec, multi_signal_specs,
        )

        specs = multi_signal_specs(
            [
                SignalSpec('Input face', y=v_in, color='blue',
                           y_series_uri='dyn:InputFaceVelocity'),
                SignalSpec('Output face', y=v_out, color='red'),
                SignalSpec('Deformation', y=v_def, color='green',
                           linestyle='--'),
            ],
            default_x=time,
            x_series_uri='dyn:Time',
        )
        plot.plot_traces(specs)

    Stress-strain panel — each variant carries its own x::

        specs = multi_signal_specs(
            [
                SignalSpec('1-wave', x=strain_1w, y=stress_1w,
                           color='blue', linewidth=2.0,
                           uncertainty=(stress_1w * (1 - u),
                                        stress_1w * (1 + u)),
                           uncertainty_style={'color': 'blue',
                                              'alpha': 0.12}),
                SignalSpec('3-wave', x=strain_3w, y=stress_3w,
                           color='blue', linestyle='--', alpha=0.7),
                SignalSpec('True 1-wave', x=true_strain_1w,
                           y=true_stress_1w, color='red'),
            ],
            x_series_uri='dyn:Strain',
            y_series_uri='dyn:Stress',
        )
        plot.plot_traces(specs)
    """
    specs: List[TraceSpec] = []
    for idx, sig in enumerate(signals):
        x_arr = sig.x if sig.x is not None else default_x
        if x_arr is None:
            raise ValueError(
                f"SignalSpec {sig.label!r} has no x and no default_x supplied"
            )
        x = x_arr[: len(sig.y)] if len(x_arr) > len(sig.y) else x_arr

        # First trace anchors the axes via panel-level URIs.
        x_uri = x_series_uri if idx == 0 else None
        # Per-signal y-uri override always wins; otherwise only the
        # first trace inherits the panel-level y URI.
        if sig.y_series_uri is not None:
            y_uri = sig.y_series_uri
        elif idx == 0:
            y_uri = y_series_uri
        else:
            y_uri = None

        specs.append(
            TraceSpec(
                x=x,
                y=sig.y,
                x_series_uri=x_uri,
                y_series_uri=y_uri,
                label=sig.label,
                style={
                    "color": sig.color,
                    "linestyle": sig.linestyle,
                    "linewidth": sig.linewidth,
                    "alpha": sig.alpha,
                },
                uncertainty=sig.uncertainty,
                uncertainty_style=dict(sig.uncertainty_style)
                if sig.uncertainty_style
                else {},
            )
        )
    return specs
