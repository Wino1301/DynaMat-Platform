"""
Declarative trace specification for batch plotting.

Role
----
Holds a single self-contained description of one trace — arrays, the
ontology URIs that drive axis labels and legend text, an optional
per-trace unit override, line styling, and an optional uncertainty
band. Consumed by :meth:`BasePlotWidget.plot_traces`, which renders a
list of :class:`TraceSpec` instances in one call.

The dataclass exists so callers can build a panel declaratively
instead of chaining ``add_trace`` / ``fill_between`` / ``enable_grid``
/ ``enable_legend`` / ``refresh`` imperatively. Per-trace fields keep
ontology metadata, numerical data, and styling colocated; the
:meth:`BasePlotWidget.plot_traces` method dispatches each spec to the
existing per-trace primitives so backends require no changes.

Ontology Terms
--------------
- ``dyn:`SeriesType`` — populated into :attr:`x_series_uri` /
  :attr:`y_series_uri` to drive axis labels via
  :class:`SeriesMetadataResolver`
- ``qudt:Unit`` — :attr:`x_unit_uri` / :attr:`y_unit_uri` override the
  series-default unit for axis labels (use case: data converted at
  runtime to a non-default unit)

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.base_plot_widget` —
  :meth:`BasePlotWidget.plot_traces` is the primary consumer
- :mod:`dynamat.gui.widgets.plotting.series_metadata_resolver` —
  resolves :attr:`y_series_uri` + :attr:`y_unit_uri` to the axis label
  string
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class TraceSpec:
    """
    Declarative description of a single trace.

    Group a trace's data, ontology metadata, styling, and optional
    uncertainty band in one object so :meth:`BasePlotWidget.plot_traces`
    can render whole panels from a list. Per-trace fields stay
    optional — only :attr:`x` and :attr:`y` are required.

    Parameters
    ----------
    x : np.ndarray
        X-axis data array.
    y : np.ndarray
        Y-axis data array.
    x_series_uri : str or None, optional
        ``dyn:`SeriesType`` URI for the x-axis (e.g. ``'dyn:Time'``).
        When set, drives the x-axis label via the resolver.
    y_series_uri : str or None, optional
        ``dyn:`SeriesType`` URI for the y-axis (e.g. ``'dyn:Stress'``).
        When set, drives the y-axis label and the auto-generated
        legend text.
    x_unit_uri : str or None, optional
        ``qudt:Unit`` URI overriding the x-series default unit for the
        axis label (e.g. ``'unit:GigaPA'`` when data has been converted
        from MPa). Ignored when :attr:`x_series_uri` is ``None``.
    y_unit_uri : str or None, optional
        ``qudt:Unit`` URI overriding the y-series default unit for the
        axis label. Ignored when :attr:`y_series_uri` is ``None``.
    label : str or None, optional
        Legend label override. When ``None`` and :attr:`y_series_uri`
        is set, the resolver generates the label from the series
        legend template (substituting :attr:`analysis_method` if
        present).
    analysis_method : str or None, optional
        Substituted into the series legend template's
        ``{analysis_method}`` placeholder (e.g. ``'1-wave'`` →
        ``'Engineering Stress (1-wave)'``).
    style : dict, optional
        Line styling kwargs forwarded to ``add_trace`` / the backend.
        Recognised keys: ``color``, ``linestyle``, ``linewidth``,
        ``alpha``, ``marker``. Empty dict → backend defaults.
    uncertainty : tuple of (np.ndarray, np.ndarray) or None, optional
        ``(y_low, y_high)`` arrays for an uncertainty band drawn via
        ``fill_between``. Same length as :attr:`y`.
    uncertainty_style : dict, optional
        Styling kwargs for the uncertainty band. Recognised keys:
        ``color``, ``alpha``, ``label``. When :attr:`uncertainty` is
        ``None`` this field is unused.

    See Also
    --------
    BasePlotWidget.plot_traces : Renders a list of specs in one call.
    BasePlotWidget.add_ontology_trace : Per-trace primitive used
        internally by :meth:`plot_traces`.

    Examples
    --------
    Build a stress-strain panel with two traces and an uncertainty
    band on the first::

        from dynamat.gui.widgets.plotting import TraceSpec

        specs = [
            TraceSpec(
                x=strain_1w, y=stress_1w,
                x_series_uri='dyn:Strain', y_series_uri='dyn:Stress',
                analysis_method='1-wave',
                style={'color': 'blue', 'linewidth': 2.0},
                uncertainty=(stress_1w * (1 - rel_unc),
                             stress_1w * (1 + rel_unc)),
                uncertainty_style={'color': 'blue', 'alpha': 0.12,
                                   'label': f'±{rel_unc:.2%}'},
            ),
            TraceSpec(
                x=strain_3w, y=stress_3w,
                label='3-wave',
                style={'color': 'blue', 'linestyle': '--',
                       'linewidth': 2.0, 'alpha': 0.7},
            ),
        ]
        plot.plot_traces(specs)

    Override a trace's display unit at runtime::

        TraceSpec(
            x=time, y=stress_GPa,
            x_series_uri='dyn:Time', y_series_uri='dyn:Stress',
            y_unit_uri='unit:GigaPA',  # data converted from MPa
            label='1-wave (GPa)',
        )
    """

    x: np.ndarray
    y: np.ndarray
    x_series_uri: Optional[str] = None
    y_series_uri: Optional[str] = None
    x_unit_uri: Optional[str] = None
    y_unit_uri: Optional[str] = None
    label: Optional[str] = None
    analysis_method: Optional[str] = None
    style: Dict[str, Any] = field(default_factory=dict)
    uncertainty: Optional[Tuple[np.ndarray, np.ndarray]] = None
    uncertainty_style: Dict[str, Any] = field(default_factory=dict)
