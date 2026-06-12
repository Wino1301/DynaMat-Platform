"""
Backend-agnostic plotting widgets — Matplotlib + Plotly behind a shared base.

Role
----
Provides the platform's reusable plotting surface: an abstract
:class:`BasePlotWidget` orchestrating series management, axis-label
resolution, subplot composition, and config application; concrete
adapter subclasses :class:`MatplotlibPlotWidget` and (optional)
:class:`PlotlyPlotWidget` translate the shared API into the two
backends. Backend selection is driven by ``Config.PLOT_BACKEND`` with
explicit override at the call site via :func:`create_plot_widget`.

Side primitives:

* :class:`PlottingConfig` — dataclass holding figure / line / font /
  legend / grid styling
* :class:`TraceSpec` — declarative per-trace dataclass consumed by
  :meth:`BasePlotWidget.plot_traces` for batch panel rendering
* :class:`SeriesMetadataResolver` — resolves ontology
  ``dyn:`SeriesType`` URIs into axis labels and legend strings via
  ``DomainQueries`` + QUDT
* :class:`DataSeriesWidget` — pure storage container mapping
  ``dyn:`` series URIs to numpy arrays + unit + legend metadata
* :class:`PlotSettingsDialog` — runtime editor for :class:`PlottingConfig`
* :func:`create_plot_widget` — backend factory (with fallback)

Phase 3 of the widgets refactor promoted this package out of
``base/plotting/`` to top-level ``plotting/`` so consumers can compose
against it without going through the base namespace.

Ontology Terms
--------------
- ``dyn:Stress`` / ``dyn:Strain`` / ``dyn:Time`` — typical
  ``dyn:`SeriesType`` URIs the resolver converts into axis labels
- ``qudt:hasQuantityKind`` / ``qudt:unit`` — drive the unit symbol on
  axis labels via :class:`QUDTManager`

Related Modules
---------------
- :mod:`dynamat.config` — ``Config.PLOT_BACKEND`` chooses the default
  backend
- :mod:`dynamat.ontology.qudt` — supplies the
  :class:`QUDTManager` used by :class:`SeriesMetadataResolver`
- :mod:`dynamat.ontology.query.domain_queries` — supplies
  ``get_series_type_metadata`` consumed by :class:`SeriesMetadataResolver`
- :mod:`dynamat.gui.widgets.base.base_wizard_page` —
  :class:`BaseWizardPage._create_plot` is the primary in-tree caller
  of :func:`create_plot_widget`
"""

from .aggregate_band import plot_aggregate_band
from .base_plot_widget import BasePlotWidget
from .colormap_legend import ColormapLegend
from .data_series_widget import DataSeriesWidget
from .matplotlib_plot_widget import DataSeriesPlotWidget, MatplotlibPlotWidget
from .plot_settings_dialog import PlotSettingsDialog
from .plot_widget_factory import (
    create_plot_widget,
    get_available_backends,
    is_backend_available,
)
from .plotting_config import PlottingConfig
from .residual_overlay import (
    plot_residual_overlay,
    plot_residual_overlay_arrays,
    residual_csv_path_for,
)
from .series_metadata_resolver import SeriesMetadataResolver
from .trace_spec import TraceSpec

# Plotly widget is optional — requires `plotly` + `PyQtWebEngine`. When
# either is missing the symbol resolves to ``None`` so callers can do
# ``if PlotlyPlotWidget is None: ...`` without import-time failures.
try:
    from .plotly_plot_widget import PlotlyPlotWidget
except ImportError:
    PlotlyPlotWidget = None

__all__ = [
    "PlottingConfig",
    "PlotSettingsDialog",
    "BasePlotWidget",
    "MatplotlibPlotWidget",
    "DataSeriesPlotWidget",  # backwards-compat alias for MatplotlibPlotWidget
    "PlotlyPlotWidget",
    "create_plot_widget",
    "get_available_backends",
    "is_backend_available",
    "SeriesMetadataResolver",
    "DataSeriesWidget",
    "TraceSpec",
    "ColormapLegend",
    "plot_aggregate_band",
    "plot_residual_overlay",
    "plot_residual_overlay_arrays",
    "residual_csv_path_for",
]
