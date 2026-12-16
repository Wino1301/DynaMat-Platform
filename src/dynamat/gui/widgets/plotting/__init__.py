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

Notes
-----
**Lazy-import contract.**  Every public symbol resolves on first
attribute access via the ``__getattr__`` hook; importing this package
costs nothing beyond the module object itself.  This matters because
the package is reached from the *startup* path — ``specimen_form`` →
``widgets`` → ``forms`` → ``base`` → ``base_wizard_page`` → here — and
eagerly importing the submodules pulled in pandas (via
:mod:`.aggregate_band` → :mod:`dynamat.analysis`), matplotlib, plotly,
and pyarrow before the main window could paint.  Measured at ~1.5 s of
a ~2.7 s ``import dynamat.gui.main_window``, for a stack that nothing
on the landing screen draws with.

Consequences for callers:

* ``from ...plotting import create_plot_widget`` at *module* level in a
  module that is itself on the startup path re-creates the problem —
  the ``from ... import`` forces resolution immediately.  Import inside
  the function that plots instead.
* :data:`PlotlyPlotWidget` keeps its optional-dependency contract: it
  resolves to ``None`` when ``plotly`` / ``PyQtWebEngine`` are absent
  rather than raising, so ``if PlotlyPlotWidget is None:`` still works.
"""

from typing import TYPE_CHECKING, Any

# Lazy-import table: public name → submodule providing it.  Resolved on
# first attribute access by the ``__getattr__`` hook below.
_LAZY = {
    "BasePlotWidget": ".base_plot_widget",
    "ColorByCombo": ".color_by",
    "ColorByLegend": ".color_by",
    "ColormapLegend": ".colormap_legend",
    "DataSeriesPlotWidget": ".matplotlib_plot_widget",  # back-compat alias
    "DataSeriesWidget": ".data_series_widget",
    "MatplotlibPlotWidget": ".matplotlib_plot_widget",
    "PlotSettingsDialog": ".plot_settings_dialog",
    "PlottingConfig": ".plotting_config",
    "SeriesMetadataResolver": ".series_metadata_resolver",
    "TraceSpec": ".trace_spec",
    "create_plot_widget": ".plot_widget_factory",
    "field_colors": ".color_by",
    "get_available_backends": ".plot_widget_factory",
    "is_backend_available": ".plot_widget_factory",
    "plot_aggregate_band": ".aggregate_band",
    "plot_residual_overlay": ".residual_overlay",
    "plot_residual_overlay_arrays": ".residual_overlay",
    "residual_csv_path_for": ".residual_overlay",
    "value_colors": ".color_by",
}

# Optional symbols — a missing third-party backend resolves to ``None``
# instead of raising, preserving the pre-lazy import-time behaviour.
_OPTIONAL = {
    "PlotlyPlotWidget": ".plotly_plot_widget",
}

# Type checkers and IDEs do not run ``__getattr__``; this block gives
# them the real symbols while runtime stays lazy.
if TYPE_CHECKING:  # pragma: no cover
    from .aggregate_band import plot_aggregate_band
    from .base_plot_widget import BasePlotWidget
    from .color_by import ColorByCombo, ColorByLegend, field_colors, value_colors
    from .colormap_legend import ColormapLegend
    from .data_series_widget import DataSeriesWidget
    from .matplotlib_plot_widget import DataSeriesPlotWidget, MatplotlibPlotWidget
    from .plot_settings_dialog import PlotSettingsDialog
    from .plot_widget_factory import (
        create_plot_widget,
        get_available_backends,
        is_backend_available,
    )
    from .plotly_plot_widget import PlotlyPlotWidget
    from .plotting_config import PlottingConfig
    from .residual_overlay import (
        plot_residual_overlay,
        plot_residual_overlay_arrays,
        residual_csv_path_for,
    )
    from .series_metadata_resolver import SeriesMetadataResolver
    from .trace_spec import TraceSpec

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
    "ColorByCombo",
    "ColorByLegend",
    "field_colors",
    "value_colors",
    "plot_aggregate_band",
    "plot_residual_overlay",
    "plot_residual_overlay_arrays",
    "residual_csv_path_for",
]


def __getattr__(name: str) -> Any:
    """Resolve a public plotting symbol on first access.

    Subsequent accesses are served from the module's own namespace:
    ``importlib.import_module`` caches the submodule and the resolved
    value is bound into ``globals()`` here.

    Raises
    ------
    AttributeError
        If *name* is in neither :data:`_LAZY` nor :data:`_OPTIONAL` —
        matching Python's default attribute-access semantics.
    """
    import importlib

    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name], __package__), name)
    elif name in _OPTIONAL:
        try:
            value = getattr(importlib.import_module(_OPTIONAL[name], __package__), name)
        except ImportError:
            # Optional backend absent — callers test ``is None``.
            value = None
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = value
    return value


def __dir__() -> list:
    """Expose the lazy names to ``dir()`` and interactive autocomplete."""
    return sorted(__all__)
