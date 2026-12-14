"""
Abstract orchestrator for backend-agnostic plotting.

Role
----
Defines the shared API every plotting backend implements. Holds the
:class:`PlottingConfig` instance, the :class:`SeriesMetadataResolver`
shared by all subclasses, and the trace / subplot bookkeeping that
doesn't depend on the rendering backend. Subclasses (matplotlib,
plotly) override only the rendering-side abstract methods —
``add_trace``, ``set_axis_series``, ``refresh``, etc. — keeping each
backend a thin adapter on top of this orchestration.

Ontology Terms
--------------
- ``dyn:`SeriesType`` (e.g. ``dyn:Stress``, ``dyn:Strain``,
  ``dyn:Time``) — drive axis labels and legend strings via the
  :class:`SeriesMetadataResolver`

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.plotting_config` — supplies
  :class:`PlottingConfig`
- :mod:`dynamat.gui.widgets.plotting.series_metadata_resolver` —
  supplies :class:`SeriesMetadataResolver`
- :mod:`dynamat.gui.widgets.plotting.matplotlib_plot_widget` /
  :mod:`~dynamat.gui.widgets.plotting.plotly_plot_widget` —
  concrete backend adapters
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QWidget

from rdflib import URIRef

from .plotting_config import PlottingConfig
from .series_metadata_resolver import SeriesMetadataResolver
from .trace_spec import TraceSpec

logger = logging.getLogger(__name__)


class BasePlotWidget(QWidget):
    """
    Abstract base class for backend-agnostic plot widgets.

    Holds the shared :class:`PlottingConfig`, the ontology-aware
    :class:`SeriesMetadataResolver`, the trace / subplot bookkeeping
    state, and the concrete helper methods (:meth:`add_ontology_trace`,
    :meth:`get_trace_ids`, :meth:`apply_config`) that don't need to
    know about the rendering backend. Subclasses override the abstract
    rendering-side methods (:meth:`_setup_ui`, :meth:`set_axis_series`,
    :meth:`add_trace`, :meth:`refresh`, …) so each backend can stay a
    thin adapter.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Source for ``dyn:`SeriesType`` metadata used by axis labels.
    qudt_manager : QUDTManager
        Source for unit symbols used by axis labels.
    figsize : tuple of float or None, optional
        Override for ``config.figsize``. Wins when both are supplied.
    show_toolbar : bool, optional
        Whether to show the backend's navigation toolbar; default
        ``True``.
    parent : QWidget or None, optional
        Standard Qt parent.
    config : PlottingConfig or None, optional
        Style configuration. Defaults to a fresh
        :class:`PlottingConfig` with platform defaults.

    Attributes
    ----------
    config : PlottingConfig
        Active style configuration.
    figsize : tuple of float
        Effective figure size (constructor override or
        ``config.figsize``).
    resolver : SeriesMetadataResolver
        Shared resolver. Subclasses reuse this rather than building
        their own.
    controlled_materials : callable returning list of str
        Names the export-controlled materials now plotted, for the warning
        before their data is exported. The owner of the plot sets it; the
        default names none.
    traceClicked : pyqtSignal[str, float, float]
        Emitted with ``(trace_id, x, y)`` on click.
    rangeSelected : pyqtSignal[float, float]
        Emitted with ``(x0, x1)`` after a range selection.
    plotUpdated : pyqtSignal
        Emitted after a successful :meth:`refresh`.
    cursorMoved : pyqtSignal[float, float]
        ``(x, y)`` cursor position over the plot area.

    See Also
    --------
    MatplotlibPlotWidget : Matplotlib adapter.
    PlotlyPlotWidget : Plotly adapter (optional, requires plotly +
        PyQtWebEngine).

    Notes
    -----
    Abstract methods raise :class:`NotImplementedError` when called
    on the base class. Subclasses MUST implement every abstract
    method listed in the "Methods to be implemented" section below;
    optional override hooks provide no-op defaults.
    """

    # Signals
    traceClicked = pyqtSignal(str, float, float)  # uri, x, y
    rangeSelected = pyqtSignal(float, float)       # x0, x1
    plotUpdated = pyqtSignal()
    cursorMoved = pyqtSignal(float, float)         # x, y

    # Default plot styling (used when no PlottingConfig is provided)
    DEFAULT_FIGSIZE = (10, 6)
    DEFAULT_DPI = 100
    DEFAULT_LINE_WIDTH = 1.5
    DEFAULT_GRID_ALPHA = 0.3

    def __init__(
        self,
        ontology_manager,
        qudt_manager,
        figsize: Tuple[float, float] = None,
        show_toolbar: bool = True,
        parent=None,
        config: PlottingConfig = None
    ):
        """
        Initialize the plot widget.

        Args:
            ontology_manager: OntologyManager for SeriesType queries
            qudt_manager: QUDTManager for unit symbol resolution
            figsize: Figure size tuple (width, height) in inches
            show_toolbar: Whether to show the navigation toolbar
            parent: Parent widget
            config: Optional PlottingConfig for styling defaults
        """
        super().__init__(parent)

        self.ontology_manager = ontology_manager
        self.qudt_manager = qudt_manager
        self.config = config or PlottingConfig()

        # Use config values, with explicit figsize taking precedence
        self.figsize = figsize or self.config.figsize

        self.show_toolbar = show_toolbar

        # Create metadata resolver for axis labels (shared by all subclasses)
        self.resolver = SeriesMetadataResolver(ontology_manager, qudt_manager)

        # Trace management
        self._traces: Dict[str, Dict[str, Any]] = {}

        # Subplot configuration
        self._subplot_rows = 1
        self._subplot_cols = 1
        self._active_subplot = 0

        # Axis configuration per subplot
        self._axis_config: Dict[int, Dict[str, str]] = {}

        # Export-controlled materials now plotted; the owner knows them
        self.controlled_materials: Callable[[], List[str]] = list

    # =========================================================================
    # Methods to be implemented by subclasses
    # =========================================================================

    def _setup_ui(self, show_toolbar: bool):
        """Setup the widget UI. Must be called in subclass __init__."""
        raise NotImplementedError("Subclass must implement _setup_ui()")

    def set_axis_series(
        self,
        x_series_type: str,
        y_series_type: str,
        x_unit: str = None,
        y_unit: str = None,
        subplot_idx: int = None
    ):
        """
        Configure axis labels from SeriesType URIs.

        Args:
            x_series_type: SeriesType URI for x-axis (e.g., 'dyn:Strain')
            y_series_type: SeriesType URI for y-axis (e.g., 'dyn:Stress')
            x_unit: Override x-axis unit URI (optional)
            y_unit: Override y-axis unit URI (optional)
            subplot_idx: Subplot index, or None for active subplot
        """
        raise NotImplementedError("Subclass must implement set_axis_series()")

    def add_trace(
        self,
        x_data: np.ndarray,
        y_data: np.ndarray,
        uri: str = None,
        label: str = None,
        color: str = None,
        linestyle: str = '-',
        linewidth: float = None,
        alpha: float = 1.0,
        marker: str = None,
        subplot_idx: int = None
    ) -> str:
        """
        Add a data trace to the plot.

        Args:
            x_data: X-axis data array
            y_data: Y-axis data array
            uri: Optional URI identifying the data series
            label: Legend label for the trace
            color: Line color
            linestyle: Line style ('-', '--', '-.', ':')
            linewidth: Line width in points
            alpha: Opacity (0.0 to 1.0)
            marker: Marker style (None, 'o', 's', etc.)
            subplot_idx: Subplot index, or None for active subplot

        Returns:
            Trace ID string for later reference
        """
        raise NotImplementedError("Subclass must implement add_trace()")

    def add_trace_from_container(
        self,
        data_container,
        x_uri: Union[URIRef, str],
        y_uri: Union[URIRef, str],
        label: str = None,
        color: str = None,
        linestyle: str = '-',
        linewidth: float = None,
        alpha: float = 1.0,
        marker: str = None,
        x_unit_uri: str = None,
        y_unit_uri: str = None,
        subplot_idx: int = None
    ) -> Optional[str]:
        """
        Add a trace from a DataSeriesWidget container.

        When ``x_uri`` / ``y_uri`` are SeriesType URIs the corresponding
        axis labels are set via the resolver (mirroring
        :meth:`add_ontology_trace`). ``x_unit_uri`` / ``y_unit_uri``
        override the series-default unit for the axis label.

        Args:
            data_container: DataSeriesWidget containing the data
            x_uri: URI of the x-axis series
            y_uri: URI of the y-axis series
            label: Legend label (optional)
            color: Line color
            linestyle: Line style
            linewidth: Line width
            alpha: Opacity
            marker: Marker style
            x_unit_uri: QUDT unit URI overriding the x-series default unit
                for the axis label.
            y_unit_uri: QUDT unit URI overriding the y-series default unit
                for the axis label.
            subplot_idx: Subplot index

        Returns:
            Trace ID string, or None if series not found
        """
        raise NotImplementedError("Subclass must implement add_trace_from_container()")

    def remove_trace(self, trace_id: str) -> bool:
        """
        Remove a trace from the plot.

        Args:
            trace_id: ID returned by add_trace

        Returns:
            True if trace was removed, False if not found
        """
        raise NotImplementedError("Subclass must implement remove_trace()")

    def clear_traces(self, subplot_idx: int = None):
        """
        Clear all traces from a subplot (or all subplots).

        Their bands, and the reference lines and spans, go with them.

        Args:
            subplot_idx: Specific subplot to clear, or None for all
        """
        raise NotImplementedError("Subclass must implement clear_traces()")

    def add_reference_line(
        self,
        orientation: str,
        value: float,
        color: str = 'k',
        linestyle: str = '--',
        linewidth: float = 0.5,
        alpha: float = 0.5,
        label: str = None,
        subplot_idx: int = None
    ):
        """
        Add a horizontal or vertical reference line.

        Args:
            orientation: 'h'/'horizontal' or 'v'/'vertical'
            value: Position of the line
            color: Line color
            linestyle: Line style
            linewidth: Line width
            alpha: Opacity
            label: Legend label (optional)
            subplot_idx: Subplot index
        """
        raise NotImplementedError("Subclass must implement add_reference_line()")

    def configure_subplot(self, rows: int, cols: int):
        """
        Configure subplot layout.

        Args:
            rows: Number of rows
            cols: Number of columns
        """
        raise NotImplementedError("Subclass must implement configure_subplot()")

    def set_active_subplot(self, idx: int):
        """
        Set the active subplot for subsequent operations.

        Args:
            idx: Subplot index (0-based, row-major order)
        """
        raise NotImplementedError("Subclass must implement set_active_subplot()")

    def refresh(self):
        """Refresh the plot canvas."""
        raise NotImplementedError("Subclass must implement refresh()")

    def save_figure(self, filepath: str, dpi: int = None, **kwargs):
        """
        Save the figure to a file.

        Args:
            filepath: Output file path
            dpi: Resolution in dots per inch (None = use config.dpi)
            **kwargs: Additional backend-specific arguments
        """
        raise NotImplementedError("Subclass must implement save_figure()")

    def clear(self):
        """Clear all content from all subplots."""
        raise NotImplementedError("Subclass must implement clear()")

    def fill_between(
        self,
        x: np.ndarray,
        y_low: np.ndarray,
        y_high: np.ndarray,
        color: str = None,
        alpha: float = 0.3,
        label: str = None,
        subplot_idx: int = None
    ):
        """
        Add a filled region between two curves (e.g., uncertainty bands).

        Args:
            x: X-axis data array
            y_low: Lower bound y-data array
            y_high: Upper bound y-data array
            color: Fill color
            alpha: Fill opacity (0.0 to 1.0)
            label: Legend label (optional)
            subplot_idx: Subplot index, or None for active subplot
        """
        raise NotImplementedError("Subclass must implement fill_between()")

    def apply_style_preset(self, preset_name: str):
        """
        Apply a named style preset.

        Args:
            preset_name: Style preset name (e.g., 'seaborn-v0_8-whitegrid', 'ggplot')
        """
        raise NotImplementedError("Subclass must implement apply_style_preset()")

    def set_tick_params(self, axis: str = 'both', labelsize: float = None, subplot_idx: int = None):
        """
        Configure tick label parameters.

        Args:
            axis: Which axis to configure ('x', 'y', or 'both')
            labelsize: Font size for tick labels
            subplot_idx: Subplot index, or None for active subplot
        """
        raise NotImplementedError("Subclass must implement set_tick_params()")

    # =========================================================================
    # Concrete Methods - Shared by all implementations
    # =========================================================================

    def get_trace_ids(self, subplot_idx: int = None) -> List[str]:
        """Get list of trace IDs for a subplot (or all)."""
        if subplot_idx is None:
            return list(self._traces.keys())
        return [tid for tid, info in self._traces.items()
                if info.get('subplot_idx') == subplot_idx]

    def get_active_subplot(self) -> int:
        """Get the current active subplot index."""
        return self._active_subplot

    def get_subplot_count(self) -> int:
        """Get total number of subplots."""
        return self._subplot_rows * self._subplot_cols

    def add_ontology_trace(
        self,
        x_data: np.ndarray,
        y_data: np.ndarray,
        x_series_type_uri: str = None,
        y_series_type_uri: str = None,
        label: str = None,
        color: str = None,
        linestyle: str = '-',
        linewidth: float = None,
        alpha: float = 1.0,
        marker: str = None,
        analysis_method: str = None,
        x_unit_uri: str = None,
        y_unit_uri: str = None,
        subplot_idx: int = None
    ) -> str:
        """
        Add a trace with ontology-driven axis labels and legend text.

        Automatically resolves axis labels from SeriesType URIs and generates
        legend text using the ontology's legend templates. ``x_unit_uri`` /
        ``y_unit_uri`` override the SeriesType's default unit for the axis
        label (use case: data has been converted at runtime to a non-default
        unit).

        Args:
            x_data: X-axis data array
            y_data: Y-axis data array
            x_series_type_uri: SeriesType URI for x-axis (e.g., 'dyn:Time')
            y_series_type_uri: SeriesType URI for y-axis (e.g., 'dyn:Stress')
            label: Legend label override (auto-resolved if None)
            color: Line color
            linestyle: Line style ('-', '--', '-.', ':')
            linewidth: Line width in points
            alpha: Opacity (0.0 to 1.0)
            marker: Marker style (None, 'o', 's', etc.)
            analysis_method: Analysis method for legend (e.g., '1-wave', '3-wave')
            x_unit_uri: QUDT unit URI overriding the x-series default unit
                for the axis label. Ignored when ``x_series_type_uri`` is None.
            y_unit_uri: QUDT unit URI overriding the y-series default unit
                for the axis label. Ignored when ``y_series_type_uri`` is None.
            subplot_idx: Subplot index, or None for active subplot

        Returns:
            Trace ID string for later reference

        Example:
            >>> plot.add_ontology_trace(
            ...     strain, stress,
            ...     x_series_type_uri='dyn:Strain',
            ...     y_series_type_uri='dyn:Stress',
            ...     analysis_method='1-wave',
            ...     color='blue'
            ... )
            # Auto-sets xlabel="Strain", ylabel="Stress (MPa)", legend="Engineering Stress (1-wave)"

            >>> # Runtime unit override (data converted MPa -> GPa)
            >>> plot.add_ontology_trace(
            ...     strain, stress_GPa,
            ...     x_series_type_uri='dyn:Strain',
            ...     y_series_type_uri='dyn:Stress',
            ...     y_unit_uri='unit:GigaPA',
            ... )
            # ylabel becomes "Stress (GPa)"
        """
        if x_series_type_uri:
            x_label = (
                self.resolver.get_axis_label_with_custom_unit(x_series_type_uri, x_unit_uri)
                if x_unit_uri
                else self.resolver.get_axis_label(x_series_type_uri)
            )
            self.set_xlabel(x_label, subplot_idx=subplot_idx)
        if y_series_type_uri:
            y_label = (
                self.resolver.get_axis_label_with_custom_unit(y_series_type_uri, y_unit_uri)
                if y_unit_uri
                else self.resolver.get_axis_label(y_series_type_uri)
            )
            self.set_ylabel(y_label, subplot_idx=subplot_idx)
        if label is None and y_series_type_uri:
            label = self.resolver.get_legend_text(y_series_type_uri, analysis_method)

        return self.add_trace(
            x_data, y_data,
            label=label, color=color,
            linestyle=linestyle, linewidth=linewidth,
            alpha=alpha, marker=marker,
            subplot_idx=subplot_idx
        )

    def plot_traces(
        self,
        specs: List[TraceSpec],
        *,
        clear: bool = True,
        grid: bool = True,
        legend: bool = True,
        autoscale: bool = True,
        subplot_idx: int = None
    ) -> List[str]:
        """
        Render a panel from a list of :class:`TraceSpec` declarations.

        Higher-level entry point that replaces the imperative ``clear``
        / ``add_trace`` × N / ``fill_between`` × N / ``enable_grid`` /
        ``enable_legend`` / ``refresh`` chain with a single declarative
        call. Each spec is dispatched to :meth:`add_ontology_trace`
        (when its series URIs are populated) or :meth:`add_trace`
        otherwise; ``uncertainty`` triggers an additional
        :meth:`fill_between`.

        Defaults match the empirical pattern in existing pages: clear
        before drawing, enable grid + legend after drawing, then
        refresh. Set any flag to ``False`` to opt out — e.g. pass
        ``clear=False`` to overlay specs onto an existing panel.

        Parameters
        ----------
        specs : list of TraceSpec
            Declarative trace descriptions. Empty list → no traces are
            drawn but ``clear`` / ``grid`` / ``legend`` / ``refresh``
            still fire per their flags.
        clear : bool, optional
            If True (default), :meth:`clear_traces` runs on
            ``subplot_idx`` before any specs are drawn. It also removes
            the reference lines: add those after this call.
        grid : bool, optional
            If True (default), :meth:`enable_grid` runs after specs are
            drawn.
        legend : bool, optional
            If True (default), :meth:`enable_legend` runs after specs
            are drawn.
        subplot_idx : int or None, optional
            Subplot to render into; defaults to the active subplot.
            Forwarded to every per-trace call.

        Returns
        -------
        list of str
            Trace IDs returned by :meth:`add_trace`, in spec order.
            Uncertainty fills do not produce IDs and are not included.

        See Also
        --------
        TraceSpec : Per-trace declaration consumed here.
        add_ontology_trace : Per-trace primitive used when a spec has
            series URIs.
        add_trace : Per-trace primitive used when a spec has no URIs.
        fill_between : Used for the uncertainty band.

        Examples
        --------
        >>> from dynamat.gui.widgets.plotting import TraceSpec
        >>> specs = [
        ...     TraceSpec(
        ...         x=strain_1w, y=stress_1w,
        ...         x_series_uri='dyn:Strain', y_series_uri='dyn:Stress',
        ...         analysis_method='1-wave',
        ...         style={'color': 'blue', 'linewidth': 2.0},
        ...         uncertainty=(stress_1w * 0.95, stress_1w * 1.05),
        ...         uncertainty_style={'color': 'blue', 'alpha': 0.12,
        ...                            'label': '±5%'},
        ...     ),
        ...     TraceSpec(
        ...         x=strain_3w, y=stress_3w,
        ...         label='3-wave',
        ...         style={'color': 'blue', 'linestyle': '--', 'alpha': 0.7},
        ...     ),
        ... ]
        >>> trace_ids = plot.plot_traces(specs)  # doctest: +SKIP
        """
        if clear:
            self.clear_traces(subplot_idx=subplot_idx)

        trace_ids: List[str] = []

        for spec in specs:
            style = dict(spec.style) if spec.style else {}
            if spec.x_series_uri or spec.y_series_uri:
                trace_id = self.add_ontology_trace(
                    spec.x, spec.y,
                    x_series_type_uri=spec.x_series_uri,
                    y_series_type_uri=spec.y_series_uri,
                    label=spec.label,
                    analysis_method=spec.analysis_method,
                    x_unit_uri=spec.x_unit_uri,
                    y_unit_uri=spec.y_unit_uri,
                    color=style.get('color'),
                    linestyle=style.get('linestyle', '-'),
                    linewidth=style.get('linewidth'),
                    alpha=style.get('alpha', 1.0),
                    marker=style.get('marker'),
                    subplot_idx=subplot_idx,
                )
            else:
                trace_id = self.add_trace(
                    spec.x, spec.y,
                    label=spec.label,
                    color=style.get('color'),
                    linestyle=style.get('linestyle', '-'),
                    linewidth=style.get('linewidth'),
                    alpha=style.get('alpha', 1.0),
                    marker=style.get('marker'),
                    subplot_idx=subplot_idx,
                )
            if trace_id is not None:
                trace_ids.append(trace_id)

            if spec.uncertainty is not None:
                y_low, y_high = spec.uncertainty
                unc_style = dict(spec.uncertainty_style) if spec.uncertainty_style else {}
                self.fill_between(
                    spec.x, y_low, y_high,
                    color=unc_style.get('color'),
                    alpha=unc_style.get('alpha', 0.3),
                    label=unc_style.get('label'),
                    subplot_idx=subplot_idx,
                )

        if grid:
            self.enable_grid(subplot_idx=subplot_idx)
        if legend:
            self.enable_legend(subplot_idx=subplot_idx)
        if autoscale:
            # Force the visible axis range to fit the freshly-drawn data.
            # Matplotlib disables autoscale after a manual set_*lim or a
            # toolbar zoom; without this call those limits stick across
            # clear_traces + redraw, capping the displayed range even
            # when new data extends further (observed on the SHPB pulse
            # detection page: voltage signals beyond ±4V rendered as
            # flat-topped traces because a prior view fixed ylim there).
            self.autoscale_view(subplot_idx=subplot_idx)
        self.refresh()

        return trace_ids

    # =========================================================================
    # Optional Methods - Can be overridden by subclasses
    # =========================================================================

    def set_xlabel(self, label: str, fontsize: float = None, subplot_idx: int = None):
        """Set x-axis label directly."""
        pass

    def set_ylabel(self, label: str, fontsize: float = None, subplot_idx: int = None):
        """Set y-axis label directly."""
        pass

    def set_title(self, title: str, fontsize: float = None, subplot_idx: int = None):
        """Set the title for a subplot."""
        pass

    def set_xlim(self, xmin: float = None, xmax: float = None, subplot_idx: int = None):
        """Set x-axis limits."""
        pass

    def set_ylim(self, ymin: float = None, ymax: float = None, subplot_idx: int = None):
        """Set y-axis limits."""
        pass

    def autoscale_view(self, subplot_idx: int = None):
        """Reset the view limits to fit the current data.

        Backend hook called by :meth:`plot_traces` after rendering so
        the visible range always reflects what is actually drawn.
        Default is a no-op; backends that need explicit autoscale (e.g.
        Matplotlib after a toolbar zoom or a prior ``set_ylim`` call)
        override this with the real implementation.
        """
        pass

    def enable_legend(
        self,
        visible: bool = True,
        loc: str = 'best',
        title: str = None,
        fontsize: float = None,
        title_fontsize: float = None,
        subplot_idx: int = None
    ):
        """Enable or disable the legend."""
        pass

    def enable_grid(
        self,
        visible: bool = True,
        alpha: float = None,
        linewidth: float = None,
        subplot_idx: int = None
    ):
        """Enable or disable grid lines."""
        pass

    def add_horizontal_span(
        self,
        ymin: float,
        ymax: float,
        color: str = 'yellow',
        alpha: float = 0.2,
        subplot_idx: int = None
    ):
        """Add a horizontal span (shaded region)."""
        pass

    def add_vertical_span(
        self,
        xmin: float,
        xmax: float,
        color: str = 'yellow',
        alpha: float = 0.2,
        subplot_idx: int = None
    ):
        """Add a vertical span (shaded region)."""
        pass

    def apply_config(self, config: PlottingConfig):
        """Update self.config and re-apply styles to the current plot."""
        self.config = config
        self._apply_config_to_plot()

    def _apply_config_to_plot(self):
        """Backend-specific style refresh. Override in subclasses."""
        pass

    def open_settings_dialog(self):
        """Launch PlotSettingsDialog connected to apply_config."""
        from .plot_settings_dialog import PlotSettingsDialog
        dialog = PlotSettingsDialog(self.config, parent=self)
        dialog.configChanged.connect(self.apply_config)
        dialog.exec()
