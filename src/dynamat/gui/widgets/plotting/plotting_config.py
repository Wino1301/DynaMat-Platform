"""
Style configuration dataclass for the plotting package.

Role
----
Holds every styling parameter the plotting widgets honour: figure
geometry, line appearance, grid, font sizes, legend, and backend-
specific defaults (matplotlib style sheet, plotly template). Plot
widgets accept an instance through their ``config`` constructor
keyword and apply it on creation; runtime updates go through
:meth:`BasePlotWidget.apply_config`.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.base_plot_widget` — primary
  consumer; honours every field
- :mod:`dynamat.gui.widgets.plotting.plot_settings_dialog` — runtime
  editor that produces updated config instances
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class PlottingConfig:
    """
    Plot styling configuration.

    All fields have sensible defaults so callers can override only the
    ones they care about. Pass an instance through
    :func:`create_plot_widget(..., config=cfg)` or update an existing
    widget's styling at runtime via :meth:`BasePlotWidget.apply_config`.

    Attributes
    ----------
    figsize : tuple of float
        Figure size in inches; default ``(10, 6)``.
    dpi : int
        Render resolution in dots per inch; default ``100``.
    line_width : float
        Default line width for traces; default ``1.5``.
    line_style : str
        Default line style (``"-"``, ``"--"``, ``"-."``, ``":"``).
    grid_visible : bool
        Default grid visibility; default ``True``.
    grid_alpha : float
        Grid line opacity in ``[0, 1]``; default ``0.3``.
    grid_line_width : float
        Grid line width; default ``0.5``.
    title_font_size, axis_label_font_size, tick_label_font_size, legend_font_size, legend_title_font_size : float
        Font sizes in points.
    title : str or None
        Optional figure title override. When set, it replaces the title
        the plotting code assigned; when ``None`` the plot keeps whatever
        title (if any) the calling page set. Mirrors ``legend_title``.
    legend_visible : bool
        Default legend visibility.
    legend_location : str
        Matplotlib legend location string; default ``"best"``.
    legend_title : str or None
        Optional legend title.
    matplotlib_style : str
        Matplotlib style sheet name; default ``"default"``.
    plotly_template : str
        Plotly template name; default ``"plotly_white"``.
    color_cycle : list of str or None
        Override the backend's default colour cycle when set.

    Examples
    --------
    >>> config = PlottingConfig(figsize=(12, 8), title_font_size=18.0)
    >>> # Publication-quality preset
    >>> pub_config = PlottingConfig(
    ...     figsize=(8, 6), dpi=300,
    ...     title_font_size=18.0, axis_label_font_size=16.0,
    ...     line_width=2.0, grid_alpha=0.2,
    ... )
    """

    # Figure dimensions
    figsize: Tuple[float, float] = (10, 6)
    dpi: int = 100

    # Line styling
    line_width: float = 1.5
    line_style: str = '-'

    # Grid styling
    grid_visible: bool = True
    grid_alpha: float = 0.3
    grid_line_width: float = 0.5

    # Title (None = keep whatever title the calling page set)
    title: Optional[str] = None

    # Font sizes
    title_font_size: float = 16.0
    axis_label_font_size: float = 14.0
    tick_label_font_size: float = 12.0
    legend_font_size: float = 12.0
    legend_title_font_size: float = 13.0

    # Legend
    legend_visible: bool = True
    legend_location: str = 'best'
    legend_title: Optional[str] = None

    # Backend-specific
    matplotlib_style: str = 'default'
    plotly_template: str = 'plotly_white'

    # Color cycle (None = use backend default)
    color_cycle: Optional[List[str]] = None
