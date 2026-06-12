"""
Visualize activity: browse saved experiments and plot any two of their columns.

Exposes :class:`VisualizationWidget`, the top-level activity widget wired
into the main window's ``visualize`` activity, plus the discovery/load
primitives it builds on.
"""
from .data_source import PlotDataSource, TestFiles, discover_tests, load_source
from .visualization_widget import VisualizationWidget

__all__ = [
    "VisualizationWidget",
    "PlotDataSource",
    "TestFiles",
    "discover_tests",
    "load_source",
]
