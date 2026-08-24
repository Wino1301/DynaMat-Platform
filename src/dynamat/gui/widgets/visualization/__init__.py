"""
Visualize activity: browse saved experiments and plot any two of their columns.

Role
----
Exposes :class:`VisualizationWidget`, the top-level activity widget wired
into the main window's ``visualize`` activity, plus the discovery/load
primitives it builds on.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.inspection` — the metadata twin of this
  activity; Visualize plots the numbers, Inspect renders the TTL
- :mod:`dynamat.gui.widgets.plotting` — the band / legend / overlay
  widgets the plots are composed from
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
