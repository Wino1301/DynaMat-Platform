"""
Cross-pathway reusable analysis-panel components.

Role
----
Hosts the declarative panel builders consumed by every analysis
wizard (SHPB, strength-model calibration, future pathways). Each
component takes raw data + ontology URIs + styling and returns a
``list[TraceSpec]`` that the page passes to
:meth:`BasePlotWidget.plot_traces`. Components are pure builders —
no Qt, no logging, no state — so they're trivially testable and
composable across pathways.

Public components:

* :class:`SignalSpec` — per-trace description (label, y, optional
  per-trace x, style, optional uncertainty band, optional y-axis
  ontology anchor)
* :func:`multi_signal_specs` — universal panel builder accepting
  shared-x or per-signal-x layouts; covers SHPB time-series, SHPB
  stress-strain, calibration convergence, and calibration prediction
  comparisons in one signature

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting.trace_spec` — supplies the
  :class:`TraceSpec` dataclass that every component returns
- :mod:`dynamat.gui.widgets.plotting.base_plot_widget` — supplies
  :meth:`BasePlotWidget.plot_traces` consumed by every page
"""

from .multi_signal_panel import SignalSpec, multi_signal_specs

__all__ = ["SignalSpec", "multi_signal_specs"]
