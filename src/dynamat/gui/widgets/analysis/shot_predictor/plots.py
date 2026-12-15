"""The plots both pages of the shot predictor show.

Role
----
:class:`PlotTabs` is a row of tabs with one plot each; both pages fill it
with the traces of what is selected in their table.

Ontology Terms
--------------
None: axes are labelled by the pages.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.plotting` — the plot widget and its settings.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

from PyQt6.QtWidgets import QTabWidget, QWidget

from dynamat.gui.widgets.plotting import TraceSpec, create_plot_widget

#: Colours that stay apart for colour-blind readers (Okabe and Ito).
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
#: Colour of a measurement.
MEASURED = "#222222"
#: Starting widths of a page's table and the plots beside it, px; the
#: splitter scales them to the window.
TABLE_AND_PLOTS = (700, 700)
#: Smallest height of a plot, px.
_MIN_HEIGHT = 220


def shot_color(number: int) -> str:
    """Return the colour of prediction *number*, the same in every plot."""
    return PALETTE[(number - 1) % len(PALETTE)]


class PlotTabs(QTabWidget):
    """One plot per tab.

    Parameters
    ----------
    om : OntologyManager
        For the plot widgets.
    plots : Iterable of (str, str, str)
        Tab title, x label and y label of each plot.
    controlled_materials : callable returning list of str
        Names the export-controlled materials now plotted, for the warning
        before a plot's data is exported.
    parent : QWidget or None, optional
        Qt parent.
    """

    def __init__(
        self, om: Any, plots: Iterable[tuple[str, str, str]],
        controlled_materials: Callable[[], list[str]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.plots = []
        for title, x_label, y_label in plots:
            plot = create_plot_widget(om, om.qudt_manager, show_toolbar=True)
            plot.setMinimumHeight(_MIN_HEIGHT)
            plot.set_xlabel(x_label)
            plot.set_ylabel(y_label)
            plot.controlled_materials = controlled_materials
            self.addTab(plot, title)
            self.plots.append(plot)
        self.draw(*([] for _ in self.plots))

    def draw(self, *traces: Sequence[TraceSpec]) -> None:
        """Replace the traces of every plot, in tab order."""
        for plot, specs in zip(self.plots, traces, strict=True):
            plot.plot_traces(list(specs), legend=bool(specs))
            if not specs:
                plot.enable_legend(visible=False)
                plot.refresh()
