"""
Standard-uncertainty spinbox that keeps 6 significant figures at any magnitude.

Role
----
The uncertainty field of :class:`QuantityValueWidget` and
:class:`ProvenancedQuantityValueWidget`.  A plain ``QDoubleSpinBox``
fixed at 6 decimals rounded a propagated ``7.18e-8 m2`` uncertainty to
zero; this one holds every value, however set (a calculation through
``DependencyManager._set_widget_uncertainty``, a loaded record through
``setData``, or typed), rounded to
:data:`~dynamat.ontology.core.precision.SIGNIFICANT_FIGURES` significant
figures, and shows it with as many decimals as that needs
(:func:`~dynamat.ontology.core.precision.decimals_for`, the rule the
value fields follow).

Ontology Terms
--------------
- ``qudt:standardUncertainty`` — the value this spinbox edits.

Related Modules
---------------
- :mod:`dynamat.ontology.core.precision` — the shared precision rule.
- :mod:`dynamat.gui.widgets.base.quantity_value_widget`,
  :mod:`dynamat.gui.widgets.base.provenanced_quantity_value_widget` —
  the widgets that host it.

Notes
-----
The spinbox's own decimal count stays at
:data:`~dynamat.ontology.core.precision.MAX_DECIMALS`, so it can hold and
accept a small uncertainty; only the text shows the 6-significant-figure
decimals (at least 6, the spinboxes' default, as for the value fields).
"""

from __future__ import annotations

from PyQt6.QtWidgets import QDoubleSpinBox, QWidget

from ....ontology.core.precision import MAX_DECIMALS, decimals_for, round_significant


class UncertaintySpinBox(QDoubleSpinBox):
    """
    ``QDoubleSpinBox`` holding a standard uncertainty to 6 significant figures.

    Parameters
    ----------
    parent : QWidget or None, optional
        Qt parent.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDecimals(MAX_DECIMALS)

    def setValue(self, value: float) -> None:
        """Hold *value* rounded to 6 significant figures."""
        super().setValue(round_significant(float(value)))

    def textFromValue(self, value: float) -> str:
        """Show *value* with the decimals 6 significant figures need."""
        return f"{value:.{decimals_for(value)}f}"

    def valueFromText(self, text: str) -> float:
        """Read typed text, rounded to 6 significant figures."""
        return round_significant(super().valueFromText(text))
