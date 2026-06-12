"""
Compound widget for entering ``qudt:lowerBound`` / ``qudt:upperBound`` corridors.

Role
----
The catalog-authoring input for a *bounds* measurement — a lower/upper
optimization corridor rather than a single point value.  Produced by the
form builder for any property a class's SHACL shape constrains with
``sh:node dyn:BoundsQuantityValueShape`` (today: the five Johnson-Cook
parameter paths on :class:`dyn:JCParameterBounds`).  The same property is a
point :class:`~dynamat.gui.widgets.base.quantity_value_widget.QuantityValueWidget`
on :class:`dyn:Material` — the discrimination is class-contextual and rides
on :attr:`PropertyMetadata.is_bounds`, resolved from the shape.

This is a standalone :class:`QWidget`, deliberately **not** a subclass of
:class:`QuantityValueWidget`: dozens of dispatch sites do
``isinstance(widget, QuantityValueWidget)`` to treat a widget as a point
value, and a bounds corridor must not be swept into that path.  The
dependency / data-handler / reset seams instead get dedicated
``isinstance(widget, BoundsQuantityValueWidget)`` branches in
:mod:`dynamat.gui.dependencies.widget_values`.

Ontology Terms
--------------
- ``qudt:lowerBound`` / ``qudt:upperBound`` — the corridor this widget
  produces (validated by ``dyn:BoundsQuantityValueShape``)
- ``qudt:unit`` / ``qudt:hasQuantityKind`` — optional metadata on the
  bounds BNode (present for the MPa-valued A / B corridors, ``UNITLESS``
  for the dimensionless n / C / m corridors)

Related Modules
---------------
- :func:`dynamat.gui.parsers.rdf_core.create_bounds_quantity_value` —
  consumes :meth:`getData` output to build the BNode
- :meth:`dynamat.gui.parsers.individual_writer.IndividualWriter._extract_bounds`
  — inverse: reads the BNode back into :meth:`setData` shape
- :meth:`dynamat.gui.core.widget_factory.WidgetFactory._create_quantity_value_widget`
  — instantiates the widget when ``prop.is_bounds`` is set
"""

from __future__ import annotations

import logging
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QWidget,
)

logger = logging.getLogger(__name__)

# Spinbox ceiling shared by both bound spinboxes — matches QuantityValueWidget's
# "effectively unbounded" sentinel so the factory's optional setMaximum override
# starts from the same baseline.
_VALUE_MAX: float = 1e10


class BoundsQuantityValueWidget(QWidget):
    """
    Lower spinbox + upper spinbox + unit dropdown for a bounds corridor.

    Builds a horizontal layout: a lower-bound spinbox, a ``≤`` separator,
    an upper-bound spinbox, and a QUDT unit combo (hidden when the
    property carries no compatible units).  :meth:`getData` returns the
    bounds dict consumed by
    :func:`~dynamat.gui.parsers.rdf_core.create_bounds_quantity_value`;
    :meth:`setData` accepts the dict produced by
    :meth:`~dynamat.gui.parsers.individual_writer.IndividualWriter._extract_bounds`.

    Parameters
    ----------
    default_unit : str or None, optional
        Prefixed or full unit URI selected by default. Falls back to the
        first entry in ``available_units`` when no match is found.
    available_units : list, optional
        Iterable of QUDT unit info objects with ``.symbol``, ``.uri``,
        and optionally ``.label`` / ``.is_default`` attributes. Empty for
        truly dimensionless properties, in which case the combo is hidden
        and :meth:`getData` omits ``unit``.
    property_uri : str or None, optional
        Property URI this widget represents. Stored for introspection.
    quantity_kind : str or None, optional
        ``qudt:hasQuantityKind`` URI written into the BNode by
        :meth:`getData`.
    show_uncertainty : bool, optional
        Ignored — bounds corridors have no uncertainty. Accepted so the
        constructor signature matches
        :class:`QuantityValueWidget`, letting the widget factory build
        either from the same call site.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    lowerBoundChanged : pyqtSignal[float]
        Emitted when the lower-bound spinbox changes.
    upperBoundChanged : pyqtSignal[float]
        Emitted when the upper-bound spinbox changes.
    unitChanged : pyqtSignal[str]
        Emitted with the unit symbol when the unit combo changes.
    dataChanged : pyqtSignal
        Emitted on any of the above. Convenience "something changed"
        trigger for the dependency engine.

    See Also
    --------
    dynamat.gui.widgets.base.quantity_value_widget.QuantityValueWidget :
        Point-value sibling for the same properties on non-bounds classes.
    """

    lowerBoundChanged = pyqtSignal(float)
    upperBoundChanged = pyqtSignal(float)
    unitChanged = pyqtSignal(str)
    dataChanged = pyqtSignal()

    def __init__(
        self,
        default_unit: str | None = None,
        available_units: list | None = None,
        property_uri: str | None = None,
        quantity_kind: str | None = None,
        show_uncertainty: bool = False,  # noqa: ARG002 - signature parity
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.default_unit = default_unit
        self.available_units = available_units or []
        self.property_uri = property_uri
        self.quantity_kind = quantity_kind

        self._setup_ui()
        self._populate_units()
        self._connect_signals()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the lower / upper / unit layout."""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        self.lower_spinbox = self._make_spinbox(default=0.0)
        layout.addWidget(self.lower_spinbox, 1)

        self.separator_label = QLabel("≤")  # ≤
        self.separator_label.setToolTip("lower bound ≤ upper bound")
        layout.addWidget(self.separator_label, 0)

        self.upper_spinbox = self._make_spinbox(default=1.0)
        layout.addWidget(self.upper_spinbox, 1)

        self.unit_combobox = QComboBox()
        self.unit_combobox.setMinimumWidth(100)
        self.unit_combobox.setMaximumWidth(120)
        self.unit_combobox.setStyleSheet(
            "QComboBox { border: 1px solid gray; padding: 2px; }"
        )
        layout.addWidget(self.unit_combobox, 0)

    @staticmethod
    def _make_spinbox(default: float) -> QDoubleSpinBox:
        """Return a value spinbox configured like QuantityValueWidget's."""
        box = QDoubleSpinBox()
        box.setMinimum(0.0)
        box.setMaximum(_VALUE_MAX)
        box.setDecimals(6)
        box.setSingleStep(0.1)
        box.setValue(default)
        box.setMinimumWidth(90)
        return box

    def _populate_units(self) -> None:
        """
        Fill the unit combo from ``available_units``.

        Mirrors :meth:`QuantityValueWidget._populate_units`: selects
        ``default_unit`` via URI match, ``is_default`` flag, or normalised
        URI match, falling back to index 0. Hides the combo entirely when
        the property has no compatible units (truly dimensionless), so a
        bare corridor renders as just two spinboxes.
        """
        self.unit_combobox.clear()

        if not self.available_units:
            self.unit_combobox.setVisible(False)
            return

        default_index = -1
        for i, unit_info in enumerate(self.available_units):
            try:
                symbol = unit_info.symbol
                uri = unit_info.uri
                self.unit_combobox.addItem(symbol, uri)
                tooltip = (
                    getattr(unit_info, "name", None)
                    or getattr(unit_info, "label", "")
                )
                self.unit_combobox.setItemData(i, tooltip, Qt.ItemDataRole.ToolTipRole)

                if self.default_unit and uri == self.default_unit:
                    default_index = i
                elif getattr(unit_info, "is_default", False):
                    default_index = i
                elif self.default_unit and (
                    self._normalize_uri(self.default_unit) == self._normalize_uri(uri)
                ):
                    default_index = i
            except Exception as e:  # noqa: BLE001 - mirror QV widget resilience
                logger.error(f"Error processing unit {i}: {e}", exc_info=True)

        if default_index >= 0:
            self.unit_combobox.setCurrentIndex(default_index)
        elif self.unit_combobox.count() > 0:
            self.unit_combobox.setCurrentIndex(0)

    @staticmethod
    def _normalize_uri(uri: str) -> str:
        """Resolve prefixed ``unit:`` / ``qkdv:`` URIs to full IRI form.

        See :meth:`QuantityValueWidget._normalize_uri`.
        """
        if not uri:
            return ""
        uri = str(uri).strip().strip('"\'')
        if ":" in uri and not uri.startswith("http"):
            prefix, local = uri.split(":", 1)
            if prefix == "unit":
                uri = f"http://qudt.org/vocab/unit/{local}"
            elif prefix == "qkdv":
                uri = f"http://qudt.org/vocab/quantitykind/{local}"
        return uri

    def _connect_signals(self) -> None:
        """Wire spinbox / combo signals to the public Qt signals."""
        self.lower_spinbox.valueChanged.connect(self.lowerBoundChanged.emit)
        self.lower_spinbox.valueChanged.connect(self.dataChanged.emit)
        self.upper_spinbox.valueChanged.connect(self.upperBoundChanged.emit)
        self.upper_spinbox.valueChanged.connect(self.dataChanged.emit)
        self.unit_combobox.currentTextChanged.connect(self.unitChanged.emit)
        self.unit_combobox.currentTextChanged.connect(self.dataChanged.emit)

    # ------------------------------------------------------------------
    # Value access
    # ------------------------------------------------------------------

    def getLowerBound(self) -> float:
        """Return the lower-bound spinbox value."""
        return self.lower_spinbox.value()

    def getUpperBound(self) -> float:
        """Return the upper-bound spinbox value."""
        return self.upper_spinbox.value()

    def setLowerBound(self, value: float) -> None:
        """Set the lower-bound spinbox value."""
        self.lower_spinbox.setValue(value)

    def setUpperBound(self, value: float) -> None:
        """Set the upper-bound spinbox value."""
        self.upper_spinbox.setValue(value)

    def getUnit(self) -> str:
        """Return the currently selected unit URI (combo item data)."""
        return self.unit_combobox.currentData() or ""

    def getUnitSymbol(self) -> str:
        """Return the currently selected unit symbol (combo item text)."""
        return self.unit_combobox.currentText()

    def setUnit(self, unit_uri: str) -> None:
        """Select the combo entry whose stored URI equals ``unit_uri``."""
        for i in range(self.unit_combobox.count()):
            if self.unit_combobox.itemData(i) == unit_uri:
                self.unit_combobox.setCurrentIndex(i)
                break

    def setUnitBySymbol(self, unit_symbol: str) -> None:
        """Select the combo entry whose displayed symbol equals ``unit_symbol``."""
        for i in range(self.unit_combobox.count()):
            if self.unit_combobox.itemText(i) == unit_symbol:
                self.unit_combobox.setCurrentIndex(i)
                break

    def getData(self) -> dict[str, Any]:
        """
        Return the canonical bounds dict.

        Returns
        -------
        dict
            Keys: ``lower_bound`` (float), ``upper_bound`` (float),
            ``pattern`` (always ``"bounds"``), ``quantity_kind`` (URI or
            None). ``unit`` / ``unit_symbol`` are included only when the
            property has a unit combo (omitted for truly dimensionless
            corridors, matching
            :func:`rdf_core.create_bounds_quantity_value`'s optional
            unit emit).
        """
        data: dict[str, Any] = {
            "lower_bound": self.getLowerBound(),
            "upper_bound": self.getUpperBound(),
            "quantity_kind": self.quantity_kind,
            "pattern": "bounds",
        }
        if self.available_units:
            data["unit"] = self.getUnit()
            data["unit_symbol"] = self.getUnitSymbol()
        return data

    def setData(self, data: dict[str, Any]) -> None:
        """
        Restore widget state from a bounds-shaped dict.

        Parameters
        ----------
        data : dict
            Recognises ``lower_bound`` / ``upper_bound`` and one of
            ``unit`` / ``unit_symbol``.
        """
        if "lower_bound" in data and data["lower_bound"] is not None:
            self.setLowerBound(float(data["lower_bound"]))
        if "upper_bound" in data and data["upper_bound"] is not None:
            self.setUpperBound(float(data["upper_bound"]))
        if data.get("unit"):
            self.setUnit(data["unit"])
        elif data.get("unit_symbol"):
            self.setUnitBySymbol(data["unit_symbol"])

    def clear(self) -> None:
        """Reset to the default 0 ≤ 1 corridor and select the first unit."""
        self.lower_spinbox.setValue(0.0)
        self.upper_spinbox.setValue(1.0)
        if self.unit_combobox.count() > 0:
            self.unit_combobox.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Range / read-only / enabled
    # ------------------------------------------------------------------

    def setMinimum(self, minimum: float) -> None:
        """Set the minimum on both bound spinboxes."""
        self.lower_spinbox.setMinimum(minimum)
        self.upper_spinbox.setMinimum(minimum)

    def setMaximum(self, maximum: float) -> None:
        """Set the maximum on both bound spinboxes."""
        self.lower_spinbox.setMaximum(maximum)
        self.upper_spinbox.setMaximum(maximum)

    def setRange(self, minimum: float, maximum: float) -> None:
        """Set both ends of the range on both bound spinboxes."""
        self.setMinimum(minimum)
        self.setMaximum(maximum)

    def setDecimals(self, decimals: int) -> None:
        """Set the decimal places on both bound spinboxes."""
        self.lower_spinbox.setDecimals(decimals)
        self.upper_spinbox.setDecimals(decimals)

    def setSingleStep(self, step: float) -> None:
        """Set the step size on both bound spinboxes."""
        self.lower_spinbox.setSingleStep(step)
        self.upper_spinbox.setSingleStep(step)

    def setReadOnly(self, readonly: bool) -> None:
        """
        Cascade read-only mode to the spinboxes and disable the unit combo.

        See Also
        --------
        dynamat.gui.widgets.base.quantity_value_widget.QuantityValueWidget.setReadOnly
        """
        self.lower_spinbox.setReadOnly(readonly)
        self.upper_spinbox.setReadOnly(readonly)
        self.unit_combobox.setEnabled(not readonly)

    def isReadOnly(self) -> bool:
        """Return whether the lower-bound spinbox is in read-only mode."""
        return self.lower_spinbox.isReadOnly()

    def setEnabled(self, enabled: bool) -> None:
        """Enable or disable all sub-widgets together."""
        super().setEnabled(enabled)
        self.lower_spinbox.setEnabled(enabled)
        self.upper_spinbox.setEnabled(enabled)
        self.unit_combobox.setEnabled(enabled)
