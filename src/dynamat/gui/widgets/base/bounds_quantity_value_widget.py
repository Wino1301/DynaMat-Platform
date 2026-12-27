"""
Compound widget for entering ``dyn:BoundsQuantityValue`` corridors.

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

The widget is a :class:`~dynamat.gui.widgets.base.measurement_widget.MeasurementWidget`,
the base it shares with the point value, and deliberately **not** a
subclass of :class:`QuantityValueWidget`.  Seams that need "any
measurement widget" (unit read / write, dict data I/O, reset, trigger
wiring, the view-mode lock) dispatch on ``MeasurementWidget`` and so
treat the corridor like any other member.  Seams that need a scalar
value or the uncertainty spinbox keep
``isinstance(widget, QuantityValueWidget)``; a corridor has neither,
and those point-only sites are listed in an allow-list in
``tests/gui/widgets/base/test_measurement_widget.py``.

Ontology Terms
--------------
- ``dyn:BoundsQuantityValue`` — the class of the corridor BNode this
  widget produces (``rdf_core.create_bounds_quantity_value`` adds the
  type; validated by ``dyn:BoundsQuantityValueShape``)
- ``qudt:lowerBound`` / ``qudt:upperBound`` — the corridor endpoints
- ``qudt:unit`` / ``qudt:hasQuantityKind`` — optional metadata on the
  bounds BNode (present for the MPa-valued A / B corridors, absent for
  the dimensionless n / C / m corridors)

Related Modules
---------------
- :func:`dynamat.gui.parsers.rdf_core.create_bounds_quantity_value` —
  consumes :meth:`getData` output to build the BNode
- :func:`dynamat.ontology.query.quantity_helpers.extract_bounds_dict` —
  inverse: reads the BNode back into :meth:`setData` shape, for both the
  catalog load-existing flow and population rules; the same module owns
  the ``"bounds"`` tag
  (:data:`~dynamat.ontology.query.quantity_helpers.BOUNDS_PATTERN`) this
  widget binds as :attr:`DATA_PATTERN`
- :meth:`dynamat.gui.core.widget_factory.WidgetFactory._create_quantity_value_widget`
  — instantiates the widget when ``prop.is_bounds`` is set
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QWidget,
)

from ....ontology.query.quantity_helpers import BOUNDS_PATTERN
from .measurement_widget import MeasurementWidget

logger = logging.getLogger(__name__)

# Spinbox ceiling shared by both bound spinboxes — matches QuantityValueWidget's
# "effectively unbounded" sentinel so the factory's optional setMaximum override
# starts from the same baseline.
_VALUE_MAX: float = 1e10


class BoundsQuantityValueWidget(MeasurementWidget):
    """
    Lower spinbox + upper spinbox + unit dropdown for a bounds corridor.

    Builds a horizontal layout: a lower-bound spinbox, a ``≤`` separator,
    an upper-bound spinbox, and a QUDT unit combo (hidden when the
    property carries no compatible units).  The unit combo, its
    population and the unit accessors are the shared machinery of
    :class:`MeasurementWidget`; this class adds the two bounds.
    :meth:`getData` returns the
    bounds dict consumed by
    :func:`~dynamat.gui.parsers.rdf_core.create_bounds_quantity_value`;
    :meth:`setData` accepts the dict produced by
    :func:`~dynamat.ontology.query.quantity_helpers.extract_bounds_dict`.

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
    DATA_PATTERN : str
        ``"bounds"`` (the shared
        :data:`~dynamat.ontology.query.quantity_helpers.BOUNDS_PATTERN`);
        the ``pattern`` tag :meth:`getData` emits.
    lowerBoundChanged : pyqtSignal[float]
        Emitted when the lower-bound spinbox changes.
    upperBoundChanged : pyqtSignal[float]
        Emitted when the upper-bound spinbox changes.
    unitChanged : pyqtSignal[str]
        Inherited from :class:`MeasurementWidget`. Emitted with the
        unit symbol when the unit combo changes.
    dataChanged : pyqtSignal
        Inherited from :class:`MeasurementWidget`. Emitted on any of
        the above; the dependency engine's trigger signal for a
        corridor.

    See Also
    --------
    dynamat.gui.widgets.base.measurement_widget.MeasurementWidget :
        Shared surface with the point value.
    dynamat.gui.widgets.base.quantity_value_widget.QuantityValueWidget :
        Point-value sibling for the same properties on non-bounds classes.
    """

    DATA_PATTERN: ClassVar[str] = BOUNDS_PATTERN

    lowerBoundChanged = pyqtSignal(float)
    upperBoundChanged = pyqtSignal(float)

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

        layout.addWidget(self._build_unit_combobox(), 0)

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

    def _connect_signals(self) -> None:
        """Wire spinbox / combo signals to the public Qt signals."""
        self.lower_spinbox.valueChanged.connect(self.lowerBoundChanged.emit)
        self.lower_spinbox.valueChanged.connect(self.dataChanged.emit)
        self.upper_spinbox.valueChanged.connect(self.upperBoundChanged.emit)
        self.upper_spinbox.valueChanged.connect(self.dataChanged.emit)
        self._connect_unit_signals()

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

    def getData(self) -> dict[str, Any]:
        """
        Return the canonical bounds dict.

        Returns
        -------
        dict
            Keys: ``lower_bound`` (float), ``upper_bound`` (float),
            ``pattern`` (:attr:`DATA_PATTERN`, the shared
            :data:`~dynamat.ontology.query.quantity_helpers.BOUNDS_PATTERN`
            ``"bounds"``),
            ``quantity_kind`` (URI or None). ``unit`` / ``unit_symbol``
            are included only when the property has a unit combo
            (omitted for truly dimensionless corridors:
            :func:`rdf_core.create_bounds_quantity_value` then writes
            the property's storage unit, ``unit:UNITLESS``); ``role``
            only when :meth:`role` is set.
        """
        data: dict[str, Any] = {
            "lower_bound": self.getLowerBound(),
            "upper_bound": self.getUpperBound(),
            "quantity_kind": self.quantity_kind,
            "pattern": self.DATA_PATTERN,
        }
        if self.available_units:
            data["unit"] = self.getUnit()
            data["unit_symbol"] = self.getUnitSymbol()
        role = self.role()
        if role:
            data["role"] = role
        return data

    def setData(self, data: dict[str, Any]) -> None:
        """
        Restore widget state from a bounds-shaped dict.

        Parameters
        ----------
        data : dict
            Recognises ``lower_bound`` / ``upper_bound``, one of
            ``unit`` (full URI or ``unit:`` CURIE) / ``unit_symbol``,
            and ``role`` (:meth:`setRole`; absent clears it).  A widget
            with no unit choices takes its own :attr:`default_unit`
            without a word (a stored dimensionless corridor states
            ``unit:UNITLESS``, which a save writes back); any other
            unit is dropped with the base class's warning.

        Raises
        ------
        ValueError
            If the named unit is not one of the widget's units.  It is
            checked before either bound is written, so the widget is
            left untouched.
        """
        if (not self.available_units and data.get("unit") and self.default_unit
                and self._normalize_uri(data["unit"]) == self._normalize_uri(self.default_unit)):
            data = {k: v for k, v in data.items() if k not in ("unit", "unit_symbol")}
        unit_index = self._resolve_data_unit(data)
        if "lower_bound" in data and data["lower_bound"] is not None:
            self.setLowerBound(float(data["lower_bound"]))
        if "upper_bound" in data and data["upper_bound"] is not None:
            self.setUpperBound(float(data["upper_bound"]))
        if unit_index is not None:
            self.unit_combobox.setCurrentIndex(unit_index)
        self.setRole(data.get("role"))

    def clear(self) -> None:
        """Reset to the default 0 ≤ 1 corridor, select the first unit, clear the role."""
        self.lower_spinbox.setValue(0.0)
        self.upper_spinbox.setValue(1.0)
        if self.unit_combobox.count() > 0:
            self.unit_combobox.setCurrentIndex(0)
        self.setRole(None)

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
