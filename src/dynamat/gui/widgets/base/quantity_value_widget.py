"""
Compound widget for entering ``qudt:QuantityValue`` measurements.

Role
----
The platform's canonical input for any measurement that needs to be
serialised as a ``qudt:QuantityValue`` blank node. Combines a numeric
spinbox, a unit dropdown populated from QUDT, and an optional
uncertainty spinbox (``qudt:standardUncertainty``; an
:class:`~dynamat.gui.widgets.base.uncertainty_spinbox.UncertaintySpinBox`
that keeps 6 significant figures at any magnitude). Produced by the
form builder for every property whose range is ``qudt:QuantityValue``;
read by :func:`~dynamat.gui.parsers.rdf_core.create_quantity_value`
when serialising form data to RDF.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — BNode shape this widget produces
- ``qudt:numericValue`` / ``qudt:unit`` / ``qudt:hasQuantityKind`` /
  ``qudt:standardUncertainty`` — properties on the QV BNode
- ``dc:source`` — the provenance-source slot (:meth:`source` /
  :meth:`setSource`); ``"Computed"``
  (:data:`~dynamat.ontology.types.COMPUTED_SOURCE`) when the
  calculation engine filled the value

Related Modules
---------------
- :mod:`dynamat.gui.parsers.rdf_core` — consumes :meth:`getData` output
  to build the BNode
- :mod:`dynamat.ontology.qudt` — supplies the unit list driving the
  combo box
- :mod:`dynamat.gui.core.widget_factory` — instantiates the widget
  per ontology property metadata
- :mod:`dynamat.gui.widgets.base.measurement_widget` — the
  :class:`MeasurementWidget` base this widget shares with the bounds
  corridor
- :mod:`dynamat.ontology.query.quantity_helpers` — owns the
  ``"quantity_value"`` tag (:data:`~dynamat.ontology.query.quantity_helpers.QUANTITY_VALUE_PATTERN`)
  this widget binds as :attr:`DATA_PATTERN`, and the reader
  (:func:`~dynamat.ontology.query.quantity_helpers.extract_quantity_value_dict`)
  that turns the BNode back into the :meth:`setData` shape
- :mod:`dynamat.gui.dependencies.dependency_manager` — marks a
  calculation target ``"Computed"`` through
  :func:`~dynamat.gui.dependencies.widget_values.set_widget_source`

Notes
-----
- **Provenance source.** :meth:`getData` emits ``source`` when the slot
  is set, so ``rdf_core.create_quantity_value`` writes ``dc:source`` on
  the BNode; :meth:`setData` restores it from a loaded dict, so a
  stored ``"Computed"`` round-trips load, save.  A ``"Computed"``
  source is cleared when the user edits the value spinbox by hand (a
  hand-overridden value is no longer computed) and when :meth:`setData`
  writes a dict without ``source`` (a value nobody stamped as computed).
  Programmatic writes (:meth:`setValue`, :meth:`setData`, :meth:`clear`,
  and the range / decimals setters, which can clamp or round the value)
  run under a guard so they never count as a user edit.  The slot does
  not carry ``prov:wasGeneratedBy``: a form value has no activity node
  at save time, so pages that know their activity stamp it on the dict
  (the SHPB equipment and raw-data pages).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QWidget,
)

from ....ontology.query.quantity_helpers import QUANTITY_VALUE_PATTERN
from ....ontology.types import COMPUTED_SOURCE
from .measurement_widget import MeasurementWidget
from .uncertainty_spinbox import UncertaintySpinBox

logger = logging.getLogger(__name__)


class QuantityValueWidget(MeasurementWidget):
    """
    Numeric value + unit dropdown + optional uncertainty.

    Builds a horizontal layout with three controls: a value spinbox,
    a QUDT unit combo, and a hidden-by-default uncertainty spinbox.
    The unit combo and its population from ``available_units``
    (typically QUDT units filtered by ``quantity_kind``, defaulting to
    ``default_unit``) are the shared machinery of
    :class:`MeasurementWidget`, as are :meth:`getUnit` /
    :meth:`getUnitSymbol` / :meth:`setUnit` / :meth:`setUnitBySymbol`;
    this class adds the scalar value and the uncertainty.
    :meth:`getData` returns the canonical dict consumed by the RDF
    writer, including the ``dc:source`` slot (:meth:`source` /
    :meth:`setSource`) when set.

    Parameters
    ----------
    default_unit : str or None, optional
        Prefixed or full unit URI selected by default. Falls back to
        the first entry in ``available_units`` when no match is found.
    available_units : list, optional
        Iterable of QUDT unit info objects with ``.symbol``, ``.uri``,
        and optionally ``.label`` / ``.is_default`` attributes. Empty
        hides the unit combo (see
        :meth:`MeasurementWidget._populate_units`).
    property_uri : str or None, optional
        Property URI this widget represents in the form. Stored for
        downstream introspection; not used internally.
    quantity_kind : str or None, optional
        ``qudt:hasQuantityKind`` URI written into the BNode by
        :meth:`getData`.
    show_uncertainty : bool, optional
        When ``True``, the ± symbol and uncertainty spinbox are
        visible. Default ``False``.
    parent : QWidget or None, optional
        Standard Qt parent.

    Attributes
    ----------
    DATA_PATTERN : str
        ``"quantity_value"`` (the shared
        :data:`~dynamat.ontology.query.quantity_helpers.QUANTITY_VALUE_PATTERN`);
        the ``pattern`` tag :meth:`getData` emits.
    valueChanged : pyqtSignal[float]
        Emitted when the numeric spinbox value changes.
    unitChanged : pyqtSignal[str]
        Inherited from :class:`MeasurementWidget`. Emitted with the
        unit symbol when the unit combo changes.
    uncertaintyChanged : pyqtSignal[float]
        Emitted when the uncertainty spinbox value changes.
    dataChanged : pyqtSignal
        Inherited from :class:`MeasurementWidget`. Emitted on any of
        the three changes above.

    See Also
    --------
    MeasurementWidget : Shared surface with the bounds corridor.
    dynamat.gui.parsers.rdf_core.create_quantity_value : Serialises
        :meth:`getData` output to a ``qudt:QuantityValue`` BNode.

    Examples
    --------
    >>> from PyQt6.QtWidgets import QApplication
    >>> app = QApplication.instance() or QApplication([])
    >>> w = QuantityValueWidget(quantity_kind="qkdv:Length")  # doctest: +SKIP
    >>> w.setValue(6.34)                                       # doctest: +SKIP
    >>> data = w.getData()                                     # doctest: +SKIP
    >>> data["pattern"]                                        # doctest: +SKIP
    'quantity_value'
    """

    DATA_PATTERN: ClassVar[str] = QUANTITY_VALUE_PATTERN

    valueChanged = pyqtSignal(float)
    uncertaintyChanged = pyqtSignal(float)

    def __init__(
        self,
        default_unit: str | None = None,
        available_units: list | None = None,
        property_uri: str | None = None,
        quantity_kind: str | None = None,
        show_uncertainty: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self.default_unit = default_unit
        self.available_units = available_units or []
        self.property_uri = property_uri
        self.quantity_kind = quantity_kind
        self._show_uncertainty = show_uncertainty
        # dc:source reported by getData (None: nothing to report).
        self._source: str | None = None
        # >0 while code (not the user) writes the value spinbox.
        self._programmatic_depth = 0

        self._setup_ui()
        self._populate_units()
        self._connect_signals()

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the value / unit / uncertainty layout."""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        self.value_spinbox = QDoubleSpinBox()
        self.value_spinbox.setMinimum(0.0)
        self.value_spinbox.setMaximum(1e10)
        self.value_spinbox.setDecimals(6)
        self.value_spinbox.setSingleStep(0.1)
        self.value_spinbox.setValue(0.0)
        self.value_spinbox.setMinimumWidth(100)
        layout.addWidget(self.value_spinbox, 1)

        layout.addWidget(self._build_unit_combobox(), 0)

        self.uncertainty_label = QLabel("±")
        self.uncertainty_label.setToolTip(
            "Standard uncertainty (qudt:standardUncertainty)"
        )
        layout.addWidget(self.uncertainty_label, 0)

        # Holds and shows 6 significant figures at any magnitude; blank at 0.
        self.uncertainty_spinbox = UncertaintySpinBox()
        self.uncertainty_spinbox.setMinimum(0.0)
        self.uncertainty_spinbox.setMaximum(1e10)
        self.uncertainty_spinbox.setSingleStep(0.01)
        self.uncertainty_spinbox.setValue(0.0)
        self.uncertainty_spinbox.setMinimumWidth(80)
        self.uncertainty_spinbox.setToolTip("Standard uncertainty")
        layout.addWidget(self.uncertainty_spinbox, 0)

        self.uncertainty_label.setVisible(self._show_uncertainty)
        self.uncertainty_spinbox.setVisible(self._show_uncertainty)

    def _connect_signals(self) -> None:
        """Wire spinbox / combo signals to the public Qt signals."""
        # First, so listeners of valueChanged / dataChanged already see
        # the cleared source after a hand edit.
        self.value_spinbox.valueChanged.connect(self._on_value_spinbox_changed)
        self.value_spinbox.valueChanged.connect(self.valueChanged.emit)
        self.value_spinbox.valueChanged.connect(self.dataChanged.emit)
        self._connect_unit_signals()
        self.uncertainty_spinbox.valueChanged.connect(self.uncertaintyChanged.emit)
        self.uncertainty_spinbox.valueChanged.connect(self.dataChanged.emit)

    @contextmanager
    def _programmatic_write(self) -> Iterator[None]:
        """Mark value-spinbox writes in the block as code, not the user."""
        self._programmatic_depth += 1
        try:
            yield
        finally:
            self._programmatic_depth -= 1

    # A hand edit clears the value role (the value typed is the entry
    # role's); False where the role is the user's own choice in a control.
    _HAND_EDIT_CLEARS_ROLE: ClassVar[bool] = True

    def _on_value_spinbox_changed(self, _value: float) -> None:
        """Clear a ``"Computed"`` source, and the value role, when the user edits the value."""
        if self._programmatic_depth != 0:
            return
        if self.source() == COMPUTED_SOURCE:
            self.setSource(None)
        if self._HAND_EDIT_CLEARS_ROLE:
            self.setRole(None)

    # ------------------------------------------------------------------
    # Provenance source
    # ------------------------------------------------------------------

    def source(self) -> str | None:
        """Return the ``dc:source`` text :meth:`getData` reports, or None."""
        return self._source

    def setSource(self, source: str | None) -> None:
        """
        Set the ``dc:source`` text :meth:`getData` reports.

        Parameters
        ----------
        source : str or None
            ``"Computed"``
            (:data:`~dynamat.ontology.types.COMPUTED_SOURCE`) when the
            calculation engine filled the value; any stored source text
            on a load; ``None`` or ``""`` clears the slot.  Emits
            ``dataChanged`` when the slot changes.
        """
        source = source or None
        if source == self._source:
            return
        self._source = source
        self.dataChanged.emit()

    # ------------------------------------------------------------------
    # Value access
    # ------------------------------------------------------------------

    def getValue(self) -> float:
        """Return the numeric spinbox value."""
        return self.value_spinbox.value()

    def setValue(self, value: float) -> None:
        """Set the numeric spinbox value (a programmatic write, not a user edit)."""
        with self._programmatic_write():
            self.value_spinbox.setValue(value)

    def getData(self) -> dict[str, Any]:
        """
        Return the canonical ``qudt:QuantityValue`` dict.

        Returns
        -------
        dict
            Keys: ``value`` (float), ``unit`` (URI), ``unit_symbol`` (str),
            ``quantity_kind`` (URI or None), ``pattern``
            (:attr:`DATA_PATTERN`, the shared
            :data:`~dynamat.ontology.query.quantity_helpers.QUANTITY_VALUE_PATTERN`
            ``"quantity_value"``),
            ``uncertainty`` (float or None — set
            only when uncertainty controls are visible AND the value is
            non-zero), ``role`` (str) only when :meth:`role` is set, and
            ``source`` (str) only when :meth:`source` is set.
        """
        data: dict[str, Any] = {
            "value": self.getValue(),
            "unit": self.getUnit(),
            "unit_symbol": self.getUnitSymbol(),
            "quantity_kind": self.quantity_kind,
            "pattern": self.DATA_PATTERN,
        }
        if self._show_uncertainty:
            unc = self.uncertainty_spinbox.value()
            data["uncertainty"] = unc if unc > 0 else None
        else:
            data["uncertainty"] = None
        role = self.role()
        if role:
            data["role"] = role
        source = self.source()
        if source:
            data["source"] = source
        return data

    def setData(self, data: dict[str, Any]) -> None:
        """
        Restore widget state from a QV-shaped dict.

        Parameters
        ----------
        data : dict
            Must contain ``value`` and one of ``unit`` (full URI or
            ``unit:`` CURIE) / ``unit_symbol``; an empty one names no
            unit and keeps the selection.
            ``uncertainty`` is applied only when present and non-None.
            A non-empty ``source`` goes to :meth:`setSource`; without
            one, a ``"Computed"`` source is cleared (the value written
            is not the engine's) and any other source is kept.
            ``role`` goes to :meth:`setRole`; without one the role is
            cleared (the writer derives it).

        Raises
        ------
        ValueError
            If the named unit is not one of the widget's units.  It is
            checked before anything is written, so the widget is left
            untouched.
        """
        unit_index = self._resolve_data_unit(data)
        with self._programmatic_write():
            if "value" in data:
                self.setValue(data["value"])
            if unit_index is not None:
                self.unit_combobox.setCurrentIndex(unit_index)
            if "uncertainty" in data and data["uncertainty"] is not None:
                self.uncertainty_spinbox.setValue(float(data["uncertainty"]))
        self.setRole(data.get("role"))
        source = data.get("source")
        if source:
            self.setSource(str(source))
        elif self.source() == COMPUTED_SOURCE:
            self.setSource(None)

    def clear(self) -> None:
        """Reset both spinboxes to 0, select the first unit, clear the source and role."""
        with self._programmatic_write():
            self.value_spinbox.setValue(0.0)
        self.uncertainty_spinbox.setValue(0.0)
        if self.unit_combobox.count() > 0:
            self.unit_combobox.setCurrentIndex(0)
        self.setSource(None)
        self.setRole(None)

    # ------------------------------------------------------------------
    # Range / read-only / visibility
    # ------------------------------------------------------------------

    # The range / decimals setters may clamp or round the value; that is
    # a programmatic write, so it never clears a Computed source.

    def setMinimum(self, minimum: float) -> None:
        """Set the value spinbox minimum."""
        with self._programmatic_write():
            self.value_spinbox.setMinimum(minimum)

    def setMaximum(self, maximum: float) -> None:
        """Set the value spinbox maximum."""
        with self._programmatic_write():
            self.value_spinbox.setMaximum(maximum)

    def setRange(self, minimum: float, maximum: float) -> None:
        """Set both ends of the value spinbox range."""
        with self._programmatic_write():
            self.value_spinbox.setMinimum(minimum)
            self.value_spinbox.setMaximum(maximum)

    def setDecimals(self, decimals: int) -> None:
        """Set the number of decimal places shown in the value spinbox."""
        with self._programmatic_write():
            self.value_spinbox.setDecimals(decimals)

    def setSingleStep(self, step: float) -> None:
        """Set the value spinbox step size."""
        self.value_spinbox.setSingleStep(step)

    def setReadOnly(self, readonly: bool) -> None:
        """
        Cascade read-only mode to every sub-widget.

        Parameters
        ----------
        readonly : bool
            When ``True``, the numeric spinbox and uncertainty spinbox
            become read-only and the unit combo is disabled. The
            dependency and calculation engines can still update the
            widget programmatically via :meth:`setData` / :meth:`setValue`
            / :meth:`setUnit`, which is why this is a ``setReadOnly``
            cascade rather than a ``setEnabled`` toggle of the wrapper.

        Notes
        -----
        Exposing this method lets
        :meth:`dynamat.gui.core.widget_factory.WidgetFactory._apply_common_properties`
        honour ``is_read_only`` on measurement properties uniformly with
        every other widget type — the factory's ``hasattr`` probe no
        longer falls through to the "doesn't support read-only mode
        directly" warning for ``QuantityValueWidget``.
        """
        self.value_spinbox.setReadOnly(readonly)
        self.unit_combobox.setEnabled(not readonly)
        self.uncertainty_spinbox.setReadOnly(readonly)

    def isReadOnly(self) -> bool:
        """Return whether the value spinbox is in read-only mode."""
        return self.value_spinbox.isReadOnly()

    def setShowUncertainty(self, show: bool) -> None:
        """Show or hide the ± uncertainty controls at runtime."""
        self._show_uncertainty = show
        self.uncertainty_label.setVisible(show)
        self.uncertainty_spinbox.setVisible(show)

    def setEnabled(self, enabled: bool) -> None:
        """Enable or disable all three sub-widgets together."""
        super().setEnabled(enabled)
        self.value_spinbox.setEnabled(enabled)
        self.unit_combobox.setEnabled(enabled)
        self.uncertainty_spinbox.setEnabled(enabled)
