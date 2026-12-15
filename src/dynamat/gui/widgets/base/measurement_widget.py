"""
Shared base for the measurement widgets: the point value and the bounds corridor.

Role
----
Declares the surface that every measurement input on a form exposes,
whatever shape of measurement it holds: unit selection, whole-widget
data I/O, range configuration, read-only / enabled cascades, and two
change signals.  The split is by what varies: the **unit machinery is
shared, concrete code on this base** (the unit combo, its population
from QUDT unit records with default-unit matching, ``getUnit`` /
``getUnitSymbol`` / ``setUnit`` / ``setUnitBySymbol``, and the combo's
``unitChanged`` / ``dataChanged`` wiring), while the **value and data
semantics stay per member** (``getData`` / ``setData`` / ``clear``,
range, read-only / enabled), declared here as stubs.
:class:`QuantityValueWidget` (a point
``qudt:QuantityValue``, and through it
:class:`ProvenancedQuantityValueWidget`) and
:class:`BoundsQuantityValueWidget` (a ``qudt:lowerBound`` /
``qudt:upperBound`` corridor) both inherit it.  A form-layer seam that
only needs "any measurement widget" dispatches on
``isinstance(widget, MeasurementWidget)``, so a new measurement shape
(e.g. an image threshold corridor) is picked up there without a new
branch.

Ontology Terms
--------------
- ``qudt:QuantityValue`` — point-value BNode shape (``DATA_PATTERN``
  ``"quantity_value"``)
- ``dyn:BoundsQuantityValue`` — corridor BNode shape carrying
  ``qudt:lowerBound`` / ``qudt:upperBound`` (``DATA_PATTERN``
  ``"bounds"``)
- ``qudt:unit`` / ``qudt:hasQuantityKind`` — carried by both shapes;
  the unit is the combo this base owns

Related Modules
---------------
- :mod:`dynamat.gui.widgets.base.quantity_value_widget` — point-value
  member of the family
- :mod:`dynamat.gui.widgets.base.bounds_quantity_value_widget` —
  corridor member of the family
- :mod:`dynamat.gui.dependencies.widget_values` — dependency-engine
  dispatch; unit read / write, value write, reset and trigger wiring
  test this base
- :mod:`dynamat.gui.core.data_handler` — form-data dispatch; extract,
  dict write and reset test this base
- :mod:`dynamat.gui.widgets.base.base_wizard_page` — view-mode lock
  treats any family member as one unit
- :meth:`dynamat.ontology.core.namespace_manager.NamespaceManager.normalize_qudt_uri`
  — the QUDT prefix expansion behind default-unit matching

Notes
-----
- **Not an ABC.** PyQt6 widgets use the ``sip.wrappertype`` metaclass,
  which conflicts with :class:`abc.ABCMeta` ("metaclass conflict" at
  class creation).  The value-side surface is therefore a set of plain
  methods that raise :class:`NotImplementedError` (``setEnabled`` aside,
  which passes through to ``QWidget`` because members reach it via
  ``super()``); a subclass that forgets one fails loudly on first
  call.  ``tests/gui/widgets/base/test_measurement_widget.py`` asserts
  every concrete member overrides every value-side method and
  redefines none of the shared unit methods, so a member cannot drift
  back to a private copy.
- **One empty-units behaviour.** With no unit choices the combo is
  hidden and empty for every member.  The point value used to show a
  visible placeholder item ``"unit"`` instead, which made
  ``getUnitSymbol()`` report a symbol that is not a unit; the widget
  factory never builds a point value without units (it raises and
  degrades to a double spinbox), so only a direct construction whose
  unit lookup failed (the SHPB raw-data page's voltage fields) could
  reach that branch, and its stored ``unit`` was ``""`` either way.
- **An unknown unit raises; it is never skipped.**
  :meth:`MeasurementWidget.setUnit` compares URIs after
  :meth:`NamespaceManager.normalize_qudt_uri` expansion of both sides,
  so a ``unit:MilliM`` CURIE selects the ``http://qudt.org/vocab/unit/MilliM``
  item.  A unit (URI or symbol) the widget does not offer raises
  :class:`ValueError`.  Both used to compare exactly and leave the
  selection unchanged on a miss: after :meth:`clear` (index 0, ``cm``
  on a length field) ``setData({"value": 10, "unit": "unit:MilliM"})``
  kept ``cm``, and the writer stored 100 mm.  ``setData`` resolves
  the unit before writing any value (:meth:`_resolve_data_unit`), so
  a refused dict leaves the widget untouched.  One exception: a widget
  with no unit choices drops a named unit with a warning, since it
  holds no unit to misread into and the writer refuses its unitless
  ``getData``.
- **The family is not the point-value type.** The corridor is
  deliberately not a :class:`QuantityValueWidget` subclass: the point
  value has a scalar ``getValue`` / ``setValue`` and an uncertainty
  spinbox that a corridor does not.  Sites that need those keep
  ``isinstance(widget, QuantityValueWidget)``; every such site is listed
  in an allow-list in
  ``tests/gui/widgets/base/test_measurement_widget.py``, so a new
  point-only site fails that test until it is classified.
- **The value role travels with the value.**  :meth:`role` /
  :meth:`setRole` are shared by every member: :meth:`getData` reports
  ``role`` when it is set and :meth:`setData` restores it from a loaded
  dict (a dict without ``role`` clears it, so a population-rule copy
  takes the target property's role), so a stored
  ``dyn:DeterminedValue`` round-trips load, save instead of coming back
  with the property's entry role.  On the point value a hand edit of
  the value clears it too (a value the user typed is the entry role's,
  as it is no longer the engine's ``"Computed"``); the catalog's
  :class:`ProvenancedQuantityValueWidget` shows it in a role combo
  instead.
- **``dataChanged`` versus the value-bearing signals.** ``dataChanged``
  fires whenever anything :meth:`MeasurementWidget.getData` reports
  changes, including the provenance row of
  :class:`ProvenancedQuantityValueWidget` (a citation keystroke).
  Dependency-trigger wiring for the point value therefore connects the
  narrower ``valueChanged`` / ``uncertaintyChanged`` / ``unitChanged``
  so provenance edits do not re-fire calculations; see
  :func:`dynamat.gui.dependencies.widget_values.connect_trigger_signal`.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, NoReturn

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QWidget

from ....ontology.core.namespace_manager import NamespaceManager
from ....ontology.value_roles import role_class

logger = logging.getLogger(__name__)


class MeasurementWidget(QWidget):
    """
    Base class for form widgets that hold a measurement with a unit.

    Owns the unit machinery every member shares — the unit combo, its
    population from QUDT unit records, default-unit matching, the unit
    accessors and the ``unitChanged`` / ``dataChanged`` wiring of the
    combo — and declares the value-side surface a form-layer seam may
    rely on for any measurement widget.  The value-side methods (data
    I/O, range, read-only) raise :class:`NotImplementedError` here and
    every concrete member overrides them, :meth:`setEnabled` included.
    Shape-specific accessors (``getValue`` / ``setValue`` on the point
    value, ``getLowerBound`` / ``getUpperBound`` on the corridor) stay on
    the concrete classes.

    A member's ``__init__`` sets :attr:`default_unit` and
    :attr:`available_units`, builds its layout with the combo from
    :meth:`_build_unit_combobox`, then calls :meth:`_populate_units` and
    :meth:`_connect_unit_signals`.

    Attributes
    ----------
    DATA_PATTERN : str
        Class-level tag written as ``"pattern"`` in :meth:`getData`
        output and read by the RDF writer to pick the BNode shape:
        ``"quantity_value"`` or ``"bounds"``.  Empty on the base;
        each member binds one of the two constants
        :mod:`dynamat.ontology.query.quantity_helpers` owns
        (``QUANTITY_VALUE_PATTERN`` / ``BOUNDS_PATTERN``), the same
        objects every graph reader keys on, so the tag is spelled once.
    unitChanged : pyqtSignal[str]
        Emitted with the unit symbol when the unit selection changes.
    dataChanged : pyqtSignal
        Emitted whenever any part of :meth:`getData` output changes.
    unit_combobox : QComboBox
        The unit dropdown; item text is the unit symbol, item data the
        unit URI.  Hidden when the widget has no unit choices.
    default_unit : str or None
        Prefixed or full unit URI preselected by :meth:`_populate_units`.
    available_units : list
        QUDT unit records (``.symbol``, ``.uri``, optional ``.name`` /
        ``.label`` / ``.is_default``) that fill the combo.

    See Also
    --------
    dynamat.gui.widgets.base.quantity_value_widget.QuantityValueWidget :
        Point-value member.
    dynamat.gui.widgets.base.bounds_quantity_value_widget.BoundsQuantityValueWidget :
        Corridor member.
    """

    DATA_PATTERN: ClassVar[str] = ""

    # Value role getData reports (None: the writer derives it); set per
    # instance by setRole.
    _role: str | None = None

    unitChanged = pyqtSignal(str)
    dataChanged = pyqtSignal()

    # Set by each member's __init__ before the unit machinery runs.
    default_unit: str | None
    available_units: list
    unit_combobox: QComboBox

    def _not_implemented(self, method: str) -> NoReturn:
        """Raise the error every unimplemented surface method raises."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement MeasurementWidget.{method}"
        )

    # ------------------------------------------------------------------
    # Unit machinery (shared, concrete)
    # ------------------------------------------------------------------

    def _build_unit_combobox(self) -> QComboBox:
        """Create :attr:`unit_combobox` with the family's sizing and style."""
        self.unit_combobox = QComboBox()
        self.unit_combobox.setMinimumWidth(100)
        self.unit_combobox.setMaximumWidth(120)
        self.unit_combobox.setStyleSheet(
            "QComboBox { border: 1px solid gray; padding: 2px; }"
        )
        return self.unit_combobox

    def _populate_units(self) -> None:
        """
        Fill :attr:`unit_combobox` from :attr:`available_units`.

        Selects :attr:`default_unit` by direct URI match, the unit's
        ``is_default`` flag, or a match after
        :meth:`_normalize_uri` (the last match wins); falls back to
        index 0.  With no unit choices the combo is hidden and left
        empty, so :meth:`getUnit` and :meth:`getUnitSymbol` both return
        ``""``: a dimensionless corridor renders as its spinboxes alone,
        and a point value whose unit list failed to load shows no fake
        unit entry.
        """
        self.unit_combobox.clear()

        if not self.available_units:
            self.unit_combobox.setVisible(False)
            logger.debug("%s: no unit choices; unit combo hidden",
                         type(self).__name__)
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
                self.unit_combobox.setItemData(
                    i, tooltip, Qt.ItemDataRole.ToolTipRole
                )

                if self.default_unit and uri == self.default_unit:
                    default_index = i
                elif getattr(unit_info, "is_default", False):
                    default_index = i
                elif self.default_unit and (
                    self._normalize_uri(self.default_unit)
                    == self._normalize_uri(uri)
                ):
                    default_index = i
            except Exception as e:  # noqa: BLE001 - one bad record must not blank the combo
                logger.error(f"Error processing unit {i}: {e}", exc_info=True)

        if default_index >= 0:
            self.unit_combobox.setCurrentIndex(default_index)
        elif self.unit_combobox.count() > 0:
            self.unit_combobox.setCurrentIndex(0)

    @staticmethod
    def _normalize_uri(uri: str) -> str:
        """Resolve prefixed ``unit:`` / ``qkdv:`` URIs to full IRI form.

        Delegates to :meth:`NamespaceManager.normalize_qudt_uri`, the
        single-sourced QUDT prefix expansion shared across the OM-free
        base widgets.
        """
        return NamespaceManager.normalize_qudt_uri(uri)

    def _connect_unit_signals(self) -> None:
        """Forward the combo's text changes to ``unitChanged`` and ``dataChanged``."""
        self.unit_combobox.currentTextChanged.connect(self.unitChanged.emit)
        self.unit_combobox.currentTextChanged.connect(self.dataChanged.emit)

    def getUnit(self) -> str:
        """
        Return the selected unit URI.

        Returns
        -------
        str
            The combo item's stored URI, in the form the unit record
            carried (full or prefixed); ``""`` when no unit is selected
            or the widget has no unit choices.
        """
        return self.unit_combobox.currentData() or ""

    def getUnitSymbol(self) -> str:
        """
        Return the selected unit's display symbol.

        Returns
        -------
        str
            Symbol such as ``"MPa"``; ``""`` when no unit is selected or
            the widget has no unit choices.
        """
        return self.unit_combobox.currentText()

    def _unit_error(self, kind: str, unit: str) -> ValueError:
        """Build the error an unknown unit URI or symbol raises."""
        owner = getattr(self, "property_uri", None) or type(self).__name__
        choices = ", ".join(
            self.unit_combobox.itemText(i)
            for i in range(self.unit_combobox.count())
        ) or "none"
        return ValueError(
            f"{owner}: unit {kind} {unit!r} is not one of this widget's "
            f"units ({choices}); refusing to keep the previous unit, which "
            "would misread the value"
        )

    def _unit_index(self, unit_uri: str) -> int:
        """
        Return the combo index of *unit_uri*, compared after prefix expansion.

        Both sides go through :meth:`_normalize_uri`
        (:meth:`NamespaceManager.normalize_qudt_uri`), so ``unit:MilliM``
        and ``http://qudt.org/vocab/unit/MilliM`` select the same item
        whichever form the unit record stored.

        Raises
        ------
        ValueError
            If no unit choice matches.
        """
        target = self._normalize_uri(str(unit_uri))
        if target:
            for i in range(self.unit_combobox.count()):
                if self._normalize_uri(str(self.unit_combobox.itemData(i) or "")) == target:
                    return i
        raise self._unit_error("URI", str(unit_uri))

    def _unit_symbol_index(self, unit_symbol: str) -> int:
        """
        Return the combo index whose display symbol equals *unit_symbol*.

        Raises
        ------
        ValueError
            If no unit choice has that symbol.
        """
        if unit_symbol:
            for i in range(self.unit_combobox.count()):
                if self.unit_combobox.itemText(i) == unit_symbol:
                    return i
        raise self._unit_error("symbol", str(unit_symbol))

    def _resolve_data_unit(self, data: dict[str, Any]) -> int | None:
        """
        Return the combo index a :meth:`setData` dict names, or None.

        ``unit`` wins over ``unit_symbol``; an empty or missing value
        means the dict names no unit (an empty-units widget's
        :meth:`getData` reports ``""`` for both).  Members call this
        *before* writing any value, so an unknown unit raises with the
        widget untouched.

        A widget with no unit choices (its QUDT lookup failed) holds no
        unit at all, so a named unit is dropped with a warning instead
        of raising: nothing can be misread, because its :meth:`getData`
        reports ``unit`` ``""`` and
        :func:`~dynamat.gui.parsers.rdf_core.create_quantity_value`
        refuses a unitless value.

        Raises
        ------
        ValueError
            If the dict names a unit this widget does not offer.
        """
        named = data.get("unit") or data.get("unit_symbol")
        if named and self.unit_combobox.count() == 0:
            logger.warning(
                "%s has no unit choices; unit %r not kept (the value "
                "cannot be saved without one)",
                getattr(self, "property_uri", None) or type(self).__name__,
                named,
            )
            return None
        if data.get("unit"):
            return self._unit_index(data["unit"])
        if data.get("unit_symbol"):
            return self._unit_symbol_index(data["unit_symbol"])
        return None

    def setUnit(self, unit_uri: str) -> None:
        """
        Select the unit whose URI matches *unit_uri*.

        Works while the widget is read-only (the combo is only disabled,
        and ``setCurrentIndex`` ignores that), so the calculation engine
        can move a derived field's unit programmatically.

        Parameters
        ----------
        unit_uri : str
            Unit URI, full or prefixed (``unit:MilliM``); compared after
            :meth:`NamespaceManager.normalize_qudt_uri` expansion of
            both sides, so the form the unit record stored does not
            matter.

        Raises
        ------
        ValueError
            If *unit_uri* is not one of the widget's units.  The
            selection is left unchanged; a value written next to an
            unmatched unit would be read in whatever unit the combo
            happened to show.
        """
        self.unit_combobox.setCurrentIndex(self._unit_index(unit_uri))

    def setUnitBySymbol(self, unit_symbol: str) -> None:
        """
        Select the unit whose display symbol equals *unit_symbol*.

        Parameters
        ----------
        unit_symbol : str
            Displayed symbol, compared exactly.

        Raises
        ------
        ValueError
            If no unit has that symbol; the selection is left unchanged.
        """
        self.unit_combobox.setCurrentIndex(self._unit_symbol_index(unit_symbol))

    # ------------------------------------------------------------------
    # Value role
    # ------------------------------------------------------------------

    def role(self) -> str | None:
        """Return the value role :meth:`getData` reports, or ``None``."""
        return self._role

    def setRole(self, role: str | None) -> None:
        """
        Set the value role :meth:`getData` reports.

        Parameters
        ----------
        role : str or None
            ``"Specified"``, ``"Measured"`` or ``"Determined"``
            (:mod:`dynamat.ontology.value_roles`), the role class the
            writer types the stored value with; ``None`` or ``""``
            clears it, and the writer then derives the role (the
            property's ``dyn:hasValueRole``, or Determined for a
            ``"Computed"`` value).  Emits ``dataChanged`` when it
            changes.

        Raises
        ------
        ValueError
            If *role* is not a role word.
        """
        role = role or None
        if role is not None:
            role_class(role)  # validates the word
        if role == self._role:
            return
        self._role = role
        self.dataChanged.emit()

    # ------------------------------------------------------------------
    # Whole-widget data
    # ------------------------------------------------------------------

    def getData(self) -> dict[str, Any]:
        """
        Return the widget state as the dict the RDF writer consumes.

        Returns
        -------
        dict
            Always carries ``"pattern"`` equal to :attr:`DATA_PATTERN`;
            the remaining keys depend on the measurement shape.
        """
        self._not_implemented("getData")

    def setData(self, data: dict[str, Any]) -> None:
        """
        Restore the widget state from a dict of :meth:`getData` shape.

        Parameters
        ----------
        data : dict
            Keys absent from *data* leave the matching control unchanged.

        Raises
        ------
        ValueError
            If *data* names a unit the widget does not offer
            (:meth:`_resolve_data_unit`); members resolve the unit
            before writing anything, so the widget is left untouched.
        """
        self._not_implemented("setData")

    def clear(self) -> None:
        """Reset every control to its empty default."""
        self._not_implemented("clear")

    # ------------------------------------------------------------------
    # Range configuration
    # ------------------------------------------------------------------

    def setMinimum(self, minimum: float) -> None:
        """
        Set the minimum on every numeric control.

        Parameters
        ----------
        minimum : float
            Lower limit accepted by the spinboxes.
        """
        self._not_implemented("setMinimum")

    def setMaximum(self, maximum: float) -> None:
        """
        Set the maximum on every numeric control.

        Parameters
        ----------
        maximum : float
            Upper limit accepted by the spinboxes.
        """
        self._not_implemented("setMaximum")

    def setRange(self, minimum: float, maximum: float) -> None:
        """
        Set both range limits on every numeric control.

        Parameters
        ----------
        minimum : float
            Lower limit.
        maximum : float
            Upper limit.
        """
        self._not_implemented("setRange")

    def setDecimals(self, decimals: int) -> None:
        """
        Set the displayed decimal places on every numeric control.

        Parameters
        ----------
        decimals : int
            Number of decimal places.
        """
        self._not_implemented("setDecimals")

    def setSingleStep(self, step: float) -> None:
        """
        Set the step size on every numeric control.

        Parameters
        ----------
        step : float
            Increment applied by the spinbox arrows.
        """
        self._not_implemented("setSingleStep")

    # ------------------------------------------------------------------
    # Read-only / enabled
    # ------------------------------------------------------------------

    def setReadOnly(self, readonly: bool) -> None:
        """
        Lock or unlock every user-editable control as one unit.

        Callers (view mode, ``gui:isReadOnly`` properties, population
        ``make_read_only``) call this on the wrapper and never touch the
        child controls, so the implementation must cascade to all of
        them.  Programmatic :meth:`setData` / :meth:`setUnit` keep
        working while read-only.

        Parameters
        ----------
        readonly : bool
            ``True`` to lock, ``False`` to unlock.
        """
        self._not_implemented("setReadOnly")

    def isReadOnly(self) -> bool:
        """
        Return whether the widget is locked by :meth:`setReadOnly`.

        Returns
        -------
        bool
            The value view mode snapshots and later restores.
        """
        self._not_implemented("isReadOnly")

    def setEnabled(self, enabled: bool) -> None:
        """
        Enable or disable the wrapper and explicitly every child control.

        ``QWidget.setEnabled(True)`` does not re-enable a child that was
        disabled on its own (the unit combo under :meth:`setReadOnly`),
        so members override this to cascade explicitly.  Unlike the rest
        of the surface this base implementation is concrete: it enables
        the wrapper itself (``QWidget.setEnabled``) and is what a
        member's override reaches through ``super().setEnabled``.

        Parameters
        ----------
        enabled : bool
            ``True`` to enable, ``False`` to disable.
        """
        super().setEnabled(enabled)
