"""
Widget-type dispatch primitives for form-field I/O.

Role
----
Hosts the read / write / reset / signal-connect / visibility helpers
that :class:`DependencyManager` invokes on every form widget it
orchestrates.  Extracted from :mod:`dependency_manager` in commit
``c98419f`` because every widget-type ``isinstance`` dispatch lived
in that single file in four shapes (extract / set / reset /
signal-connect) — repetition that crossed clean abstraction
boundaries.  The free-function form keeps these helpers reusable
beyond :class:`DependencyManager`.

Related Modules
---------------
- :mod:`dynamat.gui.dependencies.dependency_manager` — sole runtime
  consumer; calls every helper through thin wrapper methods that
  resolve form-field URIs to widgets first.
- :mod:`dynamat.gui.widgets.base.measurement_widget` — supplies
  :class:`MeasurementWidget`, the base shared by the point value and
  the bounds corridor; the family-wide branches dispatch on it.
- :mod:`dynamat.gui.widgets.base.quantity_value_widget` — supplies
  :class:`QuantityValueWidget`, matched ahead of the family branch
  wherever the point value needs its scalar or uncertainty handling.
- :mod:`dynamat.gui.core.form_field` — supplies :class:`FormField`,
  the widget+label pair :func:`set_field_visibility` toggles together.
- :mod:`dynamat.gui.core.data_handler` — supplies ``coerce_qdate`` (the
  ``QDateEdit`` write) and ``is_rule_hidden``, the test for the state
  :func:`set_field_visibility` leaves a hidden field in.

Notes
-----
- :func:`set_field_visibility` is the one helper that needs the full
  :class:`FormField` (it toggles both the input widget *and* its
  label widget); every other helper takes the widget alone.  This is
  why the function takes ``field`` rather than ``widget``.
- Measurement widgets are dispatched in two tiers.  A
  ``QuantityValueWidget`` branch comes first wherever the point value
  is handled differently (scalar read / write, value-only reset,
  uncertainty, the value-bearing trigger signals); a
  ``MeasurementWidget`` branch after it covers every other member of
  the family, today the bounds corridor, through the shared surface
  (``getData`` / ``setData`` / ``clear`` / ``getUnit`` / ``setUnit`` /
  ``dataChanged``).  :func:`extract_widget_unit` and
  :func:`set_widget_unit` need no point-value branch at all.  The
  point-only branches are listed in the allow-list in
  ``tests/gui/widgets/base/test_measurement_widget.py``.
- :func:`set_widget_source` is point-only too: the calculation action
  marks its target ``"Computed"`` (``dc:source``) through it, and a
  scalar result only ever lands on a point value or a primitive.
- A field :func:`set_field_visibility` hides is "rule-hidden"
  (``is_rule_hidden``: the widget's explicit hidden state).  No other
  form code hides a field widget, which is what lets the rules and the
  form-data handler treat that state as "a rule hid this field".
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

from PyQt6.QtCore import QDate, Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QSpinBox,
    QWidget,
)

from ..core.data_handler import coerce_qdate, mark_value_set
from ..widgets.base.measurement_widget import MeasurementWidget
from ..widgets.base.quantity_value_widget import QuantityValueWidget
from ..widgets.base.specimen_id_widget import SpecimenIDWidget

if TYPE_CHECKING:
    from ..core.form_field import FormField


# ============================================================================
# READ
# ============================================================================

def extract_widget_value(widget: QWidget) -> Any:
    """Return the current value of *widget*.

    For ``QComboBox`` returns the URI from ``currentData()`` if
    non-empty, otherwise the visible text (so constraints can match
    against placeholders like ``"(Select...)"``).  For
    ``QListWidget`` returns the list of URIs from selected items'
    ``UserRole`` data, or ``None`` if empty.  A
    :class:`QuantityValueWidget` returns its scalar value; any other
    :class:`MeasurementWidget` (the bounds corridor) returns its whole
    :meth:`~MeasurementWidget.getData` dict, since it has no single
    scalar.  Other widget types return their native value.

    Parameters
    ----------
    widget : QWidget
        Widget to read.

    Returns
    -------
    Any
        The native value (str / int / float / bool / list / dict
        depending on widget type), or ``None`` for unknown widget
        types.
    """
    if isinstance(widget, QComboBox):
        data = widget.currentData()
        if data == "":
            # Placeholder option — return text so constraints see it
            return widget.currentText()
        if data:
            data_str = str(data)
            return data_str if ('#' in data_str or '/' in data_str) else data
        return widget.currentText()
    if isinstance(widget, QListWidget):
        selected = [
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in widget.selectedItems()
            if item.data(Qt.ItemDataRole.UserRole)
        ]
        return selected or None
    if isinstance(widget, QLineEdit):
        return widget.text()
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        return widget.value()
    if isinstance(widget, QuantityValueWidget):
        # Point-only: conditions and calculations read the scalar.
        return widget.getValue()
    if isinstance(widget, MeasurementWidget):
        return widget.getData()
    if isinstance(widget, SpecimenIDWidget):
        return widget.getData()
    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    return None


def extract_widget_unit(widget: QWidget) -> str | None:
    """Return the currently-selected unit URI of a measurement widget.

    Used by :class:`DependencyManager` to honour the user's runtime
    unit choice on any :class:`MeasurementWidget` (e.g. switching a
    point diameter from ``unit:MilliM`` to ``unit:IN``, or a corridor
    from ``unit:MegaPA`` to ``unit:PA``) instead of the property's
    static ``dyn:hasUnit`` annotation when converting to SI.

    Parameters
    ----------
    widget : QWidget
        Widget to read.

    Returns
    -------
    str or None
        The selected unit URI; ``None`` for a non-measurement widget
        or when the unit selection is empty (a dimensionless corridor
        has no unit combo).  Callers fall back to the property's static
        unit in both cases.
    """
    if isinstance(widget, MeasurementWidget):
        return widget.getUnit() or None
    return None


def set_widget_unit(widget: QWidget, unit_uri: str) -> None:
    """Select *unit_uri* on a measurement widget; no-op for other widgets.

    Goes through :meth:`MeasurementWidget.setUnit`, which works even
    while the unit combo is disabled by
    :meth:`MeasurementWidget.setReadOnly`, so programmatic updates from
    the calculation engine still land on ``gui:isReadOnly`` measurement
    properties (e.g. cross-section auto-derived from diameter).

    Parameters
    ----------
    widget : QWidget
        Target widget; only a :class:`MeasurementWidget` is touched.
    unit_uri : str
        Unit URI to select, full or ``unit:`` CURIE.

    Raises
    ------
    ValueError
        If the measurement widget does not offer *unit_uri*
        (:meth:`MeasurementWidget.setUnit`); the calculation that
        asked for it is then logged and skipped rather than shown in
        the wrong unit.
    """
    if isinstance(widget, MeasurementWidget):
        widget.setUnit(unit_uri)


def set_widget_decimals(widget: QWidget, decimals: int) -> None:
    """Set the displayed decimal places on a measurement widget; no-op otherwise.

    Goes through :meth:`MeasurementWidget.setDecimals`, implemented by
    every family member (point value and bounds corridor). Lets the
    calculation engine widen the spinbox precision when a compositional
    result displays in an SI unit that leaves few significant figures
    at the widget's default 6 decimals (see
    :func:`dynamat.ontology.core.precision.decimals_for`).

    Parameters
    ----------
    widget : QWidget
        Target widget; only a :class:`MeasurementWidget` is touched.
    decimals : int
        Number of decimal places to display.
    """
    if isinstance(widget, MeasurementWidget):
        widget.setDecimals(decimals)


# ============================================================================
# WRITE
# ============================================================================

def set_widget_value(widget: QWidget, value: Any, *, logger: logging.Logger) -> None:
    """Set *value* on *widget* using the appropriate type-specific setter.

    For combo boxes the lookup tries ``findData`` (URI match) first
    and falls back to ``findText`` for non-URI values.  For
    multi-select list widgets, *value* may be a single URI or a list.
    A :class:`QuantityValueWidget` accepts a QV dict or a bare scalar;
    any other :class:`MeasurementWidget` (the bounds corridor) accepts
    only a dict of its :meth:`~MeasurementWidget.getData` shape and
    logs a warning for anything else, since a scalar has no place in a
    corridor (e.g. a calculation rule whose target is a bounds
    property).  A ``QDateEdit`` takes any shape
    :func:`~dynamat.gui.core.data_handler.coerce_qdate` reads (an ISO
    string from an individual, a ``datetime.date`` from a loaded
    record) and logs a warning for anything else, so a batch's
    ``dyn:hasManufacturedDate`` lands on the specimen form.  A plain
    spinbox is marked as set
    (:func:`~dynamat.gui.core.data_handler.mark_value_set`), so a rule's
    zero is saved like any other value.  Unknown widget types are
    silently ignored.

    Parameters
    ----------
    widget : QWidget
        Widget to write to.
    value : Any
        New value; coerced to the widget's native type at the
        type-specific branch (e.g. ``int(value)`` for ``QSpinBox``).
    logger : logging.Logger
        Logger used to warn when a combo box value cannot be matched
        by ``findData`` or ``findText``, or when a non-dict value is
        written to a non-point measurement widget.  Required keyword
        argument —
        callers pass their own logger so failures land in the right
        module's log stream.
    """
    if isinstance(widget, QLabel):
        widget.setText(str(value))
        return
    if isinstance(widget, QLineEdit):
        widget.setText(str(value))
        return
    if isinstance(widget, QSpinBox):
        widget.setValue(int(value))
        mark_value_set(widget)   # a rule's value, 0 included
        return
    if isinstance(widget, QDoubleSpinBox):
        widget.setValue(float(value))
        mark_value_set(widget)
        return
    if isinstance(widget, QuantityValueWidget):
        # Point-only: a bare scalar lands on the value spinbox.
        if isinstance(value, dict):
            widget.setData(value)
        else:
            widget.setValue(float(value))
        return
    if isinstance(widget, MeasurementWidget):
        if isinstance(value, dict):
            widget.setData(value)
        else:
            logger.warning(
                f"{type(widget).__name__} takes a {widget.DATA_PATTERN!r} "
                f"dict, not {type(value).__name__} {value!r}; left unchanged"
            )
        return
    if isinstance(widget, SpecimenIDWidget):
        widget.set_specimen_id(str(value))
        return
    if isinstance(widget, QCheckBox):
        widget.setChecked(bool(value))
        return
    if isinstance(widget, QDateEdit):
        qdate = coerce_qdate(value)
        if qdate is None:
            logger.warning(f"Not a date for {type(widget).__name__}: {value!r}; left unchanged")
        else:
            widget.setDate(qdate)
        return
    if isinstance(widget, QComboBox):
        value_str = str(value)
        index = widget.findData(value_str)
        if index < 0:
            index = widget.findText(value_str)
        if index >= 0:
            widget.setCurrentIndex(index)
        else:
            logger.warning(f"Could not find combo item for value: {value_str}")
        return
    if isinstance(widget, QListWidget):
        widget.clearSelection()
        if value is None:
            return
        value_list = value if isinstance(value, list) else [value]
        value_strs = [str(v) for v in value_list]
        existing_uris = {
            str(widget.item(i).data(Qt.ItemDataRole.UserRole))
            for i in range(widget.count())
            if widget.item(i).data(Qt.ItemDataRole.UserRole)
        }
        # Inject incoming URIs that aren't pre-populated (e.g. SHPB
        # tests + FEA models that live in sibling TTL files rather
        # than the catalog individuals graph).  Without this, the
        # value silently fails to render because the widget has no
        # matching item.
        from PyQt6.QtWidgets import QListWidgetItem
        for uri in value_strs:
            if uri and uri not in existing_uris:
                label = uri.rsplit('#', 1)[-1].rsplit('/', 1)[-1] or uri
                new_item = QListWidgetItem(label)
                new_item.setData(Qt.ItemDataRole.UserRole, uri)
                widget.addItem(new_item)
                existing_uris.add(uri)
        for i in range(widget.count()):
            item = widget.item(i)
            item_uri = item.data(Qt.ItemDataRole.UserRole)
            if item_uri and str(item_uri) in value_strs:
                item.setSelected(True)


def set_widget_uncertainty(widget: QWidget, uncertainty: float) -> None:
    """Set the uncertainty value on a :class:`QuantityValueWidget`.

    No-op for any other widget type — uncertainty is a
    measurement-pattern concern that does not generalise to primitive
    widgets.

    Parameters
    ----------
    widget : QWidget
        Target widget; only :class:`QuantityValueWidget` is touched.
    uncertainty : float
        Absolute uncertainty written to the widget's uncertainty
        spinbox.
    """
    if isinstance(widget, QuantityValueWidget):
        # Point-only: the uncertainty spinbox exists only on the point value.
        widget.uncertainty_spinbox.setValue(uncertainty)


def set_widget_source(widget: QWidget, source: str | None) -> None:
    """Set the ``dc:source`` slot of a :class:`QuantityValueWidget`.

    No-op for any other widget type: a calculation result is a scalar,
    so its target is a point value or a primitive spinbox, and a
    primitive literal has no QuantityValue node to carry ``dc:source``.

    Parameters
    ----------
    widget : QWidget
        Target widget; only :class:`QuantityValueWidget` is touched.
    source : str or None
        Source text (``"Computed"`` from the calculation action), or
        ``None`` to clear.
    """
    if isinstance(widget, QuantityValueWidget):
        # Point-only: the source slot lives on the point value.
        widget.setSource(source)


def reset_widget_to_default(widget: QWidget) -> None:
    """Reset *widget* to a sensible empty/zero state for its type.

    Used by population constraints when the trigger selection is
    cleared, or when the source has no value for a populated field.
    A :class:`QuantityValueWidget` has only its value zeroed (unit and
    uncertainty are kept); any other :class:`MeasurementWidget` is
    reset through :meth:`MeasurementWidget.clear`.  A ``QDateEdit``
    goes back to today, its construction default (as
    :meth:`FormDataHandler.reset_widget_value` does), so clearing a
    batch does not leave the batch's date behind.  A plain spinbox goes
    to 0 with its set mark cleared
    (:func:`~dynamat.gui.core.data_handler.mark_value_set`): a cleared
    field reads as not filled.

    Parameters
    ----------
    widget : QWidget
        Widget to reset.  Unknown widget types are silently ignored.
    """
    if isinstance(widget, QComboBox):
        widget.setCurrentIndex(0)  # First entry is usually "(Select...)"
    elif isinstance(widget, QListWidget):
        widget.clearSelection()
    elif isinstance(widget, QLineEdit):
        widget.clear()
    elif isinstance(widget, QSpinBox):
        widget.setValue(0)
        mark_value_set(widget, False)   # cleared: not filled
    elif isinstance(widget, QDoubleSpinBox):
        widget.setValue(0.0)
        mark_value_set(widget, False)
    elif isinstance(widget, QuantityValueWidget):
        # Point-only: zero the value, keep the unit and uncertainty.
        widget.setValue(0.0)
    elif isinstance(widget, MeasurementWidget):
        widget.clear()
    elif isinstance(widget, SpecimenIDWidget):
        widget.clear()
    elif isinstance(widget, QCheckBox):
        widget.setChecked(False)
    elif isinstance(widget, QDateEdit):
        widget.setDate(QDate.currentDate())


# ============================================================================
# VISIBILITY / ENABLED
# ============================================================================

def set_field_visibility(field: "FormField", visible: bool) -> None:
    """Toggle visibility of a :class:`FormField`'s widget *and* label.

    Parameters
    ----------
    field : FormField
        The form-field record holding both the input widget and its
        associated label widget.
    visible : bool
        ``True`` to show, ``False`` to hide.
    """
    field.widget.setVisible(visible)
    if field.label_widget is not None:
        field.label_widget.setVisible(visible)


def is_widget_read_only(widget: QWidget) -> bool:
    """Return whether *widget* is locked against edits.

    ``True`` for a disabled widget, or one whose ``isReadOnly()`` says
    so (a :class:`SpecimenIDWidget` the specimen form locked on a loaded
    or saved specimen, a read-only line edit or spin box).  The
    dependency manager does not generate into, or clear, a locked
    generation target.

    Parameters
    ----------
    widget : QWidget
        Widget to inspect.

    Returns
    -------
    bool
        ``True`` when the user (and so the rules) must not change it.
    """
    if not widget.isEnabled():
        return True
    is_read_only = getattr(widget, "isReadOnly", None)
    return bool(is_read_only()) if callable(is_read_only) else False


def set_widget_enabled(widget: QWidget, enabled: bool) -> None:
    """Enable or disable *widget*.

    Parameters
    ----------
    widget : QWidget
        Widget to toggle.
    enabled : bool
        ``True`` to enable, ``False`` to disable.
    """
    widget.setEnabled(enabled)


# ============================================================================
# SIGNAL CONNECTION
# ============================================================================

def connect_trigger_signal(widget: QWidget, callback: Callable[[], None]) -> bool:
    """Connect *callback* to whichever change-signal *widget* exposes.

    Each widget type has its own "value changed" notification:
    ``QComboBox.currentTextChanged``, ``QSpinBox.valueChanged``, etc.
    For :class:`QuantityValueWidget` three signals are connected:
    ``valueChanged``, ``uncertaintyChanged``, and ``unitChanged``.
    The third lets calculations re-fire when the user changes only
    the unit on a trigger field, so derived targets (e.g. the
    cross-section computed from diameter) follow the trigger's unit
    instead of stranding the user with a stale unit on the read-only
    output.  Without this the ``_derive_compositional_target_unit``
    path in DependencyManager would only run on value changes.
    ``dataChanged`` is not used for the point value because
    :class:`ProvenancedQuantityValueWidget` also emits it on every
    citation keystroke, which must not re-fire calculations.  Any
    other :class:`MeasurementWidget` (the bounds corridor) is wired
    through ``dataChanged``, which for the corridor fires on lower,
    upper and unit changes.

    Parameters
    ----------
    widget : QWidget
        Widget whose change-signal should fire *callback*.
    callback : Callable[[], None]
        Zero-argument callable invoked when the widget value changes.

    Returns
    -------
    bool
        ``True`` when a connection was made, ``False`` for unknown
        widget types.  Callers that want to log the widget class can
        derive it from ``type(widget).__name__`` themselves.
    """
    if isinstance(widget, QComboBox):
        widget.currentTextChanged.connect(lambda *_: callback())
    elif isinstance(widget, (QDoubleSpinBox, QSpinBox)):
        widget.valueChanged.connect(lambda *_: callback())
    elif isinstance(widget, QuantityValueWidget):
        # Point-only: value-bearing signals, excluding provenance edits.
        widget.valueChanged.connect(lambda *_: callback())
        widget.uncertaintyChanged.connect(lambda *_: callback())
        widget.unitChanged.connect(lambda *_: callback())
    elif isinstance(widget, MeasurementWidget):
        widget.dataChanged.connect(lambda *_: callback())
    elif isinstance(widget, SpecimenIDWidget):
        widget.sequenceChanged.connect(lambda *_: callback())
    elif isinstance(widget, QLineEdit):
        widget.textChanged.connect(lambda *_: callback())
    elif isinstance(widget, QCheckBox):
        widget.toggled.connect(lambda *_: callback())
    elif isinstance(widget, QListWidget):
        widget.itemSelectionChanged.connect(lambda *_: callback())
    else:
        return False
    return True
