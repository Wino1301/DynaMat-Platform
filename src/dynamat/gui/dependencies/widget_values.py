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
- :mod:`dynamat.gui.widgets.base.quantity_value_widget` — supplies
  :class:`QuantityValueWidget`, the compound widget recognised
  alongside the primitive Qt widget types.
- :mod:`dynamat.gui.core.form_field` — supplies :class:`FormField`,
  the widget+label pair :func:`set_field_visibility` toggles together.

Notes
-----
- :func:`set_field_visibility` is the one helper that needs the full
  :class:`FormField` (it toggles both the input widget *and* its
  label widget); every other helper takes the widget alone.  This is
  why the function takes ``field`` rather than ``widget``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QSpinBox,
    QWidget,
)

from ..widgets.base.bounds_quantity_value_widget import BoundsQuantityValueWidget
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
    ``UserRole`` data, or ``None`` if empty.  Other widget types
    return their native value.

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
    if isinstance(widget, BoundsQuantityValueWidget):
        return widget.getData()
    if isinstance(widget, QuantityValueWidget):
        return widget.getValue()
    if isinstance(widget, SpecimenIDWidget):
        return widget.getData()
    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    return None


def extract_widget_unit(widget: QWidget) -> str | None:
    """Return the currently-selected unit URI for QV widgets.

    Used by :class:`DependencyManager` to honour the user's runtime
    unit choice on a :class:`QuantityValueWidget` (e.g. switching
    diameter from ``unit:MilliM`` to ``unit:IN``) instead of the
    property's static ``dyn:hasUnit`` annotation when converting to
    SI.  Returns ``None`` for any other widget type or when the
    combo's stored data is empty — callers fall back to the property's
    static unit in both cases.
    """
    if isinstance(widget, QuantityValueWidget):
        unit = widget.getUnit()
        return unit or None
    return None


def set_widget_unit(widget: QWidget, unit_uri: str) -> None:
    """Set the unit combo on QV widgets; no-op for any other widget type.

    Cascades through :meth:`QuantityValueWidget.setUnit`, which works
    even when the combo has been disabled by
    :meth:`QuantityValueWidget.setReadOnly` — programmatic updates
    from the calculation engine continue to function on
    ``gui:isReadOnly`` measurement properties (e.g. cross-section
    auto-derived from diameter).
    """
    if isinstance(widget, QuantityValueWidget):
        widget.setUnit(unit_uri)


# ============================================================================
# WRITE
# ============================================================================

def set_widget_value(widget: QWidget, value: Any, *, logger: logging.Logger) -> None:
    """Set *value* on *widget* using the appropriate type-specific setter.

    For combo boxes the lookup tries ``findData`` (URI match) first
    and falls back to ``findText`` for non-URI values.  For
    multi-select list widgets, *value* may be a single URI or a list.
    Unknown widget types are silently ignored.

    Parameters
    ----------
    widget : QWidget
        Widget to write to.
    value : Any
        New value; coerced to the widget's native type at the
        type-specific branch (e.g. ``int(value)`` for ``QSpinBox``).
    logger : logging.Logger
        Logger used to warn when a combo box value cannot be matched
        by ``findData`` or ``findText``.  Required keyword argument —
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
        return
    if isinstance(widget, QDoubleSpinBox):
        widget.setValue(float(value))
        return
    if isinstance(widget, BoundsQuantityValueWidget):
        if isinstance(value, dict):
            widget.setData(value)
        return
    if isinstance(widget, QuantityValueWidget):
        if isinstance(value, dict):
            widget.setData(value)
        else:
            widget.setValue(float(value))
        return
    if isinstance(widget, SpecimenIDWidget):
        widget.set_specimen_id(str(value))
        return
    if isinstance(widget, QCheckBox):
        widget.setChecked(bool(value))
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
        widget.uncertainty_spinbox.setValue(uncertainty)


def reset_widget_to_default(widget: QWidget) -> None:
    """Reset *widget* to a sensible empty/zero state for its type.

    Used by population constraints when the trigger selection is
    cleared.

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
    elif isinstance(widget, QDoubleSpinBox):
        widget.setValue(0.0)
    elif isinstance(widget, BoundsQuantityValueWidget):
        widget.clear()
    elif isinstance(widget, QuantityValueWidget):
        widget.setValue(0.0)
    elif isinstance(widget, SpecimenIDWidget):
        widget.clear()
    elif isinstance(widget, QCheckBox):
        widget.setChecked(False)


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
    elif isinstance(widget, BoundsQuantityValueWidget):
        widget.lowerBoundChanged.connect(lambda *_: callback())
        widget.upperBoundChanged.connect(lambda *_: callback())
        widget.unitChanged.connect(lambda *_: callback())
    elif isinstance(widget, QuantityValueWidget):
        widget.valueChanged.connect(lambda *_: callback())
        widget.uncertaintyChanged.connect(lambda *_: callback())
        widget.unitChanged.connect(lambda *_: callback())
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
