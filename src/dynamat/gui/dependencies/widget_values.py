"""
DynaMat Platform - Widget Value Helpers

Free functions for reading from, writing to, resetting, and connecting
signals on the form widgets that :class:`DependencyManager` orchestrates.
Extracted from :mod:`dependency_manager` (commit pair preceding this one)
because every widget-type dispatch lived in that single file in four
shapes (extract / set / reset / signal-connect) — repetition that
crossed clean abstraction boundaries.

Each function takes a ``QWidget`` directly; the caller is responsible
for resolving form-field URIs to widgets via the form's ``form_fields``
mapping.  Operating on widgets (not :class:`FormField` objects) keeps
these helpers reusable beyond DependencyManager.

Notes
-----
- ``set_field_visibility(field, visible)`` is the one helper that needs
  the full :class:`FormField` (it toggles both the input widget *and*
  its label widget); every other helper takes the widget alone.
- The compound :class:`QuantityValueWidget` is imported at module load
  time inside a try/except.  If the import fails (test stubs missing
  the widgets package), the helpers still work for primitive widgets
  and silently skip the QV branch.
"""

from typing import Any, Callable, Optional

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

# Compound widget — module-level optional import keeps the isinstance
# checks below uniform without re-importing inside every function.
try:
    from ..widgets.base.quantity_value_widget import QuantityValueWidget
except ImportError:
    QuantityValueWidget = None  # type: ignore[assignment]


# ============================================================================
# READ
# ============================================================================

def extract_widget_value(widget: QWidget) -> Any:
    """Return the current value of *widget*.

    For ``QComboBox`` returns the URI from ``currentData()`` if non-empty,
    otherwise the visible text (so constraints can match against
    placeholders like "(Select...)").  For ``QListWidget`` returns the
    list of URIs from selected items' ``UserRole`` data, or ``None`` if
    empty.  Other widget types return their native value.  Unknown
    widget types return ``None``.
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
    if QuantityValueWidget is not None and isinstance(widget, QuantityValueWidget):
        return widget.getValue()
    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    return None


# ============================================================================
# WRITE
# ============================================================================

def set_widget_value(widget: QWidget, value: Any, *, logger=None) -> None:
    """Set *value* on *widget* using the appropriate type-specific setter.

    For combo boxes the lookup tries ``findData`` (URI match) first and
    falls back to ``findText`` for non-URI values.  For multi-select
    list widgets, *value* may be a single URI or a list.  Unknown
    widget types are silently ignored.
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
    if QuantityValueWidget is not None and isinstance(widget, QuantityValueWidget):
        if isinstance(value, dict):
            widget.setData(value)
        else:
            widget.setValue(float(value))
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
        elif logger is not None:
            logger.warning(f"Could not find combo item for value: {value_str}")
        return
    if isinstance(widget, QListWidget):
        widget.clearSelection()
        if value is None:
            return
        value_list = value if isinstance(value, list) else [value]
        value_strs = [str(v) for v in value_list]
        for i in range(widget.count()):
            item = widget.item(i)
            item_uri = item.data(Qt.ItemDataRole.UserRole)
            if item_uri and str(item_uri) in value_strs:
                item.setSelected(True)


def set_widget_uncertainty(widget: QWidget, uncertainty: float) -> None:
    """Set the uncertainty value on a :class:`QuantityValueWidget`.

    No-op for any other widget type — uncertainty is a measurement-pattern
    concern that does not generalise to primitive widgets.
    """
    if QuantityValueWidget is not None and isinstance(widget, QuantityValueWidget):
        widget.uncertainty_spinbox.setValue(uncertainty)


def reset_widget_to_default(widget: QWidget) -> None:
    """Reset *widget* to a sensible empty/zero state for its type.

    Used by population constraints when the trigger selection is cleared.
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
    elif QuantityValueWidget is not None and isinstance(widget, QuantityValueWidget):
        widget.setValue(0.0)
    elif isinstance(widget, QCheckBox):
        widget.setChecked(False)


# ============================================================================
# VISIBILITY / ENABLED
# ============================================================================

def set_field_visibility(field, visible: bool) -> None:
    """Toggle visibility of a :class:`FormField`'s widget *and* label."""
    field.widget.setVisible(visible)
    if field.label_widget is not None:
        field.label_widget.setVisible(visible)


def set_widget_enabled(widget: QWidget, enabled: bool) -> None:
    """Enable or disable a widget."""
    widget.setEnabled(enabled)


# ============================================================================
# SIGNAL CONNECTION
# ============================================================================

def connect_trigger_signal(widget: QWidget, callback: Callable[[], None]) -> Optional[str]:
    """Connect *callback* to whichever change-signal *widget* exposes.

    Each widget type has its own "value changed" notification:
    ``QComboBox.currentTextChanged``, ``QSpinBox.valueChanged``, etc.
    For :class:`QuantityValueWidget` both ``valueChanged`` and
    ``uncertaintyChanged`` are connected so uncertainty propagation
    re-fires when the user adjusts the uncertainty alone.

    Returns
    -------
    str or None
        The widget's class name when a connection was made, else None
        (allows the caller to log "connected on FooWidget" without
        re-deriving the type).
    """
    if isinstance(widget, QComboBox):
        widget.currentTextChanged.connect(lambda *_: callback())
    elif isinstance(widget, (QDoubleSpinBox, QSpinBox)):
        widget.valueChanged.connect(lambda *_: callback())
    elif QuantityValueWidget is not None and isinstance(widget, QuantityValueWidget):
        widget.valueChanged.connect(lambda *_: callback())
        widget.uncertaintyChanged.connect(lambda *_: callback())
    elif isinstance(widget, QLineEdit):
        widget.textChanged.connect(lambda *_: callback())
    elif isinstance(widget, QCheckBox):
        widget.toggled.connect(lambda *_: callback())
    elif isinstance(widget, QListWidget):
        widget.itemSelectionChanged.connect(lambda *_: callback())
    else:
        return None
    return type(widget).__name__
