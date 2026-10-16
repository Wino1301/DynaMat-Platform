"""
Value I/O between PyQt6 form widgets and the property-URI-keyed dicts the rest of the platform passes around.

Role
----
Thin adapter between the ontology-driven form layer and the instance
writer.  Provides centralised, type-safe extraction and population
logic so every call site — form save, dependency reveal, template
pre-fill, reload — sees the same rules for every widget type.  Key
behaviours:

- **Visibility-filtered extraction** — hidden fields (e.g. dependency-
  gated) are excluded from the payload by default so the writer only
  sees what the user actually filled in.  A field a form rule hid
  (:func:`is_rule_hidden`) stays out even of an ``ignore_visibility``
  read of a form not on screen, and is not a required field either.
- **One date coercion** — :func:`coerce_qdate`, shared with the
  dependency layer's populated-date write.
- **Placeholder filtering** — empty strings, ``"(Select...)"``-style
  combo-box defaults, and untouched spinbox minima are dropped so they
  do not become spurious triples.  A plain spinbox has no blank state,
  so a zero at its minimum is "not filled" only while nothing set it
  (:func:`is_value_set`): its ontology default, a loaded record, a
  form rule or the operator does, and a reset clears it.
- **Measurement-widget awareness** — round-trips the whole
  :meth:`MeasurementWidget.getData` dict of any measurement widget:
  ``{value, unit, unit_symbol, quantity_kind, pattern, uncertainty}``
  for a :class:`QuantityValueWidget`, ``{lower_bound, upper_bound,
  ...}`` for a :class:`BoundsQuantityValueWidget`, keeping the
  measurement pattern intact end-to-end.

Ontology Terms
--------------
None — this module operates on PyQt widgets and typed Python dicts.
URI-local-name derivation for combo-box matching is delegated to
:meth:`dynamat.ontology.core.NamespaceManager.extract_local_name`.

Related Modules
---------------
- :mod:`dynamat.gui.core.form_manager` — primary caller; wraps
  :class:`FormDataHandler` for every form operation.
- :mod:`dynamat.gui.parsers.rdf_core` — downstream consumer of the
  extracted payload; its ``add_value_to_graph`` dispatch handles every
  shape this module emits (scalars, lists, QV dicts, bounds dicts).
- :mod:`dynamat.gui.widgets.base.measurement_widget` — the
  ``MeasurementWidget`` base whose ``getData`` / ``setData`` /
  ``clear`` contract is honoured here for every measurement widget.
- :mod:`dynamat.gui.widgets.base.quantity_value_widget` — the
  ``QuantityValueWidget`` whose scalar ``setValue`` is the one
  point-only path (:meth:`FormDataHandler.set_widget_value`).
"""
from __future__ import annotations

import logging
from collections import Counter
from datetime import date, datetime
from typing import Any, Dict, List, Union

from PyQt6.QtWidgets import (
    QWidget, QLabel, QLineEdit, QTextEdit, QComboBox,
    QSpinBox, QDoubleSpinBox, QDateEdit, QCheckBox,
    QListWidget,
)
from PyQt6.QtCore import QDate, Qt

from ...ontology.core import NamespaceManager

logger = logging.getLogger(__name__)


# Combo-box / line-edit display values that represent "user hasn't
# chosen anything" rather than a real value.  Matched case-sensitively
# against the string form of the widget value after stripping.
_TEXT_PLACEHOLDERS: tuple[str, ...] = (
    "(Select...)",
    "(select...)",
    "Select...",
    "select...",
    "(None)",
    "(none)",
    "---",
    "N/A",
    "n/a",
    "",
)

# QLabel-specific placeholders emitted by the dependency / calculation
# engine when a derived value has not been computed yet.
_LABEL_PLACEHOLDERS: tuple[str, ...] = ("(auto-generated)", "-")


def is_rule_hidden(widget: QWidget) -> bool:
    """
    Return whether *widget* was explicitly hidden (by a form rule).

    The explicit hidden state, not on-screen visibility: ``isHidden()``
    together with Qt's ``WA_WState_ExplicitShowHide`` flag, i.e. some
    code called ``hide()`` / ``setVisible(False)`` on this widget
    itself.  :class:`DependencyManager` is the only form code that does
    that to a field widget, so this is "a rule hid the field".  Not
    ``isVisible()``, which is ``False`` for every widget of a form that
    is not on screen yet (an inactive tab, a wizard page not shown); and
    not bare ``isHidden()``, which is also ``True`` for a parentless
    widget that was simply never shown.

    Parameters
    ----------
    widget : QWidget
        A form field's input widget.

    Returns
    -------
    bool
        ``True`` when the widget was explicitly hidden.
    """
    return widget.isHidden() and widget.testAttribute(
        Qt.WidgetAttribute.WA_WState_ExplicitShowHide
    )


#: Qt dynamic property on a plain spinbox field: something gave it its value.
_VALUE_SET_PROPERTY = "dynamatValueSet"


def mark_value_set(widget: QWidget, is_set: bool = True) -> None:
    """
    Record whether a plain spinbox field holds a value someone set.

    A ``QSpinBox`` / ``QDoubleSpinBox`` cannot be blank, so the form
    layer reads a zero at the widget's minimum as "not filled"
    (:meth:`FormDataHandler._is_placeholder_value`).  That is right for
    an untouched field and wrong for a zero something set: the field's
    ``gui:hasDefaultValue`` (:class:`WidgetFactory`), a loaded record or
    a form rule (:meth:`FormDataHandler.set_widget_value`,
    :func:`dynamat.gui.dependencies.widget_values.set_widget_value`) or
    the operator (a value change while the widget has focus, connected
    by :func:`track_operator_edits`).  Each marks the widget; a reset
    (:meth:`FormDataHandler.reset_widget_value`,
    :func:`dynamat.gui.dependencies.widget_values.reset_widget_to_default`)
    unmarks it.

    Parameters
    ----------
    widget : QWidget
        A form field's input widget; anything but a plain spinbox is
        ignored.
    is_set : bool, optional
        ``False`` to clear the mark.
    """
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        widget.setProperty(_VALUE_SET_PROPERTY, bool(is_set))


def is_value_set(widget: QWidget) -> bool:
    """
    Return whether :func:`mark_value_set` marked *widget* as holding a set value.

    Parameters
    ----------
    widget : QWidget
        A form field's input widget.

    Returns
    -------
    bool
        ``True`` for a marked plain spinbox; ``False`` otherwise
        (including any widget the form factory did not build).
    """
    return widget.property(_VALUE_SET_PROPERTY) is True


def track_operator_edits(widget: QWidget) -> None:
    """
    Mark a plain spinbox as set when the operator changes its value.

    Connects ``valueChanged``: a change while the widget has keyboard
    focus (typing, the arrows, the wheel) is the operator's; a
    programmatic one (a restore, a rule, a reset) is not counted here,
    those paths mark or unmark the widget themselves.

    Parameters
    ----------
    widget : QWidget
        A plain spinbox; anything else is ignored.
    """
    if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
        widget.valueChanged.connect(
            lambda _value, w=widget: mark_value_set(w) if w.hasFocus() else None
        )


def coerce_qdate(value: Any) -> QDate | None:
    """
    Read a date value in any shape the platform passes around as a ``QDate``.

    The one date coercion of the form layer: :class:`FormDataHandler`
    loads records through it and
    :func:`dynamat.gui.dependencies.widget_values.set_widget_value`
    writes populated dates (a batch's ``dyn:hasManufacturedDate``)
    through it.

    Parameters
    ----------
    value : Any
        A :class:`QDate`, ``datetime.datetime``, ``datetime.date``, or
        an ISO ``"yyyy-MM-dd"`` (or ISO date-time) string.

    Returns
    -------
    QDate or None
        A valid date, or ``None`` for anything that is not one.
    """
    qdate: QDate | None = None
    if isinstance(value, QDate):
        qdate = value
    elif isinstance(value, datetime):
        qdate = QDate(value.year, value.month, value.day)
    elif isinstance(value, date):
        qdate = QDate(value.year, value.month, value.day)
    elif isinstance(value, str):
        qdate = QDate.fromString(value.strip(), "yyyy-MM-dd")
        if not qdate.isValid():
            qdate = QDate.fromString(value.strip(), Qt.DateFormat.ISODate)
    return qdate if qdate is not None and qdate.isValid() else None


class FormDataHandler:
    """
    Extract values from and populate values into ontology-driven PyQt6 forms.

    Centralises get/set logic for every widget type used by the form
    layer, so callers can stay ignorant of widget specifics.  Extraction
    honours widget visibility by default so dependency-hidden fields do
    not leak into saved payloads; population is best-effort and logs
    per-field outcomes.

    Attributes
    ----------
    value_extractors : dict[type[QWidget], Callable[[QWidget], Any]]
        Widget class → extractor-function lookup table.  Measurement
        widgets are handled outside this table via
        :meth:`_is_measurement_widget` / ``getData``.
    value_setters : dict[type[QWidget], Callable[[QWidget, Any], bool]]
        Widget class → setter-function lookup table.  :class:`QLabel`
        is intentionally included so the dependency engine can push
        computed strings into read-only display fields.

    Notes
    -----
    :class:`QLabel` appears in :attr:`value_setters` even though labels
    are user-read-only.  This is deliberate: calculation and dependency
    engines push derived values (sums, unit conversions) into label
    widgets programmatically.  Extraction from a QLabel filters the
    derived-placeholder strings in :data:`_LABEL_PLACEHOLDERS` so those
    placeholders never enter the saved payload.

    Examples
    --------
    ::

        handler = FormDataHandler()

        # Extract visible fields only
        payload = handler.extract_form_data(form_widget)

        # Populate programmatically (e.g. from a template)
        ok = handler.populate_form_data(form_widget, template_payload)

        # Generic per-widget I/O
        value = handler.get_widget_value(widget)
        handler.set_widget_value(widget, new_value)
    """

    def __init__(self):
        self.value_extractors = {
            QLabel: self._extract_label_value,
            QLineEdit: self._extract_line_edit_value,
            QTextEdit: self._extract_text_edit_value,
            QComboBox: self._extract_combo_box_value,
            QListWidget: self._extract_list_widget_value,
            QSpinBox: self._extract_spinbox_value,
            QDoubleSpinBox: self._extract_double_spinbox_value,
            QDateEdit: self._extract_date_edit_value,
            QCheckBox: self._extract_checkbox_value,
        }

        self.value_setters = {
            QLabel: self._set_label_value,
            QLineEdit: self._set_line_edit_value,
            QTextEdit: self._set_text_edit_value,
            QComboBox: self._set_combo_box_value,
            QListWidget: self._set_list_widget_value,
            QSpinBox: self._set_spinbox_value,
            QDoubleSpinBox: self._set_double_spinbox_value,
            QDateEdit: self._set_date_edit_value,
            QCheckBox: self._set_checkbox_value,
        }

    # ============================================================================
    # MAIN FORM DATA OPERATIONS
    # ============================================================================

    def extract_form_data(
        self, form_widget: QWidget, *, ignore_visibility: bool = False
    ) -> Dict[str, Any]:
        """
        Extract property-URI → value pairs from a form's filled-in fields.

        Parameters
        ----------
        form_widget : QWidget
            The form widget produced by
            :meth:`dynamat.gui.core.form_manager.FormManager.create_form`
            (or a ``build_form`` facade); read through its
            ``form_fields`` contract attribute
            (``dict[str, FormField]``).
        ignore_visibility : bool, optional
            When True, include values from fields that are not on
            screen: forms on an inactive :class:`QTabWidget` tab or a
            wizard page not shown yet, where Qt reports every hosted
            widget as not visible even though the user filled them in.
            A field the form rules hid (its widget explicitly hidden,
            :func:`is_rule_hidden`) is still left out: a hidden field is
            never saved.

        Returns
        -------
        dict[str, Any]
            Property-URI-keyed dict with one entry per non-empty,
            non-placeholder visible field.  Value types vary by widget:
            str, int, float, bool, list[str], or a QuantityValue dict.
            Empty (with an ``ERROR`` log) when *form_widget* is not a
            form widget, e.g. ``None`` or a bare placeholder label.

        Notes
        -----
        The visibility check walks the full parent chain — a widget is
        only emitted when it *and* every ancestor is visible.  This
        matches what the dependency manager shows to the user, so
        hidden fields never sneak into the saved TTL.  With
        *ignore_visibility* only the widget's own explicit hidden state
        counts (the state :class:`DependencyManager` sets; no other
        form code hides a field widget).
        """
        data: Dict[str, Any] = {}

        try:
            for property_uri, form_field in form_widget.form_fields.items():
                try:
                    widget = form_field.widget

                    if ignore_visibility:
                        if is_rule_hidden(widget):
                            logger.debug(f"Skipping {property_uri}: hidden by a form rule")
                            continue
                    elif not self._is_widget_visible(widget):
                        logger.debug(f"Skipping {property_uri}: widget not visible")
                        continue

                    value = self.get_widget_value(widget)

                    if value is not None and value != "" and not self._is_placeholder_value(value, widget):
                        data[property_uri] = value
                    else:
                        logger.debug(f"Skipping {property_uri}: placeholder/empty value")

                except Exception as e:
                    logger.error(f"Error extracting value for {property_uri}: {e}")

        except Exception as e:
            logger.error(f"Error extracting form data: {e}")

        mode = "all fields" if ignore_visibility else "visibility-filtered"
        logger.info(f"Extracted data for {len(data)} properties ({mode})")
        return data

    def populate_form_data(self, form_widget: QWidget, data: Dict[str, Any]) -> bool:
        """
        Push a payload dict back into the form's widgets.

        Parameters
        ----------
        form_widget : QWidget
            The form widget; read through its ``form_fields`` contract
            attribute.
        data : dict[str, Any]
            Property-URI → value payload, typically produced by
            :meth:`extract_form_data` on another form or loaded from a
            TTL file.

        Returns
        -------
        bool
            True when at least one field was populated successfully.
            Unknown keys log a warning and are skipped; per-field
            failures log but do not abort the rest of the population.
            False (with an ``ERROR`` log) when *form_widget* is not a
            form widget.

        Notes
        -----
        Return is *partial-success-truthy* — callers needing a strict
        "all-or-nothing" outcome should compare the log output or track
        population explicitly.  This matches the GUI's behaviour of
        rendering whatever fields successfully populated.
        """
        try:
            form_fields = form_widget.form_fields
            populated_count = 0

            for property_uri, value in data.items():
                if property_uri in form_fields:
                    try:
                        widget = form_fields[property_uri].widget
                        widget_type = type(widget).__name__
                        if self.set_widget_value(widget, value):
                            logger.debug(f"SUCCESS: Set {property_uri} = '{value}' (widget: {widget_type})")
                            populated_count += 1
                        else:
                            logger.warning(f"FAILED: Could not set {property_uri} = '{value}' (widget: {widget_type})")
                    except Exception as e:
                        logger.error(f"Error setting value for {property_uri}: {e}")
                else:
                    short_name = NamespaceManager.extract_local_name(property_uri)
                    logger.warning(f"Property {short_name} not found in form (full URI: {property_uri})")

            logger.info(f"Populated {populated_count}/{len(data)} fields successfully")
            return populated_count > 0

        except Exception as e:
            logger.error(f"Error populating form data: {e}")
            return False

    def validate_form_data(self, form_widget: QWidget) -> Dict[str, List[str]]:
        """
        Flag empty required fields so the UI can highlight them before save.

        Parameters
        ----------
        form_widget : QWidget
            The form widget to inspect.

        Returns
        -------
        dict[str, list[str]]
            Property-URI → list of error messages.  Empty when every
            required, non-hidden field has a value.  A sentinel
            ``"form"`` key is used when the check itself fails,
            including when *form_widget* is not a form widget (no
            ``form_fields``).

        Notes
        -----
        This is a *required-fields tripwire only* — despite the name,
        it does not implement any constraint logic beyond emptiness
        checks.  All real validation (types, ranges, patterns, cross-
        field rules, cardinality) is performed by the SHACL save gate,
        :func:`dynamat.gui.parsers.rdf_core.validate_graph`, against
        the serialised RDF graph, which is the single source of truth
        for validation rules.  Do not extend this method with per-
        property constraints — add the SHACL shape instead.

        A field the form rules hid (:func:`is_rule_hidden`) is skipped:
        it is never saved, so it cannot be required.  That is the
        widget's own explicit state, so a form that is not on screen
        yet is still checked.
        """
        errors: Dict[str, List[str]] = {}

        try:
            for property_uri, form_field in form_widget.form_fields.items():
                field_errors: List[str] = []

                try:
                    if form_field.required and not is_rule_hidden(form_field.widget):
                        value = self.get_widget_value(form_field.widget)
                        if value is None or value == "":
                            field_errors.append("This field is required")

                    if field_errors:
                        errors[property_uri] = field_errors

                except Exception as e:
                    field_errors.append(f"Validation error: {e}")
                    errors[property_uri] = field_errors

        except Exception as e:
            errors["form"] = [f"Form validation error: {e}"]

        return errors

    # ============================================================================
    # HELPER METHODS
    # ============================================================================

    def _is_widget_visible(self, widget: QWidget) -> bool:
        """Return True only when the widget and every ancestor is visible."""
        if not widget:
            return False

        if not widget.isVisible():
            return False

        parent = widget.parent()
        while parent:
            if not parent.isVisible():
                return False
            parent = parent.parent()

        return True

    def _is_placeholder_value(self, value: Any, widget: QWidget | None = None) -> bool:
        """
        Return True when *value* should be treated as "user did not fill this in".

        Parameters
        ----------
        value : Any
            The value returned by :meth:`get_widget_value`.
        widget : QWidget, optional
            The originating widget, used to disambiguate an intentional
            zero from an untouched spinbox at its minimum.

        Returns
        -------
        bool
            True for recognised placeholder strings
            (see :data:`_TEXT_PLACEHOLDERS`) and for zero numeric
            values emitted by a spinbox that is still at its minimum
            and that nothing set (:func:`is_value_set`).  A zero off the
            minimum (a field whose ``dyn:hasMinValue`` is negative), or
            one its ontology default, a loaded record, a form rule or
            the operator set, returns False.

        Notes
        -----
        The numeric heuristic requires the widget context to avoid
        discarding legitimate zeros.  Without a widget, zero is
        conservatively treated as a placeholder for backward
        compatibility with earlier callers.  Measurement widgets keep
        the minimum-only rule (a zero measurement is "not filled", as
        in the headless form model).

        Until 2026-10-16 every zero at a plain spinbox's minimum was
        dropped, so no form wrote one: the SHPB wizard omitted the
        zero-default ``dyn:hasRampMatchWeight`` /
        ``dyn:hasInitialLinearityWeight`` / ``dyn:hasSegmentSignTolerance``,
        an operator's 0 for ``dyn:hasFBCWeight`` became the legacy 0.35,
        and re-saving a record dropped its stored zeros.
        """
        if isinstance(value, str):
            return value.strip() in _TEXT_PLACEHOLDERS

        if isinstance(value, dict) and 'value' in value:
            numeric_val = value['value']
            if numeric_val == 0 or numeric_val == 0.0:
                if widget and hasattr(widget, 'value_spinbox'):
                    spinbox = widget.value_spinbox
                    return spinbox.value() == spinbox.minimum()
                return True
            return False

        if isinstance(value, (int, float)):
            if value == 0 or value == 0.0:
                if widget and isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                    return widget.value() == widget.minimum() and not is_value_set(widget)
                return True
            return False

        return False

    # ============================================================================
    # WIDGET VALUE OPERATIONS
    # ============================================================================

    def get_widget_value(self, widget: QWidget) -> Any:
        """
        Return the current value of *widget*, whatever its type.

        Parameters
        ----------
        widget : QWidget
            Any widget produced by :class:`WidgetFactory`, including
            measurement widgets (:class:`MeasurementWidget`) and
            compound widgets (QWidget hosts with a layout of
            sub-widgets).

        Returns
        -------
        Any
            Native Python type for scalar widgets; the
            :meth:`MeasurementWidget.getData` dict for a measurement
            widget; ``None`` when extraction fails or the widget type
            is unknown.
        """
        try:
            if self._is_measurement_widget(widget):
                # Must precede the compound-widget fallback below: a
                # measurement widget has a layout, so the fallback would
                # recurse into its first sub-widget (the value or lower
                # spinbox) and drop the unit, uncertainty and upper bound.
                return widget.getData()

            if self._is_specimen_id_widget(widget):
                return widget.getData()

            widget_type = type(widget)
            if widget_type in self.value_extractors:
                return self.value_extractors[widget_type](widget)

            if hasattr(widget, 'layout') and widget.layout():
                return self._extract_compound_widget_value(widget)

            logger.warning(f"No value extractor for widget type: {widget_type}")
            return None

        except Exception as e:
            logger.error(f"Error extracting value from {type(widget)}: {e}")
            return None

    def set_widget_value(self, widget: QWidget, value: Any) -> bool:
        """
        Set *widget*'s value, regardless of its type.

        Parameters
        ----------
        widget : QWidget
            Target widget.
        value : Any
            Value to apply.  ``None`` short-circuits to a ``False``
            return so clear-form / reset flows need not special-case
            per-widget semantics.  A :class:`QuantityValueWidget`
            accepts a QV dict or a scalar; any other
            :class:`MeasurementWidget` accepts only a dict.

        Returns
        -------
        bool
            True when the widget accepted the value; False when the
            value could not be interpreted (e.g. non-numeric string
            into a spinbox) or the widget type is unknown.
        """
        try:
            if value is None:
                return False

            if self._is_quantity_value_widget(widget):
                # Point-only: accepts a bare scalar as well as a QV dict.
                return self._set_quantity_value_widget_value(widget, value)

            if self._is_measurement_widget(widget):
                # Any other member (the bounds corridor) takes only a
                # dict of its getData() shape.
                if isinstance(value, dict):
                    widget.setData(value)
                    return True
                return False

            if self._is_specimen_id_widget(widget):
                widget.set_specimen_id(str(value))
                return True

            widget_type = type(widget)
            if widget_type in self.value_setters:
                return self.value_setters[widget_type](widget, value)

            if hasattr(widget, 'layout') and widget.layout():
                return self._set_compound_widget_value(widget, value)

            logger.warning(f"No value setter for widget type: {widget_type}")
            return False

        except Exception as e:
            logger.error(f"Error setting value for {type(widget)}: {e}")
            return False

    # ============================================================================
    # VALUE EXTRACTORS
    # ============================================================================

    def _extract_label_value(self, widget: QLabel) -> str | None:
        """Return the label text, or None when the text is a derived placeholder."""
        text = widget.text().strip()
        if text and text not in _LABEL_PLACEHOLDERS:
            return text
        return None

    def _extract_line_edit_value(self, widget: QLineEdit) -> str:
        """Return stripped line-edit text."""
        return widget.text().strip()

    def _extract_text_edit_value(self, widget: QTextEdit) -> str:
        """Return stripped plain-text of the text-edit."""
        return widget.toPlainText().strip()

    def _extract_combo_box_value(self, widget: QComboBox) -> Any:
        """Return the combo's userData (URI), falling back to the display text."""
        data = widget.currentData()
        if data is not None and data != "":
            return data
        return widget.currentText()

    def _extract_list_widget_value(self, widget: QListWidget) -> Union[List[str], str, None]:
        """
        Return the list-widget's selection.

        Returns
        -------
        str or list[str] or None
            ``None`` when nothing is selected, a single ``str`` when
            exactly one item is selected, or a ``list[str]`` for
            multi-selection.  This inconsistency is intentional —
            downstream writers (``rdf_core.add_value_to_graph``) and
            the dependency manager already branch on ``isinstance(v, list)``
            and treat the scalar path as a 1-item case.
        """
        selected_items = widget.selectedItems()
        if not selected_items:
            return None

        values: List[str] = []
        for item in selected_items:
            data = item.data(Qt.ItemDataRole.UserRole)
            if data is not None and data != "":
                values.append(data)
            else:
                values.append(item.text())

        if len(values) == 1:
            return values[0]
        return values

    def _extract_spinbox_value(self, widget: QSpinBox) -> int:
        """Return the spinbox integer value."""
        return widget.value()

    def _extract_double_spinbox_value(self, widget: QDoubleSpinBox) -> float:
        """Return the double-spinbox float value."""
        return widget.value()

    def _extract_date_edit_value(self, widget: QDateEdit) -> str:
        """Return the date as an ISO-8601 ``yyyy-MM-dd`` string."""
        return widget.date().toString("yyyy-MM-dd")

    def _extract_checkbox_value(self, widget: QCheckBox) -> bool:
        """Return the checkbox checked state."""
        return widget.isChecked()

    def _extract_compound_widget_value(self, widget: QWidget) -> Any:
        """Recurse into the first laid-out sub-widget and extract its value."""
        layout = widget.layout()
        if layout and layout.count() > 0:
            first_item = layout.itemAt(0)
            if first_item and first_item.widget():
                return self.get_widget_value(first_item.widget())
        return None

    # ============================================================================
    # VALUE SETTERS
    # ============================================================================

    def _set_label_value(self, widget: QLabel, value: Any) -> bool:
        """Write *value* (stringified) into the label — used by the dependency/calc engine."""
        widget.setText(str(value))
        return True

    def _set_line_edit_value(self, widget: QLineEdit, value: Any) -> bool:
        """Write *value* (stringified) into the line-edit."""
        widget.setText(str(value))
        return True

    def _set_text_edit_value(self, widget: QTextEdit, value: Any) -> bool:
        """Write *value* (stringified) into the text-edit."""
        widget.setPlainText(str(value))
        return True

    def _set_combo_box_value(self, widget: QComboBox, value: Any) -> bool:
        """
        Select the combo-box entry matching *value*.

        Parameters
        ----------
        widget : QComboBox
            Target combo box.
        value : Any
            URI (``http://…#X`` / ``dyn:X``), display text, or plain
            string to match.

        Returns
        -------
        bool
            True when a match was found and selected; False when no
            entry matched and the combo is not editable.

        Notes
        -----
        Matching strategy (first match wins):

        1. Exact item-data match (fast path for identical URIs).
        2. Local-name match on item data via
           :meth:`NamespaceManager.extract_local_name` — handles
           ``dyn:X`` vs ``https://…#X`` round-tripping.
        3. Exact display-text match (case-sensitive).
        4. Case-insensitive display-text match — covers legacy TTL
           files that store plain strings like ``"tensile"`` vs label
           ``"Tensile"``.
        5. Case-insensitive local-name vs display-text.
        6. Editable-combo fallback — set as free text.
        """
        str_value = str(value)

        # 1. Exact item-data match
        for i in range(widget.count()):
            if widget.itemData(i) == value:
                widget.setCurrentIndex(i)
                return True

        # 2. Local-name match on item data
        value_local = NamespaceManager.extract_local_name(str_value)
        for i in range(widget.count()):
            item_data = widget.itemData(i)
            if item_data:
                if NamespaceManager.extract_local_name(str(item_data)) == value_local:
                    widget.setCurrentIndex(i)
                    return True

        # 3. Exact display-text match
        index = widget.findText(str_value)
        if index >= 0:
            widget.setCurrentIndex(index)
            return True

        # 4. Case-insensitive display-text match
        lower_value = str_value.lower()
        for i in range(widget.count()):
            if widget.itemText(i).lower() == lower_value:
                widget.setCurrentIndex(i)
                return True

        # 5. Case-insensitive local-name vs display-text
        lower_local = value_local.lower()
        if lower_local != lower_value:
            for i in range(widget.count()):
                if widget.itemText(i).lower() == lower_local:
                    widget.setCurrentIndex(i)
                    return True

        # 6. Editable-combo fallback
        if widget.isEditable():
            widget.setCurrentText(str_value)
            return True

        return False

    #: Qt ItemDataRole sentinel marking a QListWidgetItem injected by
    #: the load-time fallback in :meth:`_set_list_widget_value`.  Items
    #: carrying this flag are removed (not just deselected) on form
    #: reset / clear so specimens loaded from sibling TTLs don't leak
    #: their links onto the next specimen.
    _INJECTED_ITEM_ROLE = Qt.ItemDataRole.UserRole + 1

    def _set_list_widget_value(self, widget: QListWidget, value: Any) -> bool:
        """
        Select items in a multi-select list by value.

        Accepts a single item or a list of items.  Each target is
        matched against item userData first, then display text.

        Unknown URIs (values whose object lives in a sibling TTL
        rather than the catalog individuals graph — e.g.
        ``dyn:hasSHPBCompressionTest`` test instances or
        ``dyn:hasModel`` FEA model bundles) are injected as new list
        items so they still render.  Without this fallback the load
        path silently drops the value because the widget was
        populated against an empty class catalog.  Injected items are
        tagged with :attr:`_INJECTED_ITEM_ROLE` so :meth:`reset_widget_value`
        can remove them (catalog items survive the reset; injected
        ones don't).
        """
        from PyQt6.QtWidgets import QListWidgetItem

        widget.clearSelection()

        if not isinstance(value, list):
            values = [value] if value else []
        else:
            values = value

        if not values:
            return False

        success = False
        for val in values:
            val_str = str(val)
            matched = False
            for i in range(widget.count()):
                item = widget.item(i)
                item_data = item.data(Qt.ItemDataRole.UserRole)
                if item_data == val or str(item_data) == val_str or item.text() == val_str:
                    item.setSelected(True)
                    matched = True
                    success = True
                    break
            if not matched and val_str:
                label = val_str.rsplit('#', 1)[-1].rsplit('/', 1)[-1] or val_str
                new_item = QListWidgetItem(label)
                new_item.setData(Qt.ItemDataRole.UserRole, val_str)
                new_item.setData(self._INJECTED_ITEM_ROLE, True)
                # Qt requires the item be parented to the widget before
                # selection takes effect — calling setSelected before
                # addItem silently no-ops.
                widget.addItem(new_item)
                new_item.setSelected(True)
                success = True

        return success

    def _set_spinbox_value(self, widget: QSpinBox, value: Any) -> bool:
        """Coerce *value* to int, set and mark set (:func:`mark_value_set`); False on coercion failure."""
        try:
            widget.setValue(int(value))
        except (ValueError, TypeError):
            return False
        mark_value_set(widget)
        return True

    def _set_double_spinbox_value(self, widget: QDoubleSpinBox, value: Any) -> bool:
        """Coerce *value* to float, set and mark set (:func:`mark_value_set`); False on coercion failure."""
        try:
            widget.setValue(float(value))
        except (ValueError, TypeError):
            return False
        mark_value_set(widget)
        return True

    def _set_date_edit_value(self, widget: QDateEdit, value: Any) -> bool:
        """Apply *value* to *widget* — accepts ISO string, ``datetime.date``,
        ``datetime.datetime``, or :class:`QDate` (see :func:`coerce_qdate`).

        ``mechanical.shpb.io.ttl_loader._python_value`` returns ``datetime.date`` /
        ``datetime`` objects (from ``Literal.toPython()`` on xsd:date /
        xsd:dateTime literals); the previous string-only branch silently
        dropped those payloads, leaving the widget at today's default and
        any user edits to the loaded test came on top of an unintentional
        baseline. Multi-shape support keeps the loader-extract roundtrip
        symmetric across persistence boundaries.
        """
        qdate = coerce_qdate(value)
        if qdate is None:
            return False
        widget.setDate(qdate)
        return True

    def _set_checkbox_value(self, widget: QCheckBox, value: Any) -> bool:
        """Coerce *value* (bool, str like 'true'/'1'/'yes'/'on', or numeric) to checked state."""
        try:
            if isinstance(value, bool):
                widget.setChecked(value)
            elif isinstance(value, str):
                widget.setChecked(value.lower() in ('true', '1', 'yes', 'on'))
            elif isinstance(value, (int, float)):
                widget.setChecked(bool(value))
            else:
                widget.setChecked(bool(value))
            return True
        except Exception:
            return False

    def _set_quantity_value_widget_value(self, widget: QWidget, value: Any) -> bool:
        """
        Route a QV value into a QuantityValueWidget.

        Parameters
        ----------
        widget : QWidget
            The QuantityValueWidget instance.
        value : dict or float-like
            A QV dict (handed to ``widget.setData``) or a scalar
            (handed to ``widget.setValue``).  Empty strings and
            ``None`` short-circuit to False so the widget is not
            reset to an invalid state.
        """
        try:
            if isinstance(value, dict):
                if 'value' in value:
                    val = value['value']
                    if val is None or val == '':
                        return False
                widget.setData(value)
                return True
            else:
                if value is None or value == '':
                    return False
                widget.setValue(float(value))
                return True
        except Exception as e:
            logger.error(f"Error setting unit value widget: {e}")
            return False

    def _set_compound_widget_value(self, widget: QWidget, value: Any) -> bool:
        """Recurse into the first laid-out sub-widget and set its value."""
        layout = widget.layout()
        if layout and layout.count() > 0:
            first_item = layout.itemAt(0)
            if first_item and first_item.widget():
                return self.set_widget_value(first_item.widget(), value)
        return False

    # ============================================================================
    # WIDGET RESET
    # ============================================================================

    def reset_widget_value(self, widget: QWidget) -> bool:
        """
        Reset *widget* to its default / empty state.

        Parameters
        ----------
        widget : QWidget
            The widget to reset.  Handles every widget type the factory
            produces, including every :class:`MeasurementWidget`.

        Returns
        -------
        bool
            True when the reset was applied (including the no-op case
            of a QListWidget with no selection).  False when the widget
            type is unknown.

        Notes
        -----
        Per-widget semantics:

        - :class:`QLabel`, :class:`QLineEdit`, :class:`QTextEdit` —
          empty text.
        - :class:`QSpinBox`, :class:`QDoubleSpinBox` — numeric value
          reset to the widget's ``minimum()`` (respects any
          ontology-driven lower bound), and the set mark cleared
          (:func:`mark_value_set`), so the field reads as not filled.
        - :class:`QComboBox` — index 0 when the combo has any items
          (first entry is typically the ``"(Select...)"`` placeholder
          for non-required object combos).
        - :class:`QListWidget` — selection cleared.
        - :class:`QCheckBox` — unchecked.
        - :class:`QDateEdit` — today's date.
        - :class:`MeasurementWidget` — delegates to its ``clear``
          (point value: zeros value + uncertainty, unit combo to index
          0; bounds corridor: the ``0 <= 1`` default corridor, unit
          combo to index 0).

        Unlike ``set_widget_value(widget, "")``, which silently fails
        for spinboxes / checkboxes / dates, this method restores the
        widget to a clean submit-nothing state so form clears and
        resets leave no stale data behind.
        """
        try:
            if self._is_measurement_widget(widget):
                widget.clear()
                return True

            if self._is_specimen_id_widget(widget):
                widget.clear()
                return True

            if isinstance(widget, (QLineEdit, QLabel)):
                widget.setText("")
                return True
            if isinstance(widget, QTextEdit):
                widget.setPlainText("")
                return True
            if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                widget.setValue(widget.minimum())
                mark_value_set(widget, False)
                return True
            if isinstance(widget, QComboBox):
                if widget.count() > 0:
                    widget.setCurrentIndex(0)
                return True
            if isinstance(widget, QListWidget):
                # Remove items injected by the load-time fallback in
                # _set_list_widget_value (test / model URIs whose objects
                # live in sibling TTLs rather than the catalog).  Iterate
                # back-to-front so takeItem(row) doesn't shift indices
                # under us.  Catalog items survive the reset.
                for row in range(widget.count() - 1, -1, -1):
                    item = widget.item(row)
                    if item.data(self._INJECTED_ITEM_ROLE):
                        widget.takeItem(row)
                widget.clearSelection()
                return True
            if isinstance(widget, QCheckBox):
                widget.setChecked(False)
                return True
            if isinstance(widget, QDateEdit):
                widget.setDate(QDate.currentDate())
                return True

            logger.warning(f"No reset handler for widget type: {type(widget).__name__}")
            return False

        except Exception as e:
            logger.error(f"Error resetting {type(widget).__name__}: {e}")
            return False

    # ============================================================================
    # HELPER METHODS
    # ============================================================================

    def _is_quantity_value_widget(self, widget: QWidget) -> bool:
        """
        Return True when *widget* is a :class:`QuantityValueWidget`.

        Point-only probe: used where the point value is handled
        differently from the rest of the measurement family (the scalar
        write in :meth:`set_widget_value`).  Use
        :meth:`_is_measurement_widget` for anything the whole family
        shares.

        Notes
        -----
        The import is deferred to method-call time to avoid a top-level
        circular import — ``gui.core`` is a dependency of
        ``gui.widgets.base``.  By the time this method runs (form data
        extraction), both packages are fully loaded.
        """
        from ..widgets.base.quantity_value_widget import QuantityValueWidget
        return isinstance(widget, QuantityValueWidget)

    def _is_measurement_widget(self, widget: QWidget) -> bool:
        """
        Return True when *widget* is any :class:`MeasurementWidget`.

        Covers the point value, the provenanced point value and the
        bounds corridor.  Routes extraction and reset through the shared
        ``getData`` / ``clear`` surface, and a dict write through
        ``setData``, rather than the compound-widget fallback that
        would read only the first child spinbox.  Deferred import for
        the same circular-import reason as
        :meth:`_is_quantity_value_widget`.
        """
        from ..widgets.base.measurement_widget import MeasurementWidget
        return isinstance(widget, MeasurementWidget)

    def _is_specimen_id_widget(self, widget: QWidget) -> bool:
        """
        Return True when *widget* is a :class:`SpecimenIDWidget`.

        Routes extraction/setting to ``getData`` / ``set_specimen_id`` so
        the composed ``DYNML-{code}-{NNNN}`` value is read whole — without
        this the compound-widget fallback would read only the prefix
        label (``DYNML-{code}-``) and drop the sequence. Deferred import
        for the same circular-import reason as
        :meth:`_is_quantity_value_widget`.
        """
        from ..widgets.base.specimen_id_widget import SpecimenIDWidget
        return isinstance(widget, SpecimenIDWidget)

    def get_form_summary(self, form_widget: QWidget) -> Dict[str, Any]:
        """
        Build a diagnostic summary of a form's fields for logging.

        Parameters
        ----------
        form_widget : QWidget
            The form to inspect.

        Returns
        -------
        dict[str, Any]
            Keys: ``total_fields``, ``filled_fields``, ``empty_fields``,
            ``error_fields`` (per-field extraction errors),
            ``field_types`` (widget-class-name → count).  An
            ``"error"`` key is added if the summary itself failed,
            including when *form_widget* is not a form widget.
        """
        summary: Dict[str, Any] = {
            'total_fields': 0,
            'filled_fields': 0,
            'empty_fields': 0,
            'error_fields': 0,
            'field_types': {},
        }

        try:
            form_fields = form_widget.form_fields
            summary['total_fields'] = len(form_fields)
            summary['field_types'] = dict(
                Counter(type(form_field.widget).__name__ for form_field in form_fields.values())
            )

            for form_field in form_fields.values():
                try:
                    value = self.get_widget_value(form_field.widget)
                    if value is not None and value != "":
                        summary['filled_fields'] += 1
                    else:
                        summary['empty_fields'] += 1
                except Exception:
                    summary['error_fields'] += 1

        except Exception as e:
            summary['error'] = str(e)

        return summary
