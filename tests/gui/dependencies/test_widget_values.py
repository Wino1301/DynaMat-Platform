"""Unit tests for dynamat.gui.dependencies.widget_values.

Seven free functions that the DependencyManager uses to read / write /
reset / connect Qt widgets. Tests use ``qtbot`` for Qt lifecycle.

Validates that:
- ``extract_widget_value`` returns the right native value per widget
  type, including the placeholder-text fallback for QComboBox and the
  None-on-empty contract for QListWidget.
- ``set_widget_value`` writes per-type using ``findData → findText``
  combo lookup with a warning logger on miss; QListWidget accepts both
  single value and list inputs.
- ``set_widget_uncertainty`` only touches QuantityValueWidget; no-op
  on every other type.
- ``set_widget_source`` sets and clears a QuantityValueWidget's
  ``dc:source`` slot (seen in ``getData``) and is a no-op on a
  primitive and on the bounds corridor.
- ``set_widget_value`` writes a date (ISO string, ``date`` or
  ``datetime``) into a ``QDateEdit``; ``reset_widget_to_default``
  returns each supported widget to its empty/zero state (a date to
  today, its construction default).
- A rule's spinbox write marks the widget as set (a zero is then
  saved) and ``reset_widget_to_default`` clears the mark (audit D2).
- ``set_field_visibility`` toggles widget + label together.
- ``set_widget_enabled`` toggles the disabled flag.
- ``connect_trigger_signal`` wires the right change-signal per widget
  type and returns True on success; False when no signal is known.
- A ``BoundsQuantityValueWidget`` corridor goes through every helper as
  a ``MeasurementWidget``: value read / write round-trips the bounds
  dict, a scalar write is refused with a warning, reset restores the
  ``0 <= 1`` default, ``extract_widget_unit`` / ``set_widget_unit``
  honour the corridor's unit (also while read-only), uncertainty is a
  no-op, and the trigger fires exactly once per lower / upper / unit
  change.
- The point-value trigger ignores provenance edits on
  ``ProvenancedQuantityValueWidget`` (the reason it does not use the
  family's ``dataChanged``).
"""

import logging
from datetime import date, datetime

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QSpinBox, QWidget,
)

from dynamat.gui.dependencies.widget_values import (
    connect_trigger_signal,
    extract_widget_unit,
    extract_widget_value,
    reset_widget_to_default,
    set_field_visibility,
    set_widget_enabled,
    set_widget_source,
    set_widget_uncertainty,
    set_widget_unit,
    set_widget_value,
)
from dynamat.gui.core.form_field import FormField
from dynamat.ontology import PropertyMetadata


# ============================================================================
# Builder
# ============================================================================

def _stub_metadata(name: str = "hasFoo") -> PropertyMetadata:
    return PropertyMetadata(
        uri=f"dyn:{name}", name=name, display_name=name,
        form_group="G", display_order=1,
        data_type="string", is_functional=True, is_required=False,
        valid_values=[], default_unit=None,
        range_class=None, domain_class="dyn:Specimen",
        description="",
    )


# ============================================================================
# extract_widget_value
# ============================================================================

class TestExtractWidgetValue:

    def test_qlineedit_returns_text(self, qtbot):
        w = QLineEdit("hello")
        qtbot.addWidget(w)
        assert extract_widget_value(w) == "hello"

    def test_qspinbox_returns_int(self, qtbot):
        w = QSpinBox()
        w.setValue(42)
        qtbot.addWidget(w)
        assert extract_widget_value(w) == 42

    def test_qdoublespinbox_returns_float(self, qtbot):
        w = QDoubleSpinBox()
        w.setRange(-100.0, 100.0)
        w.setValue(3.14)
        qtbot.addWidget(w)
        assert extract_widget_value(w) == pytest.approx(3.14)

    def test_qcheckbox_returns_bool(self, qtbot):
        w = QCheckBox()
        w.setChecked(True)
        qtbot.addWidget(w)
        assert extract_widget_value(w) is True

    def test_qcombobox_returns_userdata_uri(self, qtbot):
        """When currentData() looks like a URI (contains # or /), it's
        returned as a string for constraint matching."""
        w = QComboBox()
        w.addItem("Alu", userData="https://dynamat.utep.edu/ontology#Al6061")
        qtbot.addWidget(w)
        result = extract_widget_value(w)
        assert result == "https://dynamat.utep.edu/ontology#Al6061"

    def test_qcombobox_empty_data_returns_text_placeholder(self, qtbot):
        """When userData is the empty string (placeholder option like
        "(Select...)"), the visible text is returned so constraints can
        match against the placeholder."""
        w = QComboBox()
        w.addItem("(Select...)", userData="")
        qtbot.addWidget(w)
        assert extract_widget_value(w) == "(Select...)"

    def test_qcombobox_no_userdata_returns_text(self, qtbot):
        w = QComboBox()
        w.addItem("plain", userData=None)
        qtbot.addWidget(w)
        assert extract_widget_value(w) == "plain"

    def test_qlistwidget_empty_returns_none(self, qtbot):
        w = QListWidget()
        w.addItem(QListWidgetItem("A"))
        qtbot.addWidget(w)
        assert extract_widget_value(w) is None

    def test_qlistwidget_selection_returns_uri_list(self, qtbot):
        w = QListWidget()
        item = QListWidgetItem("Tag")
        item.setData(Qt.ItemDataRole.UserRole, "dyn:Tag1")
        w.addItem(item)
        item.setSelected(True)
        qtbot.addWidget(w)
        result = extract_widget_value(w)
        assert result == ["dyn:Tag1"]

    def test_unknown_widget_returns_none(self, qtbot):
        w = QWidget()
        qtbot.addWidget(w)
        assert extract_widget_value(w) is None


# ============================================================================
# set_widget_value
# ============================================================================

class TestSetWidgetValue:

    @pytest.fixture
    def logger(self):
        return logging.getLogger("test_widget_values")

    def test_set_qlineedit(self, qtbot, logger):
        w = QLineEdit()
        qtbot.addWidget(w)
        set_widget_value(w, "foo", logger=logger)
        assert w.text() == "foo"

    def test_set_qlabel(self, qtbot, logger):
        w = QLabel()
        qtbot.addWidget(w)
        set_widget_value(w, "computed", logger=logger)
        assert w.text() == "computed"

    def test_set_qspinbox_coerces_to_int(self, qtbot, logger):
        w = QSpinBox()
        w.setRange(-100, 100)
        qtbot.addWidget(w)
        set_widget_value(w, "42", logger=logger)
        assert w.value() == 42

    def test_set_qdoublespinbox_coerces_to_float(self, qtbot, logger):
        w = QDoubleSpinBox()
        w.setRange(-100.0, 100.0)
        qtbot.addWidget(w)
        set_widget_value(w, "3.14", logger=logger)
        assert w.value() == pytest.approx(3.14)

    def test_set_qcheckbox_coerces_to_bool(self, qtbot, logger):
        w = QCheckBox()
        qtbot.addWidget(w)
        set_widget_value(w, 1, logger=logger)
        assert w.isChecked() is True

    def test_set_qcombobox_by_userdata_uri(self, qtbot, logger):
        """findData lookup hits first."""
        w = QComboBox()
        w.addItem("A", userData="dyn:A")
        w.addItem("B", userData="dyn:B")
        qtbot.addWidget(w)
        set_widget_value(w, "dyn:B", logger=logger)
        assert w.currentData() == "dyn:B"

    def test_set_qcombobox_by_text_fallback(self, qtbot, logger):
        """When findData misses, findText is the fallback."""
        w = QComboBox()
        w.addItem("Display Only", userData="dyn:X")
        qtbot.addWidget(w)
        set_widget_value(w, "Display Only", logger=logger)
        assert w.currentText() == "Display Only"

    def test_set_qcombobox_unmatched_logs_warning(self, qtbot, logger, caplog):
        w = QComboBox()
        w.addItem("A", userData="dyn:A")
        qtbot.addWidget(w)
        with caplog.at_level(logging.WARNING, logger=logger.name):
            set_widget_value(w, "nonexistent", logger=logger)
        assert any("Could not find combo item" in r.message
                   for r in caplog.records)

    def test_set_qlistwidget_with_single_value(self, qtbot, logger):
        w = QListWidget()
        item = QListWidgetItem("A")
        item.setData(Qt.ItemDataRole.UserRole, "dyn:A")
        w.addItem(item)
        qtbot.addWidget(w)
        set_widget_value(w, "dyn:A", logger=logger)
        assert item.isSelected()

    def test_set_qlistwidget_with_list(self, qtbot, logger):
        from PyQt6.QtWidgets import QAbstractItemView
        w = QListWidget()
        # Multi-select mode — required for set_widget_value to actually
        # select multiple items at once
        w.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        items = []
        for uri in ("dyn:A", "dyn:B", "dyn:C"):
            it = QListWidgetItem(uri)
            it.setData(Qt.ItemDataRole.UserRole, uri)
            w.addItem(it)
            items.append(it)
        qtbot.addWidget(w)
        set_widget_value(w, ["dyn:A", "dyn:C"], logger=logger)
        assert items[0].isSelected()
        assert not items[1].isSelected()
        assert items[2].isSelected()

    def test_set_qlistwidget_with_none_clears(self, qtbot, logger):
        w = QListWidget()
        it = QListWidgetItem("A")
        it.setData(Qt.ItemDataRole.UserRole, "dyn:A")
        w.addItem(it)
        it.setSelected(True)
        qtbot.addWidget(w)
        set_widget_value(w, None, logger=logger)
        assert not it.isSelected()


# ============================================================================
# set_widget_uncertainty (QuantityValueWidget-only no-op for others)
# ============================================================================

class TestSetWidgetUncertainty:

    def test_no_op_on_non_qvwidget(self, qtbot):
        """Setting uncertainty on a non-QVWidget is a silent no-op —
        must not raise."""
        w = QLineEdit()
        qtbot.addWidget(w)
        set_widget_uncertainty(w, 0.01)
        # Widget unchanged
        assert w.text() == ""


# ============================================================================
# set_widget_source
# ============================================================================

class TestSetWidgetSource:

    def test_sets_and_clears_point_value_source(self, qtbot):
        from dynamat.gui.widgets.base.quantity_value_widget import (
            QuantityValueWidget,
        )
        w = QuantityValueWidget()
        qtbot.addWidget(w)
        set_widget_source(w, "Computed")
        assert w.getData()["source"] == "Computed"
        set_widget_source(w, None)
        assert "source" not in w.getData()

    def test_no_op_on_primitive(self, qtbot):
        w = QDoubleSpinBox()
        qtbot.addWidget(w)
        set_widget_source(w, "Computed")  # must not raise
        assert w.value() == 0.0

    def test_no_op_on_corridor(self, qtbot):
        w = _corridor(qtbot)
        before = w.getData()
        set_widget_source(w, "Computed")
        assert w.getData() == before
        assert "source" not in w.getData()


# ============================================================================
# reset_widget_to_default
# ============================================================================

class TestSpinboxSetMark:
    """A rule's zero is a value; a cleared field is not filled (``data_handler.is_value_set``)."""

    def test_set_then_reset(self, qtbot):
        from PyQt6.QtWidgets import QDoubleSpinBox, QSpinBox
        from dynamat.gui.core.data_handler import is_value_set

        for widget in (QSpinBox(), QDoubleSpinBox()):
            qtbot.addWidget(widget)
            set_widget_value(widget, 0, logger=logging.getLogger("test"))
            assert is_value_set(widget)
            reset_widget_to_default(widget)
            assert not is_value_set(widget)


class TestResetWidgetToDefault:

    def test_qcombobox_to_first_index(self, qtbot):
        w = QComboBox()
        w.addItem("first")
        w.addItem("second")
        w.setCurrentIndex(1)
        qtbot.addWidget(w)
        reset_widget_to_default(w)
        assert w.currentIndex() == 0

    def test_qlistwidget_clears(self, qtbot):
        w = QListWidget()
        it = QListWidgetItem("A")
        w.addItem(it)
        it.setSelected(True)
        qtbot.addWidget(w)
        reset_widget_to_default(w)
        assert not it.isSelected()

    def test_qlineedit_cleared(self, qtbot):
        w = QLineEdit("foo")
        qtbot.addWidget(w)
        reset_widget_to_default(w)
        assert w.text() == ""

    def test_qspinbox_to_zero(self, qtbot):
        w = QSpinBox()
        w.setRange(-100, 100)
        w.setValue(42)
        qtbot.addWidget(w)
        reset_widget_to_default(w)
        assert w.value() == 0

    def test_qdoublespinbox_to_zero(self, qtbot):
        w = QDoubleSpinBox()
        w.setRange(-100.0, 100.0)
        w.setValue(3.14)
        qtbot.addWidget(w)
        reset_widget_to_default(w)
        assert w.value() == 0.0

    def test_qcheckbox_unchecked(self, qtbot):
        w = QCheckBox()
        w.setChecked(True)
        qtbot.addWidget(w)
        reset_widget_to_default(w)
        assert w.isChecked() is False

    def test_unknown_widget_no_op(self, qtbot):
        w = QWidget()
        qtbot.addWidget(w)
        # Must not raise
        reset_widget_to_default(w)

    def test_qdateedit_back_to_today(self, qtbot):
        """D4: clearing a batch must not leave its date on the specimen form."""
        from PyQt6.QtCore import QDate
        from PyQt6.QtWidgets import QDateEdit

        w = QDateEdit()
        w.setDate(QDate(2026, 1, 15))
        qtbot.addWidget(w)
        reset_widget_to_default(w)
        assert w.date() == QDate.currentDate()


class TestSetDateValue:
    """D4: a populated date (a batch's ``dyn:hasManufacturedDate``) lands."""

    @pytest.mark.parametrize("value", [
        "2026-01-15", "2026-01-15T00:00:00",
        date(2026, 1, 15), datetime(2026, 1, 15, 8, 30),
    ])
    def test_iso_string_and_date_objects(self, qtbot, value):
        from PyQt6.QtCore import QDate
        from PyQt6.QtWidgets import QDateEdit

        w = QDateEdit()
        qtbot.addWidget(w)
        set_widget_value(w, value, logger=logging.getLogger("t"))
        assert w.date() == QDate(2026, 1, 15)

    def test_not_a_date_is_left_unchanged_with_a_warning(self, qtbot, caplog):
        from PyQt6.QtCore import QDate
        from PyQt6.QtWidgets import QDateEdit

        w = QDateEdit()
        w.setDate(QDate(2020, 2, 2))
        qtbot.addWidget(w)
        with caplog.at_level("WARNING"):
            set_widget_value(w, "yesterday", logger=logging.getLogger("t"))
        assert w.date() == QDate(2020, 2, 2)
        assert "Not a date" in caplog.text


# ============================================================================
# set_field_visibility
# ============================================================================

class TestSetFieldVisibility:

    def test_hides_widget_and_label(self, qtbot):
        widget = QLineEdit()
        label = QLabel("Foo:")
        qtbot.addWidget(widget)
        qtbot.addWidget(label)
        field = FormField(
            widget=widget, property_uri="dyn:hasFoo",
            property_metadata=_stub_metadata(), group_name="G",
            label_widget=label,
        )
        widget.show()
        label.show()
        set_field_visibility(field, False)
        assert widget.isHidden()
        assert label.isHidden()

    def test_shows_widget_and_label(self, qtbot):
        widget = QLineEdit()
        label = QLabel("Foo:")
        qtbot.addWidget(widget)
        qtbot.addWidget(label)
        field = FormField(
            widget=widget, property_uri="dyn:hasFoo",
            property_metadata=_stub_metadata(), group_name="G",
            label_widget=label,
        )
        widget.hide(); label.hide()
        set_field_visibility(field, True)
        assert widget.isVisible() or not widget.isHidden()

    def test_handles_none_label_widget(self, qtbot):
        widget = QLineEdit()
        qtbot.addWidget(widget)
        field = FormField(
            widget=widget, property_uri="dyn:hasFoo",
            property_metadata=_stub_metadata(), group_name="G",
            label_widget=None,
        )
        # Must not raise on missing label_widget
        set_field_visibility(field, False)
        assert widget.isHidden()


# ============================================================================
# set_widget_enabled
# ============================================================================

class TestSetWidgetEnabled:

    def test_disable(self, qtbot):
        w = QLineEdit()
        qtbot.addWidget(w)
        set_widget_enabled(w, False)
        assert not w.isEnabled()

    def test_enable(self, qtbot):
        w = QLineEdit()
        w.setEnabled(False)
        qtbot.addWidget(w)
        set_widget_enabled(w, True)
        assert w.isEnabled()


# ============================================================================
# connect_trigger_signal
# ============================================================================

class TestConnectTriggerSignal:

    def test_qlineedit_returns_true(self, qtbot):
        w = QLineEdit()
        qtbot.addWidget(w)
        result = connect_trigger_signal(w, lambda: None)
        assert result is not False  # truthy: name of signal connected

    def test_qcombobox_returns_true(self, qtbot):
        w = QComboBox()
        w.addItem("A")
        qtbot.addWidget(w)
        result = connect_trigger_signal(w, lambda: None)
        assert result is not False

    def test_qspinbox_returns_true(self, qtbot):
        w = QSpinBox()
        qtbot.addWidget(w)
        result = connect_trigger_signal(w, lambda: None)
        assert result is not False

    def test_qcheckbox_returns_true(self, qtbot):
        w = QCheckBox()
        qtbot.addWidget(w)
        result = connect_trigger_signal(w, lambda: None)
        assert result is not False

    def test_unknown_widget_returns_none(self, qtbot):
        """Generic QWidget has no documented change-signal — returns
        None / False."""
        w = QWidget()
        qtbot.addWidget(w)
        result = connect_trigger_signal(w, lambda: None)
        # Per docstring: returns None when no signal known
        assert not result

    def test_callback_fires_on_change(self, qtbot):
        """Functional smoke: change-signal triggers the callback."""
        w = QLineEdit()
        qtbot.addWidget(w)
        calls = []
        connect_trigger_signal(w, lambda: calls.append(1))
        w.setText("typed")
        # textChanged fires synchronously on programmatic setText
        assert len(calls) >= 1

    def test_quantity_value_widget_refires_on_unit_change(self, qtbot):
        """When the user changes only the unit on a QV trigger field,
        the calculation should refire so the derived target's unit
        follows the trigger (e.g. cross-section unit tracks diameter
        unit via _derive_compositional_target_unit in DependencyManager).

        Regression for 2026-05-26: pre-fix, only ``valueChanged`` and
        ``uncertaintyChanged`` were wired, so unit-only edits left the
        cross-section unit stale.
        """
        from dynamat.gui.widgets.base.quantity_value_widget import (
            QuantityValueWidget,
        )
        w = QuantityValueWidget()
        qtbot.addWidget(w)
        calls = []
        connect_trigger_signal(w, lambda: calls.append(1))
        w.unitChanged.emit("unit:CentiM")
        assert len(calls) >= 1


# ============================================================================
# Bounds corridor — dispatched as a MeasurementWidget
# ============================================================================

_MEGA_PA = "http://qudt.org/vocab/unit/MegaPA"
_PA = "http://qudt.org/vocab/unit/PA"


def _corridor(qtbot, *, units=True):
    from types import SimpleNamespace

    from dynamat.gui.widgets.base.bounds_quantity_value_widget import (
        BoundsQuantityValueWidget,
    )
    available = [
        SimpleNamespace(symbol="MPa", uri=_MEGA_PA, name="megapascal"),
        SimpleNamespace(symbol="Pa", uri=_PA, name="pascal"),
    ] if units else []
    w = BoundsQuantityValueWidget(
        default_unit=_MEGA_PA if units else None,
        available_units=available,
        property_uri="dyn:hasYieldStrength",
    )
    w.setMaximum(1e6)
    qtbot.addWidget(w)
    return w


class TestBoundsCorridorDispatch:

    @pytest.fixture
    def logger(self):
        return logging.getLogger("test_widget_values")

    def test_extract_value_returns_bounds_dict(self, qtbot):
        w = _corridor(qtbot)
        w.setLowerBound(100.0)
        w.setUpperBound(500.0)
        value = extract_widget_value(w)
        assert value["pattern"] == "bounds"
        assert (value["lower_bound"], value["upper_bound"]) == (100.0, 500.0)
        assert value["unit"] == _MEGA_PA

    def test_set_value_round_trips_bounds_dict(self, qtbot, logger):
        source = _corridor(qtbot)
        source.setLowerBound(250.0)
        source.setUpperBound(900.0)
        source.setUnit(_PA)
        target = _corridor(qtbot)
        set_widget_value(target, extract_widget_value(source), logger=logger)
        assert target.getData() == source.getData()

    def test_scalar_write_refused_with_warning(self, qtbot, logger, caplog):
        """A scalar (e.g. a calculation result) has no place in a
        corridor: the widget is left unchanged and the misrouted rule is
        logged instead of silently dropped."""
        w = _corridor(qtbot)
        before = w.getData()
        with caplog.at_level(logging.WARNING, logger="test_widget_values"):
            set_widget_value(w, 3.0, logger=logger)
        assert w.getData() == before
        assert "BoundsQuantityValueWidget" in caplog.text
        assert "'bounds'" in caplog.text

    def test_reset_restores_default_corridor(self, qtbot):
        w = _corridor(qtbot)
        w.setLowerBound(10.0)
        w.setUpperBound(20.0)
        w.setUnit(_PA)
        reset_widget_to_default(w)
        data = w.getData()
        assert (data["lower_bound"], data["upper_bound"]) == (0.0, 1.0)
        assert data["unit"] == _MEGA_PA

    def test_extract_unit_honours_corridor_selection(self, qtbot):
        w = _corridor(qtbot)
        assert extract_widget_unit(w) == _MEGA_PA
        w.setUnit(_PA)
        assert extract_widget_unit(w) == _PA

    def test_extract_unit_none_for_dimensionless_corridor(self, qtbot):
        """No unit combo -> None, so callers fall back to the static unit."""
        assert extract_widget_unit(_corridor(qtbot, units=False)) is None

    def test_set_unit_selects_on_corridor(self, qtbot):
        w = _corridor(qtbot)
        set_widget_unit(w, _PA)
        assert w.getUnit() == _PA

    def test_set_unit_works_while_read_only(self, qtbot):
        w = _corridor(qtbot)
        w.setReadOnly(True)
        set_widget_unit(w, _PA)
        assert w.getUnit() == _PA

    def test_uncertainty_is_a_no_op(self, qtbot):
        w = _corridor(qtbot)
        before = w.getData()
        set_widget_uncertainty(w, 0.5)
        assert w.getData() == before

    @pytest.mark.parametrize("change", ["lower", "upper", "unit"])
    def test_trigger_fires_once_per_change(self, qtbot, change):
        w = _corridor(qtbot)
        calls = []
        assert connect_trigger_signal(w, lambda: calls.append(1)) is True
        {
            "lower": lambda: w.setLowerBound(0.5),
            "upper": lambda: w.setUpperBound(7.0),
            "unit": lambda: w.setUnit(_PA),
        }[change]()
        assert calls == [1]


class TestPointValueTriggerIgnoresProvenance:

    def test_citation_edit_does_not_fire_trigger(self, qtbot):
        """``dataChanged`` fires on citation keystrokes, so the point
        value is wired through its value-bearing signals instead."""
        from dynamat.gui.widgets.base.provenanced_quantity_value_widget import (
            ProvenancedQuantityValueWidget,
        )
        w = ProvenancedQuantityValueWidget()
        qtbot.addWidget(w)
        calls = []
        connect_trigger_signal(w, lambda: calls.append(1))
        w.citation_edit.setText("ASM Handbook Vol. 2")
        assert calls == []
        w.setValue(3.0)
        assert calls == [1]
