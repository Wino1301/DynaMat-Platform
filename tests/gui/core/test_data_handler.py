"""Unit tests for dynamat.gui.core.data_handler.

FormDataHandler is the per-widget I/O layer — it knows how to read /
write / reset every Qt widget the WidgetFactory produces. Tests use
``qtbot`` to give widgets a QApplication and proper teardown.

Validates that:
- Construction populates the extractor + setter dispatch tables with
  every documented widget type.
- ``get_widget_value`` returns the right native Python type per widget:
  str for line_edit / text_edit / label, str/list for combo / list,
  int for spinbox, float for double_spinbox, bool for checkbox,
  date for date edit.
- ``get_widget_value`` filters label placeholders ("(auto-generated)",
  "-") down to None.
- ``set_widget_value`` round-trips correctly per widget type.
- ``_set_list_widget_value`` injects unknown URIs as new list items
  (for test / model URIs whose objects live in sibling TTLs) and
  selects them — regression for the pre-`b605989` ordering bug where
  ``setSelected`` ran before ``addItem``.
- ``reset_widget_value`` returns each widget to its empty / minimum
  state (text empty, spinbox to minimum, combo to index 0, list cleared,
  checkbox unchecked, date to today).
- ``extract_form_data`` walks ``form_widget.form_fields`` and emits
  property-URI -> value dicts, honouring widget visibility unless
  overridden via ``ignore_visibility=True``.
- ``populate_form_data`` pushes a payload back into a form's widgets.
- A zero at a plain spinbox's minimum (audit D2, 2026-10-16) is "not
  filled" only while nothing set it: a ``set_widget_value`` (a loaded
  record, a template) or an operator edit (a change while focused)
  makes it a value, a reset clears that; a zero off the minimum is
  always a value.  On the real ``dyn:AlignmentParams`` /
  ``dyn:SegmentationParams`` forms the zero-default weights and sign
  tolerance are read back, and an FBC weight set to 0 reads 0, so the
  search (``pipeline.alignment_weights``) uses 0, not the legacy 0.35.
- Measurement widgets (point value and bounds corridor) share one
  probe for extract / dict write / reset: the whole ``getData`` dict
  comes out (never just the first child spinbox), a dict goes back in,
  and reset calls ``clear``.  Only the point value accepts a bare
  scalar.  A real ``dyn:JCParameterBounds`` form round-trips its
  corridors through ``populate_form_data`` / ``extract_form_data``.
"""

from __future__ import annotations

from datetime import date as _date

import pytest
from PyQt6.QtCore import QDate, Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QSpinBox, QTextEdit, QWidget,
)

from dynamat.gui.core.data_handler import FormDataHandler
from dynamat.gui.core.form_field import FormField
from dynamat.ontology import PropertyMetadata


# ============================================================================
# Builders
# ============================================================================

@pytest.fixture
def handler() -> FormDataHandler:
    return FormDataHandler()


def _make_property_metadata(name: str = "hasFoo") -> PropertyMetadata:
    return PropertyMetadata(
        uri=f"https://dynamat.utep.edu/ontology#{name}",
        name=name, display_name=name, form_group="G",
        display_order=1, data_type="string",
        is_functional=True, is_required=False,
        valid_values=[], default_unit=None,
        range_class=None, domain_class="dyn:Specimen",
        description="",
    )


def _make_form_widget(qtbot, fields: dict[str, QWidget]) -> QWidget:
    """Build a parent QWidget with a ``form_fields`` attribute containing
    one FormField per supplied widget. Mirrors what FormManager produces."""
    form = QWidget()
    qtbot.addWidget(form)
    form.form_fields = {}
    for prop_uri, widget in fields.items():
        widget.setParent(form)
        # Show the form + widget so visibility check passes
        form.show()
        widget.show()
        form.form_fields[prop_uri] = FormField(
            widget=widget,
            property_uri=prop_uri,
            property_metadata=_make_property_metadata(
                name=prop_uri.rsplit("#", 1)[-1],
            ),
            group_name="G",
        )
    return form


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_extractors_table_populated(self, handler):
        expected_types = {
            QLabel, QLineEdit, QTextEdit, QComboBox, QListWidget,
            QSpinBox, QDoubleSpinBox, QDateEdit, QCheckBox,
        }
        assert set(handler.value_extractors) == expected_types

    def test_setters_table_populated(self, handler):
        expected_types = {
            QLabel, QLineEdit, QTextEdit, QComboBox, QListWidget,
            QSpinBox, QDoubleSpinBox, QDateEdit, QCheckBox,
        }
        assert set(handler.value_setters) == expected_types


# ============================================================================
# get_widget_value — per widget type
# ============================================================================

class TestGetWidgetValue:

    def test_line_edit_returns_stripped_text(self, handler, qtbot):
        w = QLineEdit("  hello  ")
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) == "hello"

    def test_line_edit_empty_returns_empty_string(self, handler, qtbot):
        w = QLineEdit()
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) == ""

    def test_text_edit_returns_plain_text(self, handler, qtbot):
        w = QTextEdit()
        w.setPlainText("multi line\ntext")
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) == "multi line\ntext"

    def test_label_returns_text(self, handler, qtbot):
        w = QLabel("Some Value")
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) == "Some Value"

    def test_label_placeholder_returns_none(self, handler, qtbot):
        """`(auto-generated)` and `-` are placeholders for derived
        fields — must not leak into the saved payload."""
        for placeholder in ("(auto-generated)", "-"):
            w = QLabel(placeholder)
            qtbot.addWidget(w)
            assert handler.get_widget_value(w) is None, (
                f"Placeholder {placeholder!r} leaked through"
            )

    def test_combo_returns_userdata_when_present(self, handler, qtbot):
        """userData (typically a URI) wins over display text."""
        w = QComboBox()
        w.addItem("Aluminum 6061-T6", userData="dyn:Al6061_T6")
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) == "dyn:Al6061_T6"

    def test_combo_falls_back_to_display_text_when_no_userdata(
        self, handler, qtbot,
    ):
        w = QComboBox()
        w.addItem("plain", userData=None)
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) == "plain"

    def test_spinbox_returns_int(self, handler, qtbot):
        w = QSpinBox()
        w.setValue(42)
        qtbot.addWidget(w)
        value = handler.get_widget_value(w)
        assert value == 42
        assert isinstance(value, int)

    def test_double_spinbox_returns_float(self, handler, qtbot):
        w = QDoubleSpinBox()
        w.setRange(-100.0, 100.0)
        w.setValue(3.14)
        qtbot.addWidget(w)
        value = handler.get_widget_value(w)
        assert value == pytest.approx(3.14)
        assert isinstance(value, float)

    def test_checkbox_returns_bool(self, handler, qtbot):
        w = QCheckBox()
        w.setChecked(True)
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) is True
        w.setChecked(False)
        assert handler.get_widget_value(w) is False

    def test_date_edit_returns_iso_string(self, handler, qtbot):
        """QDateEdit extraction returns an ISO-formatted date string —
        callers consume it via ``Literal(s, datatype=XSD.date)`` so the
        string form is the canonical interchange shape."""
        w = QDateEdit()
        w.setDate(QDate(2025, 3, 18))
        qtbot.addWidget(w)
        value = handler.get_widget_value(w)
        assert value == "2025-03-18"

    def test_list_widget_no_selection_returns_none(self, handler, qtbot):
        w = QListWidget()
        w.addItem(QListWidgetItem("A"))
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) is None

    def test_list_widget_single_selection_returns_string(self, handler, qtbot):
        w = QListWidget()
        item = QListWidgetItem("dyn:Tag1")
        w.addItem(item)
        item.setSelected(True)
        qtbot.addWidget(w)
        result = handler.get_widget_value(w)
        # Single selection: str (per docstring) or list — both valid
        assert result == "dyn:Tag1" or result == ["dyn:Tag1"]

    def test_unknown_widget_type_returns_none(self, handler, qtbot):
        """Unhandled bare QWidget (no layout, no entry in extractors) -> None."""
        w = QWidget()
        qtbot.addWidget(w)
        assert handler.get_widget_value(w) is None


# ============================================================================
# set_widget_value — per widget type
# ============================================================================

class TestSetWidgetValue:

    def test_set_line_edit(self, handler, qtbot):
        w = QLineEdit()
        qtbot.addWidget(w)
        assert handler.set_widget_value(w, "hello") is True
        assert w.text() == "hello"

    def test_set_text_edit(self, handler, qtbot):
        w = QTextEdit()
        qtbot.addWidget(w)
        handler.set_widget_value(w, "multiline\nvalue")
        assert w.toPlainText() == "multiline\nvalue"

    def test_set_label(self, handler, qtbot):
        """QLabel is in the setter table — used by dependency engine
        to push derived values into read-only display fields."""
        w = QLabel()
        qtbot.addWidget(w)
        handler.set_widget_value(w, "computed")
        assert w.text() == "computed"

    def test_set_spinbox(self, handler, qtbot):
        w = QSpinBox()
        w.setRange(-100, 100)
        qtbot.addWidget(w)
        assert handler.set_widget_value(w, 42) is True
        assert w.value() == 42

    def test_set_double_spinbox(self, handler, qtbot):
        w = QDoubleSpinBox()
        w.setRange(-100.0, 100.0)
        qtbot.addWidget(w)
        handler.set_widget_value(w, 3.14)
        assert w.value() == pytest.approx(3.14)

    def test_set_checkbox(self, handler, qtbot):
        w = QCheckBox()
        qtbot.addWidget(w)
        handler.set_widget_value(w, True)
        assert w.isChecked() is True

    def test_set_date_edit_with_string(self, handler, qtbot):
        w = QDateEdit()
        qtbot.addWidget(w)
        handler.set_widget_value(w, "2025-03-18")
        assert w.date() == QDate(2025, 3, 18)

    def test_set_combo_by_value(self, handler, qtbot):
        w = QComboBox()
        w.addItem("A", userData="dyn:A")
        w.addItem("B", userData="dyn:B")
        qtbot.addWidget(w)
        handler.set_widget_value(w, "dyn:B")
        # Selected by userData match
        assert w.currentData() == "dyn:B"

    def test_set_returns_false_for_none(self, handler, qtbot):
        """None short-circuits to False — clear flows use reset, not set(None)."""
        w = QLineEdit()
        qtbot.addWidget(w)
        assert handler.set_widget_value(w, None) is False


# ============================================================================
# _set_list_widget_value — injected-item fallback
# ============================================================================

class TestSetListWidgetInjection:
    """Cover the load-time fallback where a value's referent lives in a
    sibling TTL (test instances, FEA model bundles) rather than the
    catalog-populated set.  The item is injected, tagged with
    ``_INJECTED_ITEM_ROLE``, and must end up selected so the user sees
    the linked entity on load.  Regression for the pre-`b605989` bug
    where ``setSelected(True)`` ran before ``addItem`` and silently
    no-opped — items appeared but were never selected."""

    def test_catalog_uri_selects_existing_item_without_injecting(self, handler, qtbot):
        w = QListWidget()
        item = QListWidgetItem("Catalog Entry")
        item.setData(Qt.ItemDataRole.UserRole, "dyn:KnownURI")
        w.addItem(item)
        qtbot.addWidget(w)

        assert handler.set_widget_value(w, "dyn:KnownURI") is True
        assert item.isSelected()
        assert w.count() == 1
        # Catalog match path must not flag the existing item as injected.
        assert not item.data(handler._INJECTED_ITEM_ROLE)

    def test_unknown_uri_injects_and_selects(self, handler, qtbot):
        """The pre-fix bug: item was injected but not selected because
        setSelected ran before addItem.  Now addItem runs first."""
        w = QListWidget()
        qtbot.addWidget(w)

        assert handler.set_widget_value(w, "dyn:UnknownTest_001") is True
        assert w.count() == 1

        injected = w.item(0)
        assert injected.isSelected()
        assert injected.data(handler._INJECTED_ITEM_ROLE) is True
        assert injected.data(Qt.ItemDataRole.UserRole) == "dyn:UnknownTest_001"

    def test_injected_label_strips_prefix(self, handler, qtbot):
        """Display label is the URI's local-name after the last `#` or `/`."""
        w = QListWidget()
        qtbot.addWidget(w)

        handler.set_widget_value(
            w, "https://dynamat.utep.edu/ontology#FEA_Model_007"
        )
        assert w.item(0).text() == "FEA_Model_007"

    def test_list_of_mixed_known_and_unknown(self, handler, qtbot):
        """Multi-value load: some URIs hit catalog items, others get
        injected.  All flagged matches must be selected.  Mirrors the
        production widget which is built in MultiSelection mode by
        WidgetFactory._create_multi_select_object_widget."""
        from PyQt6.QtWidgets import QAbstractItemView

        w = QListWidget()
        w.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        known = QListWidgetItem("Known")
        known.setData(Qt.ItemDataRole.UserRole, "dyn:Known")
        w.addItem(known)
        qtbot.addWidget(w)

        handler.set_widget_value(w, ["dyn:Known", "dyn:Unknown"])

        assert w.count() == 2
        assert known.isSelected()
        injected = w.item(1)
        assert injected.isSelected()
        assert injected.data(handler._INJECTED_ITEM_ROLE) is True

    def test_reset_removes_injected_keeps_catalog(self, handler, qtbot):
        """After load → reset (e.g. user clicks New), injected entries
        must be physically removed so they don't leak onto the next
        record; catalog items survive."""
        w = QListWidget()
        catalog = QListWidgetItem("Catalog")
        catalog.setData(Qt.ItemDataRole.UserRole, "dyn:Catalog")
        w.addItem(catalog)
        qtbot.addWidget(w)

        handler.set_widget_value(w, ["dyn:Catalog", "dyn:Injected"])
        assert w.count() == 2

        handler.reset_widget_value(w)
        assert w.count() == 1
        assert w.item(0).data(Qt.ItemDataRole.UserRole) == "dyn:Catalog"
        assert not w.item(0).isSelected()


# ============================================================================
# reset_widget_value — per widget type
# ============================================================================

class TestResetWidgetValue:

    def test_reset_line_edit(self, handler, qtbot):
        w = QLineEdit("foo")
        qtbot.addWidget(w)
        assert handler.reset_widget_value(w) is True
        assert w.text() == ""

    def test_reset_text_edit(self, handler, qtbot):
        w = QTextEdit()
        w.setPlainText("multi")
        qtbot.addWidget(w)
        handler.reset_widget_value(w)
        assert w.toPlainText() == ""

    def test_reset_label(self, handler, qtbot):
        w = QLabel("derived")
        qtbot.addWidget(w)
        handler.reset_widget_value(w)
        assert w.text() == ""

    def test_reset_spinbox_to_minimum(self, handler, qtbot):
        w = QSpinBox()
        w.setRange(5, 100)
        w.setValue(42)
        qtbot.addWidget(w)
        handler.reset_widget_value(w)
        assert w.value() == 5

    def test_reset_double_spinbox_to_minimum(self, handler, qtbot):
        w = QDoubleSpinBox()
        w.setRange(-5.0, 100.0)
        w.setValue(3.14)
        qtbot.addWidget(w)
        handler.reset_widget_value(w)
        assert w.value() == pytest.approx(-5.0)

    def test_reset_checkbox(self, handler, qtbot):
        w = QCheckBox()
        w.setChecked(True)
        qtbot.addWidget(w)
        handler.reset_widget_value(w)
        assert w.isChecked() is False

    def test_reset_combo_to_first_index(self, handler, qtbot):
        w = QComboBox()
        w.addItem("first")
        w.addItem("second")
        w.setCurrentIndex(1)
        qtbot.addWidget(w)
        handler.reset_widget_value(w)
        assert w.currentIndex() == 0

    def test_reset_list_clears_selection(self, handler, qtbot):
        w = QListWidget()
        item = QListWidgetItem("A")
        w.addItem(item)
        item.setSelected(True)
        qtbot.addWidget(w)
        handler.reset_widget_value(w)
        assert not item.isSelected()

    def test_reset_date_to_today(self, handler, qtbot):
        w = QDateEdit()
        w.setDate(QDate(2020, 1, 1))
        qtbot.addWidget(w)
        handler.reset_widget_value(w)
        assert w.date() == QDate.currentDate()

    def test_reset_unknown_widget_returns_false(self, handler, qtbot):
        w = QWidget()
        qtbot.addWidget(w)
        assert handler.reset_widget_value(w) is False


# ============================================================================
# extract_form_data
# ============================================================================

class TestExtractFormData:

    def test_returns_dict_keyed_by_property_uri(self, handler, qtbot):
        form = _make_form_widget(qtbot, {
            "dyn:hasFoo": QLineEdit("alpha"),
            "dyn:hasBar": QLineEdit("beta"),
        })
        data = handler.extract_form_data(form, ignore_visibility=True)
        assert data == {"dyn:hasFoo": "alpha", "dyn:hasBar": "beta"}

    def test_empty_values_skipped(self, handler, qtbot):
        form = _make_form_widget(qtbot, {
            "dyn:hasFoo": QLineEdit("alpha"),
            "dyn:hasEmpty": QLineEdit(""),
        })
        data = handler.extract_form_data(form, ignore_visibility=True)
        assert "dyn:hasEmpty" not in data
        assert data["dyn:hasFoo"] == "alpha"

    def test_label_placeholders_skipped(self, handler, qtbot):
        """`(auto-generated)` placeholder labels must not enter the payload."""
        form = _make_form_widget(qtbot, {
            "dyn:hasComputed": QLabel("(auto-generated)"),
            "dyn:hasReal": QLineEdit("value"),
        })
        data = handler.extract_form_data(form, ignore_visibility=True)
        assert "dyn:hasComputed" not in data
        assert data["dyn:hasReal"] == "value"

    def test_form_without_form_fields_returns_empty(self, handler, qtbot):
        form = QWidget()
        qtbot.addWidget(form)
        assert handler.extract_form_data(form) == {}

    def test_ignore_visibility_reads_off_screen_fields_but_not_rule_hidden_ones(
        self, handler, qtbot,
    ):
        """ignore_visibility reads a form that is not on screen (a wizard
        page not shown yet: no widget isVisible()), but a field the
        dependency manager hid (explicit hide) is still dropped.  The
        calibration page relies on both: it reads before the page is
        shown, and the gate rejects a record holding a rule-hidden field."""
        form = QWidget()          # never shown: nothing in it isVisible()
        qtbot.addWidget(form)
        form.form_fields = {}
        for name, text in (("hasShown", "on form"), ("hasHidden", "hidden value")):
            widget = QLineEdit(text)
            widget.setParent(form)
            form.form_fields[f"dyn:{name}"] = FormField(
                widget=widget,
                property_uri=f"dyn:{name}",
                property_metadata=_make_property_metadata(name=name),
                group_name="G",
            )
        form.form_fields["dyn:hasHidden"].widget.hide()      # what a rule does

        # Default: nothing is on screen, so nothing is read.
        assert handler.extract_form_data(form, ignore_visibility=False) == {}
        # ignore_visibility=True: the off-screen field is read, the hidden one is not.
        assert handler.extract_form_data(form, ignore_visibility=True) == {
            "dyn:hasShown": "on form",
        }

    def test_is_rule_hidden_is_the_explicit_hidden_state(self, qtbot):
        from dynamat.gui.core.data_handler import is_rule_hidden

        parent = QWidget()
        qtbot.addWidget(parent)
        child = QLineEdit(parent)
        loose = QLineEdit()        # parentless, never shown: isHidden() is True
        qtbot.addWidget(loose)
        assert not is_rule_hidden(child)
        assert loose.isHidden() and not is_rule_hidden(loose)
        child.setVisible(False)
        assert is_rule_hidden(child)
        child.setVisible(True)
        assert not is_rule_hidden(child)


class TestZeroAtSpinboxMinimum:
    """A spinbox has no blank state: its minimum reads as "not filled" until something sets it."""

    def _form(self, qtbot, widget):
        return _make_form_widget(qtbot, {"dyn:hasWeight": widget})

    def test_untouched_zero_at_minimum_is_not_filled(self, handler, qtbot):
        form = self._form(qtbot, QDoubleSpinBox())
        assert handler.extract_form_data(form) == {}

    def test_a_set_zero_is_a_value(self, handler, qtbot):
        for widget in (QDoubleSpinBox(), QSpinBox()):
            form = self._form(qtbot, widget)
            widget.setValue(3)
            assert handler.set_widget_value(widget, 0) is True
            assert handler.extract_form_data(form) == {"dyn:hasWeight": 0}

    def test_reset_clears_the_mark(self, handler, qtbot):
        from dynamat.gui.core.data_handler import is_value_set

        widget = QDoubleSpinBox()
        form = self._form(qtbot, widget)
        handler.set_widget_value(widget, 0.0)
        assert is_value_set(widget)
        handler.reset_widget_value(widget)
        assert not is_value_set(widget)
        assert handler.extract_form_data(form) == {}

    def test_an_operator_zero_is_a_value(self, handler, qtbot):
        """A change while the widget has focus is the operator's; a programmatic one is not."""
        from dynamat.gui.core.data_handler import track_operator_edits

        widget = QDoubleSpinBox()
        form = self._form(qtbot, widget)
        track_operator_edits(widget)
        widget.setValue(0.5)
        widget.setValue(0.0)                    # programmatic, no focus
        assert handler.extract_form_data(form) == {}
        widget.hasFocus = lambda: True          # the operator's edit
        widget.setValue(0.5)
        widget.setValue(0.0)
        assert handler.extract_form_data(form) == {"dyn:hasWeight": 0.0}

    def test_zero_off_the_minimum_is_a_value(self, handler, qtbot):
        widget = QDoubleSpinBox()
        widget.setRange(-10.0, 10.0)
        widget.setValue(0.0)
        form = self._form(qtbot, widget)
        assert handler.extract_form_data(form) == {"dyn:hasWeight": 0.0}

    def test_real_alignment_and_segmentation_forms_keep_zeros(self, qtbot, ontology_manager):
        """The SHPB wizard's forms: zero defaults read back, a set 0 is searched with."""
        from dynamat.gui.builders.customizable_form_builder import CustomizableFormBuilder
        from dynamat.mechanical.shpb.pipeline import alignment_weights

        dyn = "https://dynamat.utep.edu/ontology#"
        builder = CustomizableFormBuilder(ontology_manager)
        alignment = builder.build_form(dyn + "AlignmentParams", parent=None)
        qtbot.addWidget(alignment)
        alignment.show()
        data = builder.get_form_data(alignment)
        assert data[dyn + "hasRampMatchWeight"] == 0.0
        assert data[dyn + "hasInitialLinearityWeight"] == 0.0
        builder.set_form_data(alignment, {dyn + "hasFBCWeight": 0.0, dyn + "hasToeWeight": 0.0})
        data = builder.get_form_data(alignment)
        assert data[dyn + "hasFBCWeight"] == 0.0 and data[dyn + "hasToeWeight"] == 0.0
        assert alignment_weights(data)["fbc"] == 0.0

        segmentation = builder.build_form(dyn + "SegmentationParams", parent=None)
        qtbot.addWidget(segmentation)
        segmentation.show()
        # A measurement field (an operator value pair, 2026-12-22) at 0 reads
        # "not filled"; the page puts the 0 back.
        from dynamat.mechanical.shpb.io import operator_values as OV

        data = builder.get_form_data(segmentation)
        assert dyn + "hasSegmentSignTolerance" not in data
        assert OV.zeros_kept(data, OV.SEGMENTATION_SETTINGS)[dyn + "hasSegmentSignTolerance"] == 0.0


# ============================================================================
# validate_form_data (required-fields tripwire)
# ============================================================================

class TestValidateFormData:

    def _form(self, qtbot):
        form = _make_form_widget(qtbot, {
            "dyn:hasShown": QLineEdit(""),
            "dyn:hasHidden": QLineEdit(""),
        })
        for field in form.form_fields.values():
            field.required = True
        return form

    def test_empty_required_field_is_flagged(self, handler, qtbot):
        errors = handler.validate_form_data(self._form(qtbot))
        assert set(errors) == {"dyn:hasShown", "dyn:hasHidden"}

    def test_field_a_rule_hid_is_not_required(self, handler, qtbot):
        """A rule-hidden field is never saved, so it cannot be required
        (it used to block the save of a form the user could not fix)."""
        form = self._form(qtbot)
        form.form_fields["dyn:hasHidden"].widget.setVisible(False)
        assert set(handler.validate_form_data(form)) == {"dyn:hasShown"}

    def test_form_not_on_screen_is_still_checked(self, handler, qtbot):
        """Only the explicit (rule) hide counts, not on-screen visibility."""
        form = self._form(qtbot)
        form.hide()
        assert set(handler.validate_form_data(form)) == {"dyn:hasShown", "dyn:hasHidden"}


# ============================================================================
# populate_form_data
# ============================================================================

class TestPopulateFormData:

    def test_pushes_values_into_widgets(self, handler, qtbot):
        form = _make_form_widget(qtbot, {
            "dyn:hasFoo": QLineEdit(),
            "dyn:hasBar": QLineEdit(),
        })
        handler.populate_form_data(form, {
            "dyn:hasFoo": "alpha",
            "dyn:hasBar": "beta",
        })
        assert form.form_fields["dyn:hasFoo"].widget.text() == "alpha"
        assert form.form_fields["dyn:hasBar"].widget.text() == "beta"

    def test_unknown_uri_does_not_raise(self, handler, qtbot):
        form = _make_form_widget(qtbot, {
            "dyn:hasFoo": QLineEdit(),
        })
        # Includes a URI the form doesn't have a field for — must be skipped
        # silently, not raised
        handler.populate_form_data(form, {
            "dyn:hasFoo": "alpha",
            "dyn:hasUnknown": "anything",
        })
        assert form.form_fields["dyn:hasFoo"].widget.text() == "alpha"

    def test_empty_payload_no_op(self, handler, qtbot):
        form = _make_form_widget(qtbot, {
            "dyn:hasFoo": QLineEdit("existing"),
        })
        handler.populate_form_data(form, {})
        # Existing value unchanged
        assert form.form_fields["dyn:hasFoo"].widget.text() == "existing"


# ============================================================================
# Measurement widgets — point value and bounds corridor
# ============================================================================

_MEGA_PA = "http://qudt.org/vocab/unit/MegaPA"
_PA = "http://qudt.org/vocab/unit/PA"


def _measurement(qtbot, kind: str):
    from types import SimpleNamespace

    from dynamat.gui.widgets.base.bounds_quantity_value_widget import (
        BoundsQuantityValueWidget,
    )
    from dynamat.gui.widgets.base.quantity_value_widget import (
        QuantityValueWidget,
    )
    cls = BoundsQuantityValueWidget if kind == "corridor" else QuantityValueWidget
    w = cls(
        default_unit=_MEGA_PA,
        available_units=[
            SimpleNamespace(symbol="MPa", uri=_MEGA_PA),
            SimpleNamespace(symbol="Pa", uri=_PA),
        ],
        show_uncertainty=True,
    )
    w.setMaximum(1e6)
    qtbot.addWidget(w)
    return w


def _payload(kind: str) -> dict:
    if kind == "corridor":
        return {"lower_bound": 150.0, "upper_bound": 650.0, "unit": _PA}
    return {"value": 150.0, "unit": _PA, "uncertainty": 2.5}


@pytest.mark.parametrize("kind", ["point", "corridor"])
class TestMeasurementWidgets:

    def test_get_returns_whole_getdata_dict(self, handler, qtbot, kind):
        w = _measurement(qtbot, kind)
        w.setData(_payload(kind))
        assert handler.get_widget_value(w) == w.getData()

    def test_dict_write_round_trips(self, handler, qtbot, kind):
        source = _measurement(qtbot, kind)
        source.setData(_payload(kind))
        target = _measurement(qtbot, kind)
        assert handler.set_widget_value(target, source.getData()) is True
        assert target.getData() == source.getData()

    def test_reset_calls_clear(self, handler, qtbot, kind):
        w = _measurement(qtbot, kind)
        w.setData(_payload(kind))
        assert handler.reset_widget_value(w) is True
        fresh = _measurement(qtbot, kind)
        fresh.clear()
        assert w.getData() == fresh.getData()


class TestMeasurementScalarWrite:

    def test_point_value_accepts_scalar(self, handler, qtbot):
        w = _measurement(qtbot, "point")
        assert handler.set_widget_value(w, 7.5) is True
        assert w.getValue() == 7.5

    def test_corridor_refuses_scalar(self, handler, qtbot):
        w = _measurement(qtbot, "corridor")
        before = w.getData()
        assert handler.set_widget_value(w, 7.5) is False
        assert w.getData() == before


class TestJCParameterBoundsForm:
    """Real-ontology probe: the catalog-editor bounds form."""

    def test_corridors_round_trip_through_the_form(
        self, handler, qtbot, ontology_manager,
    ):
        from dynamat.gui.core.form_manager import FormManager
        from dynamat.gui.widgets.base.bounds_quantity_value_widget import (
            BoundsQuantityValueWidget,
        )
        form = FormManager(ontology_manager).create_form(
            str(ontology_manager.DYN.JCParameterBounds)
        )
        qtbot.addWidget(form)
        corridors = {
            uri: field.widget
            for uri, field in form.form_fields.items()
            if isinstance(field.widget, BoundsQuantityValueWidget)
        }
        assert len(corridors) == 5  # A, B, n, C, m

        payload = {
            uri: {"lower_bound": 0.25 + i, "upper_bound": 2.0 + i}
            for i, uri in enumerate(corridors)
        }
        handler.populate_form_data(form, payload)
        extracted = handler.extract_form_data(form, ignore_visibility=True)
        for uri, expected in payload.items():
            got = extracted[uri]
            assert got["pattern"] == "bounds"
            assert (got["lower_bound"], got["upper_bound"]) == (
                expected["lower_bound"], expected["upper_bound"],
            )
