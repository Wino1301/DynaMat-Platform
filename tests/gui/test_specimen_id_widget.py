"""
Tests for :class:`dynamat.gui.widgets.base.specimen_id_widget.SpecimenIDWidget`
and its resolution through the widget factory.

Covers the parse / compose / lock contract of the editable specimen-ID
field (fixed prefix + sequence spin box) and that a property carrying
``dyn:hasWidgetType "specimen_id"`` resolves to the ``specimen_id`` widget
type rather than a read-only label.
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.base.specimen_id_widget import SpecimenIDWidget
from dynamat.gui.core.widget_factory import resolve_widget_type


class TestSetAndCompose:
    def test_parse_simple_code(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-0045")
        assert w.prefix_label.text() == "DYNML-A356-"
        assert w.sequence_spinbox.value() == 45
        assert w.getData() == "DYNML-A356-0045"

    def test_parse_composite_code_splits_on_last_hyphen(self, qtbot):
        # Material codes contain digits AND hyphenated parts — the sequence
        # is always the final segment.
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-SS316A356-0007")
        assert w.prefix_label.text() == "DYNML-SS316A356-"
        assert w.sequence_spinbox.value() == 7
        assert w.getData() == "DYNML-SS316A356-0007"

    def test_user_override_reflected_in_getdata(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-0045")
        w.sequence_spinbox.setValue(50)  # user edits the sequence
        assert w.getData() == "DYNML-A356-0050"

    def test_zero_padding_width(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-0001")
        w.sequence_spinbox.setValue(3)
        assert w.getData() == "DYNML-A356-0003"

    def test_empty_before_material(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        assert w.getData() == ""  # no prefix yet -> save validation catches it

    def test_clear_resets(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-0045")
        w.clear()
        assert w.getData() == ""

    def test_non_numeric_tail_treated_as_prefix(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-DRAFT")
        # whole string kept as prefix; getData still composes with sequence
        assert w.prefix_label.text() == "DYNML-A356-DRAFT"

    def test_out_of_range_sequence_clamped(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-99999")  # above max 9999
        assert w.sequence_spinbox.value() == 9999


class TestConfirmationBadge:
    def test_states_render_text(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_confirmation_state("confirmed")
        assert w.badge_label.text() == "confirmed"
        w.set_confirmation_state("contested")
        assert w.badge_label.text() == "ID taken"
        w.set_confirmation_state("none")
        assert w.badge_label.text() == ""

    def test_unknown_state_falls_back_to_none(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_confirmation_state("bogus")
        assert w.badge_label.text() == ""

    def test_editing_sequence_clears_badge(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-0001")
        w.set_confirmation_state("confirmed")
        w.sequence_spinbox.setValue(7)  # editing invalidates the claim
        assert w.badge_label.text() == ""

    def test_reassigning_id_clears_badge(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-0001")
        w.set_confirmation_state("confirmed")
        w.set_specimen_id("DYNML-SS316-0002")
        assert w.badge_label.text() == ""


class TestReadOnly:
    def test_set_read_only_locks_spinbox(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.setReadOnly(True)
        assert w.sequence_spinbox.isReadOnly() is True
        w.setReadOnly(False)
        assert w.sequence_spinbox.isReadOnly() is False

    def test_sequence_changed_signal(self, qtbot):
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-0001")
        with qtbot.waitSignal(w.sequenceChanged, timeout=1000):
            w.sequence_spinbox.setValue(12)


class TestFormDataHandlerRoundTrip:
    """The save-path extractor (FormDataHandler) must read the COMPOSED id.

    Regression: SpecimenIDWidget has a layout, so the compound-widget
    fallback read only the prefix label ('DYNML-A356-'), dropping the
    sequence and failing the SHACL DYNML-<code>-<4digits> pattern.
    """

    def test_get_widget_value_returns_composed_id(self, qtbot):
        from dynamat.gui.core.data_handler import FormDataHandler
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        w.set_specimen_id("DYNML-A356-0005")
        w.sequence_spinbox.setValue(42)
        handler = FormDataHandler()
        assert handler.get_widget_value(w) == "DYNML-A356-0042"

    def test_set_widget_value_round_trips(self, qtbot):
        from dynamat.gui.core.data_handler import FormDataHandler
        w = SpecimenIDWidget()
        qtbot.addWidget(w)
        handler = FormDataHandler()
        assert handler.set_widget_value(w, "DYNML-SS316-0009") is True
        assert w.getData() == "DYNML-SS316-0009"


class TestWidgetTypeResolution:
    def test_hasWidgetType_resolves_to_specimen_id(self):
        class _Prop:
            is_read_only = False
            data_type = "string"
            compatible_units = None
            range_class = None
            is_functional = True
            suggested_widget_type = "specimen_id"

        widget_type, _ = resolve_widget_type(_Prop())
        assert widget_type == "specimen_id"
