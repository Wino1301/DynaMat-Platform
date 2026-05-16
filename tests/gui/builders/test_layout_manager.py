"""Unit tests for dynamat.gui.builders.layout_manager.

Two surfaces:
- Pure-function helpers (``format_group_name``, ``format_property_name``,
  ``sort_properties_by_display_order``, ``get_group_display_order``,
  ``build_field_label_text``, ``make_error_label``) — no Qt needed
  except for ``make_error_label`` which returns a styled QLabel.
- ``LayoutManager`` class methods (``create_grouped_form``,
  ``create_simple_form``, ``create_two_column_form``,
  ``create_tabbed_form``) — exercised via qtbot.

Validates that:
- ``format_group_name`` handles every documented input shape including
  the empty-string -> "General" fallback.
- ``format_property_name`` strips the ``has`` prefix, splits camelCase,
  and returns "Unknown" on empty input.
- ``sort_properties_by_display_order`` is a stable sort by display_order
  with ``None`` orders pushed to the end.
- ``get_group_display_order`` sorts by minimum ``group_order`` across
  each group's properties with alphabetical tiebreaking.
- ``build_field_label_text`` appends "* " for required properties and
  uses ``display_name`` -> formatted name fallback chain.
- ``make_error_label`` returns a QLabel carrying the documented
  empty-form attribute shape (``form_fields={}``, ``groups_created=0``,
  ``widgets_added=0``).
- ``LayoutManager`` produces widgets carrying the same three attributes
  for every entry point + the form fields surface.
"""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import (
    QGroupBox, QLabel, QLineEdit, QTabWidget, QWidget,
)

from dynamat.gui.builders.layout_manager import (
    LayoutManager,
    build_field_label_text,
    format_group_name,
    format_property_name,
    get_group_display_order,
    make_error_label,
    sort_properties_by_display_order,
)
from dynamat.ontology import PropertyMetadata


# ============================================================================
# Property factory
# ============================================================================

def _make_prop(
    name: str = "hasFoo",
    form_group: str = "G",
    display_order: int | None = 1,
    group_order: int | None = 1,
    is_required: bool = False,
    display_name: str = "",
) -> PropertyMetadata:
    return PropertyMetadata(
        uri=f"http://example.org#{name}",
        name=name,
        display_name=display_name,
        form_group=form_group,
        display_order=display_order if display_order is not None else 0,
        group_order=group_order,
        data_type="string",
        is_functional=True,
        is_required=is_required,
        valid_values=[],
        default_unit=None,
        range_class=None,
        domain_class="dyn:Specimen",
        description="",
    )


# ============================================================================
# format_group_name
# ============================================================================

class TestFormatGroupName:

    def test_camelcase(self):
        assert format_group_name("TestGroup") == "Test Group"

    def test_underscore(self):
        assert format_group_name("test_group") == "Test Group"

    def test_camelcase_lower_first(self):
        assert format_group_name("testGroup") == "Test Group"

    def test_hyphen(self):
        assert format_group_name("test-group") == "Test Group"

    def test_empty_returns_general(self):
        assert format_group_name("") == "General"

    def test_none_returns_general(self):
        """``not group_name`` covers both empty string and None."""
        assert format_group_name(None) == "General"


# ============================================================================
# format_property_name
# ============================================================================

class TestFormatPropertyName:

    def test_has_prefix_stripped(self):
        assert format_property_name("hasOriginalLength") == "Original Length"

    def test_no_prefix_camelcase_split(self):
        assert format_property_name("originalLength") == "Original Length"

    def test_three_char_has_not_stripped(self):
        """``has`` alone (exactly 3 chars) is not stripped — preserves
        the literal property name."""
        assert format_property_name("has") == "Has"

    def test_empty_returns_unknown(self):
        assert format_property_name("") == "Unknown"

    def test_none_returns_unknown(self):
        assert format_property_name(None) == "Unknown"


# ============================================================================
# sort_properties_by_display_order
# ============================================================================

class TestSortPropertiesByDisplayOrder:

    def test_sorts_ascending(self):
        props = [
            _make_prop(name="b", display_order=2),
            _make_prop(name="a", display_order=1),
            _make_prop(name="c", display_order=3),
        ]
        sorted_props = sort_properties_by_display_order(props)
        assert [p.name for p in sorted_props] == ["a", "b", "c"]

    def test_returns_new_list(self):
        """Source list isn't mutated."""
        props = [_make_prop(name="b", display_order=2)]
        original_order = list(props)
        sort_properties_by_display_order(props)
        assert props == original_order

    def test_stable_sort_within_same_order(self):
        """When display_order ties, original order is preserved."""
        props = [
            _make_prop(name="a", display_order=1),
            _make_prop(name="b", display_order=1),
            _make_prop(name="c", display_order=1),
        ]
        result = sort_properties_by_display_order(props)
        assert [p.name for p in result] == ["a", "b", "c"]


# ============================================================================
# get_group_display_order
# ============================================================================

class TestGetGroupDisplayOrder:

    def test_sorts_by_minimum_group_order(self):
        form_groups = {
            "A": [_make_prop(name="a1", group_order=10)],
            "B": [_make_prop(name="b1", group_order=5)],
            "C": [_make_prop(name="c1", group_order=20)],
        }
        order = get_group_display_order(form_groups)
        assert order == ["B", "A", "C"]

    def test_empty_groups_sort_last(self):
        form_groups = {
            "A": [_make_prop(name="a1", group_order=10)],
            "Empty": [],
        }
        order = get_group_display_order(form_groups)
        assert order == ["A", "Empty"]

    def test_alphabetical_tiebreak(self):
        """Same group_order → tie broken alphabetically (case-insensitive)."""
        form_groups = {
            "Beta": [_make_prop(name="b", group_order=5)],
            "alpha": [_make_prop(name="a", group_order=5)],
        }
        order = get_group_display_order(form_groups)
        # alpha (lowercase 'a' < 'b' case-insensitively)
        assert order == ["alpha", "Beta"]

    def test_minimum_across_multiple_props(self):
        """Minimum group_order across a group's properties pulls the
        group forward."""
        form_groups = {
            "A": [
                _make_prop(name="a1", group_order=100),
                _make_prop(name="a2", group_order=1),  # min in A
            ],
            "B": [_make_prop(name="b1", group_order=50)],
        }
        order = get_group_display_order(form_groups)
        # A's min is 1 → first
        assert order == ["A", "B"]


# ============================================================================
# build_field_label_text
# ============================================================================

class TestBuildFieldLabelText:

    def test_uses_display_name(self):
        prop = _make_prop(name="hasFoo", display_name="Foo Bar")
        assert build_field_label_text(prop) == "Foo Bar"

    def test_required_appends_asterisk(self):
        prop = _make_prop(name="hasFoo", display_name="Foo", is_required=True)
        assert build_field_label_text(prop) == "Foo *"

    def test_fallback_to_formatted_name(self):
        """When display_name is empty, the formatted property name
        (via format_property_name) is used. PropertyMetadata
        ``__post_init__`` back-fills display_name from name so the
        fallback is rarely hit via the normal construction path —
        this test confirms the chain still produces the right output."""
        prop = _make_prop(name="hasOriginalLength")
        # display_name back-filled to "Original Length" by __post_init__
        assert build_field_label_text(prop) == "Original Length"

    def test_fallback_fires_when_display_name_bypassed(self):
        """Force the fallback path by overwriting display_name to empty
        AFTER construction (bypassing __post_init__'s back-fill). Pins
        that the chain reaches format_property_name without raising.

        Regression guard: before the gui/builders pass, the chain was
        ``prop.display_name or prop.label or format_property_name(...)``
        — the middle step raised AttributeError because PropertyMetadata
        has no ``label`` attribute. The bug was unreachable through
        normal construction (display_name back-fill short-circuits) but
        this test pins that the fallback path itself works cleanly."""
        prop = _make_prop(name="hasOriginalLength")
        prop.display_name = ""  # bypass the post-init back-fill
        # Must not raise, must reach format_property_name
        assert build_field_label_text(prop) == "Original Length"

    def test_fallback_with_required_still_appends_asterisk(self):
        """The asterisk-suffix logic runs after the label resolution
        chain — applies whether the label came from display_name or
        from the formatted-name fallback."""
        prop = _make_prop(name="hasOriginalLength", is_required=True)
        prop.display_name = ""
        assert build_field_label_text(prop) == "Original Length *"


# ============================================================================
# make_error_label
# ============================================================================

class TestMakeErrorLabel:

    def test_returns_qlabel(self, qtbot):
        label = make_error_label("Error message")
        qtbot.addWidget(label)
        assert isinstance(label, QLabel)

    def test_text_is_the_message(self, qtbot):
        label = make_error_label("Error message")
        qtbot.addWidget(label)
        assert label.text() == "Error message"

    def test_carries_empty_form_fields_attribute(self, qtbot):
        label = make_error_label("err")
        qtbot.addWidget(label)
        assert label.form_fields == {}

    def test_carries_zero_groups_created(self, qtbot):
        label = make_error_label("err")
        qtbot.addWidget(label)
        assert label.groups_created == 0

    def test_carries_zero_widgets_added(self, qtbot):
        label = make_error_label("err")
        qtbot.addWidget(label)
        assert label.widgets_added == 0


# ============================================================================
# LayoutManager.create_grouped_form
# ============================================================================

@pytest.fixture
def lm() -> LayoutManager:
    return LayoutManager()


def _two_widgets(qtbot) -> tuple[list[PropertyMetadata], dict[str, QWidget]]:
    """Two simple QLineEdits keyed by property URI."""
    p1 = _make_prop(name="hasA", display_name="A")
    p2 = _make_prop(name="hasB", display_name="B")
    w1, w2 = QLineEdit(), QLineEdit()
    qtbot.addWidget(w1)
    qtbot.addWidget(w2)
    return [p1, p2], {p1.uri: w1, p2.uri: w2}


class TestCreateGroupedForm:

    def test_returns_qwidget(self, lm, qtbot):
        props, widgets = _two_widgets(qtbot)
        form_groups = {"GroupA": props}
        form = lm.create_grouped_form(form_groups, widgets)
        qtbot.addWidget(form)
        assert isinstance(form, QWidget)

    def test_attaches_form_fields_dict(self, lm, qtbot):
        props, widgets = _two_widgets(qtbot)
        form = lm.create_grouped_form({"GroupA": props}, widgets)
        qtbot.addWidget(form)
        assert isinstance(form.form_fields, dict)
        assert set(form.form_fields) == {p.uri for p in props}

    def test_attaches_groups_created_counter(self, lm, qtbot):
        props, widgets = _two_widgets(qtbot)
        form = lm.create_grouped_form({"GroupA": props}, widgets)
        qtbot.addWidget(form)
        assert form.groups_created == 1

    def test_attaches_widgets_added_counter(self, lm, qtbot):
        props, widgets = _two_widgets(qtbot)
        form = lm.create_grouped_form({"GroupA": props}, widgets)
        qtbot.addWidget(form)
        assert form.widgets_added == 2

    def test_creates_qgroupbox_per_non_empty_group(self, lm, qtbot):
        props, widgets = _two_widgets(qtbot)
        form_groups = {
            "GroupA": props,
            "EmptyGroup": [],
        }
        form = lm.create_grouped_form(form_groups, widgets)
        qtbot.addWidget(form)
        # Only the non-empty group materialises
        groupboxes = form.findChildren(QGroupBox)
        assert len(groupboxes) == 1


# ============================================================================
# LayoutManager.create_simple_form + create_two_column_form
# ============================================================================

class TestCreateSimpleForm:

    def test_attaches_form_widget_contract(self, lm, qtbot):
        props, widgets = _two_widgets(qtbot)
        form = lm.create_simple_form(props, widgets)
        qtbot.addWidget(form)
        assert isinstance(form.form_fields, dict)
        assert hasattr(form, "groups_created")
        assert hasattr(form, "widgets_added")
        assert form.widgets_added == 2


class TestCreateTwoColumnForm:

    def test_returns_widget_with_contract(self, lm, qtbot):
        props, widgets = _two_widgets(qtbot)
        form_groups = {"GroupA": props}
        form = lm.create_two_column_form(form_groups, widgets)
        qtbot.addWidget(form)
        assert isinstance(form.form_fields, dict)
        assert form.widgets_added > 0


# ============================================================================
# LayoutManager.create_tabbed_form
# ============================================================================

class TestCreateTabbedForm:

    def test_returns_qtabwidget(self, lm, qtbot):
        """The tabbed form IS the QTabWidget itself (not a wrapper)."""
        props_a = [_make_prop(name="a1", display_name="A1")]
        props_b = [_make_prop(name="b1", display_name="B1")]
        wa = QLineEdit(); wb = QLineEdit()
        qtbot.addWidget(wa); qtbot.addWidget(wb)
        form_groups = {"GroupA": props_a, "GroupB": props_b}
        widgets = {props_a[0].uri: wa, props_b[0].uri: wb}
        form = lm.create_tabbed_form(form_groups, widgets)
        qtbot.addWidget(form)
        assert isinstance(form, QTabWidget)
        # One tab per non-empty group
        assert form.count() == 2

    def test_tabbed_form_carries_contract_attributes(self, lm, qtbot):
        props_a = [_make_prop(name="a1", display_name="A1")]
        wa = QLineEdit()
        qtbot.addWidget(wa)
        form = lm.create_tabbed_form(
            {"GroupA": props_a}, {props_a[0].uri: wa},
        )
        qtbot.addWidget(form)
        assert isinstance(form.form_fields, dict)
        assert hasattr(form, "groups_created")
        assert hasattr(form, "widgets_added")
        assert form.widgets_added == 1

    def test_empty_groups_skipped_in_tabs(self, lm, qtbot):
        """Empty groups don't produce a tab — matches grouped-form behavior."""
        props_a = [_make_prop(name="a1", display_name="A1")]
        wa = QLineEdit()
        qtbot.addWidget(wa)
        form_groups = {
            "GroupA": props_a,
            "EmptyGroup": [],
        }
        form = lm.create_tabbed_form(form_groups, {props_a[0].uri: wa})
        qtbot.addWidget(form)
        # Only one tab — EmptyGroup was skipped
        assert form.count() == 1
