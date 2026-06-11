"""Unit tests for dynamat.gui.core.widget_factory.

widget_factory produces PyQt6 widgets from ontology PropertyMetadata.
Tests split into two halves:
(a) Pure-logic — ``resolve_widget_type`` priority chain — no Qt needed.
(b) Factory behaviour — exercises the dispatch + widget construction
    via the ``qtbot`` fixture from pytest-qt so the widgets get a
    QApplication and proper teardown.

Validates that:
- ``resolve_widget_type`` follows the documented priority chain in
  every branch (read-only string -> label, compatible_units ->
  unit_value, object property branches, suggested-widget fallback).
- ``WidgetFactory`` construction wires the ontology manager and
  initialises every creator entry + zeroed counters.
- ``create_widget`` returns the right Qt widget type per metadata.
- ``_apply_common_properties`` honours ``is_read_only`` for each
  widget shape (setReadOnly / QLabel native / QComboBox no-focus).
- ``create_widgets_for_properties`` parents widgets to the supplied
  parent and never raises (errors produce styled error labels).
- ``get_statistics`` returns the four documented top-level sections
  with the right shape.
- ``get_widget_type_coverage`` mirrors the creation counter.
"""

from __future__ import annotations

import pytest

from dynamat.ontology import PropertyMetadata
from dynamat.ontology.schema.metadata import UnitInfo
from dynamat.gui.core.widget_factory import (
    WidgetFactory,
    resolve_widget_type,
)


# ============================================================================
# PropertyMetadata builder
# ============================================================================

def _make_property(
    name: str = "hasTestProp",
    data_type: str = "string",
    is_required: bool = False,
    is_read_only: bool = False,
    is_functional: bool = True,
    valid_values=None,
    default_unit=None,
    range_class=None,
    domain_class: str = "dyn:Specimen",
    description: str = "",
    widget_type=None,
    compatible_units=None,
    is_measurement_property: bool = False,
    quantity_kind=None,
) -> PropertyMetadata:
    return PropertyMetadata(
        uri=f"https://dynamat.utep.edu/ontology#{name}",
        name=name,
        display_name="",
        form_group="Geometry",
        display_order=1,
        data_type=data_type,
        is_functional=is_functional,
        is_required=is_required,
        valid_values=valid_values or [],
        default_unit=default_unit,
        range_class=range_class,
        domain_class=domain_class,
        description=description,
        widget_type=widget_type,
        is_read_only=is_read_only,
        quantity_kind=quantity_kind,
        compatible_units=compatible_units or [],
        is_measurement_property=is_measurement_property,
    )


def _unit_info(symbol: str = "mm", uri: str = "unit:MilliM") -> UnitInfo:
    return UnitInfo(
        symbol=symbol, uri=uri, name="Millimeter",
        quantity_kind="qkdv:Length", is_default=True,
    )


# ============================================================================
# Pure-logic: resolve_widget_type priority chain
# ============================================================================

class TestResolveWidgetType:
    """The 5-step priority chain in widget_factory.resolve_widget_type."""

    def test_read_only_string_resolves_to_label(self):
        prop = _make_property(data_type="string", is_read_only=True)
        widget_type, path = resolve_widget_type(prop)
        assert widget_type == "label"
        assert "read_only_string" in path

    def test_compatible_units_resolves_to_unit_value(self):
        prop = _make_property(
            data_type="double",
            compatible_units=[_unit_info()],
            is_measurement_property=True,
        )
        widget_type, path = resolve_widget_type(prop)
        assert widget_type == "unit_value"

    def test_object_with_range_functional_resolves_to_object_combo(self):
        prop = _make_property(
            data_type="object", is_functional=True,
            range_class="dyn:Material",
        )
        widget_type, path = resolve_widget_type(prop)
        assert widget_type == "object_combo"

    def test_object_with_range_non_functional_resolves_to_multi_select(self):
        prop = _make_property(
            data_type="object", is_functional=False,
            range_class="dyn:Tag",
        )
        widget_type, path = resolve_widget_type(prop)
        assert widget_type == "object_multi_select"

    def test_object_without_range_resolves_to_combo(self):
        prop = _make_property(
            data_type="object", is_functional=True, range_class=None,
        )
        widget_type, path = resolve_widget_type(prop)
        assert widget_type == "combo"

    def test_string_falls_through_to_suggested_line_edit(self):
        """A plain string property with no read-only flag falls through
        to ``suggested_widget_type``, which defaults to ``line_edit``."""
        prop = _make_property(data_type="string")
        widget_type, path = resolve_widget_type(prop)
        assert widget_type == "line_edit"
        assert path.startswith("suggested->")

    def test_integer_falls_through_to_spinbox(self):
        prop = _make_property(data_type="integer")
        widget_type, _ = resolve_widget_type(prop)
        assert widget_type == "spinbox"

    def test_double_falls_through_to_double_spinbox(self):
        prop = _make_property(data_type="double")
        widget_type, _ = resolve_widget_type(prop)
        assert widget_type == "double_spinbox"

    def test_boolean_falls_through_to_checkbox(self):
        prop = _make_property(data_type="boolean")
        widget_type, _ = resolve_widget_type(prop)
        assert widget_type == "checkbox"

    def test_date_falls_through_to_date(self):
        prop = _make_property(data_type="date")
        widget_type, _ = resolve_widget_type(prop)
        assert widget_type == "date"

    def test_compatible_units_wins_over_data_type(self):
        """Even with data_type=integer, compatible_units pulls the
        property into unit_value land (step 2 beats step 5)."""
        prop = _make_property(
            data_type="integer", compatible_units=[_unit_info()],
        )
        widget_type, _ = resolve_widget_type(prop)
        assert widget_type == "unit_value"

    def test_read_only_string_wins_over_compatible_units(self):
        """Step 1 (read-only string -> label) beats step 2 in priority."""
        prop = _make_property(
            data_type="string", is_read_only=True,
            compatible_units=[_unit_info()],
        )
        widget_type, _ = resolve_widget_type(prop)
        assert widget_type == "label"


# ============================================================================
# Factory construction
# ============================================================================

class TestFactoryConstruction:

    def test_stores_ontology_manager(self, ontology_manager):
        factory = WidgetFactory(ontology_manager)
        assert factory.ontology_manager is ontology_manager

    def test_widget_creators_table_has_every_documented_type(self, ontology_manager):
        factory = WidgetFactory(ontology_manager)
        expected = {
            "label", "line_edit", "text_area", "combo", "object_combo",
            "object_multi_select", "spinbox", "double_spinbox",
            "checkbox", "date", "unit_value", "specimen_id",
        }
        assert set(factory.widget_creators) == expected

    def test_starts_with_zero_counters(self, ontology_manager):
        factory = WidgetFactory(ontology_manager)
        assert len(factory._widget_creation_counts) == 0
        assert len(factory._widget_type_determinations) == 0
        assert len(factory._creation_errors) == 0


# ============================================================================
# create_widget — produces correct Qt widget types
# ============================================================================

class TestCreateWidget:
    """The factory dispatches to the right Qt class per resolved type.
    All tests use qtbot to ensure widgets get a QApplication."""

    @pytest.fixture
    def factory(self, ontology_manager):
        return WidgetFactory(ontology_manager)

    def test_creates_qlineedit_for_string(self, factory, qtbot):
        from PyQt6.QtWidgets import QLineEdit
        widget = factory.create_widget(_make_property(data_type="string"))
        qtbot.addWidget(widget)
        assert isinstance(widget, QLineEdit)

    def test_creates_qspinbox_for_integer(self, factory, qtbot):
        from PyQt6.QtWidgets import QSpinBox
        widget = factory.create_widget(_make_property(data_type="integer"))
        qtbot.addWidget(widget)
        assert isinstance(widget, QSpinBox)

    def test_creates_qdoublespinbox_for_double(self, factory, qtbot):
        from PyQt6.QtWidgets import QDoubleSpinBox
        widget = factory.create_widget(_make_property(data_type="double"))
        qtbot.addWidget(widget)
        assert isinstance(widget, QDoubleSpinBox)

    def test_creates_qcheckbox_for_boolean(self, factory, qtbot):
        from PyQt6.QtWidgets import QCheckBox
        widget = factory.create_widget(_make_property(data_type="boolean"))
        qtbot.addWidget(widget)
        assert isinstance(widget, QCheckBox)

    def test_creates_qdateedit_for_date(self, factory, qtbot):
        from PyQt6.QtWidgets import QDateEdit
        widget = factory.create_widget(_make_property(data_type="date"))
        qtbot.addWidget(widget)
        assert isinstance(widget, QDateEdit)

    def test_creates_qcombobox_for_enum_string(self, factory, qtbot):
        from PyQt6.QtWidgets import QComboBox
        widget = factory.create_widget(
            _make_property(data_type="string", valid_values=["a", "b", "c"]),
        )
        qtbot.addWidget(widget)
        assert isinstance(widget, QComboBox)
        # Enum values populated
        items = [widget.itemText(i) for i in range(widget.count())]
        assert "a" in items and "b" in items and "c" in items

    def test_creates_qtextedit_for_note(self, factory, qtbot):
        from PyQt6.QtWidgets import QTextEdit
        widget = factory.create_widget(
            _make_property(data_type="string", description="Free-form NOTE field"),
        )
        qtbot.addWidget(widget)
        assert isinstance(widget, QTextEdit)

    def test_creates_qlabel_for_read_only_string(self, factory, qtbot):
        from PyQt6.QtWidgets import QLabel
        widget = factory.create_widget(
            _make_property(data_type="string", is_read_only=True),
        )
        qtbot.addWidget(widget)
        assert isinstance(widget, QLabel)

    def test_counter_increments_on_creation(self, factory, qtbot):
        widget = factory.create_widget(_make_property(data_type="string"))
        qtbot.addWidget(widget)
        assert factory._widget_creation_counts["line_edit"] == 1

    def test_decision_path_counter_records_resolution(self, factory, qtbot):
        widget = factory.create_widget(_make_property(data_type="string"))
        qtbot.addWidget(widget)
        # The suggested->line_edit path fired
        assert any("suggested" in p for p in factory._widget_type_determinations)


# ============================================================================
# _apply_common_properties — read-only + required-field styling
# ============================================================================

class TestApplyCommonProperties:
    """Cross-widget styling: minimum width, required-field border,
    read-only mode dispatched per widget shape."""

    @pytest.fixture
    def factory(self, ontology_manager):
        return WidgetFactory(ontology_manager)

    def test_required_adds_orange_border(self, factory, qtbot):
        widget = factory.create_widget(
            _make_property(data_type="string", is_required=True),
        )
        qtbot.addWidget(widget)
        # The styling string contains the orange border rule
        assert "orange" in widget.styleSheet()

    def test_not_required_no_border(self, factory, qtbot):
        widget = factory.create_widget(_make_property(data_type="string"))
        qtbot.addWidget(widget)
        assert "orange" not in widget.styleSheet()

    def test_read_only_lineedit_uses_setReadOnly(self, factory, qtbot):
        """A line_edit-class read-only field gets setReadOnly(True).
        (Note: a read-only STRING resolves to label, not line_edit;
        this test uses integer to land on QSpinBox which also supports
        setReadOnly.)"""
        from PyQt6.QtWidgets import QSpinBox
        widget = factory.create_widget(
            _make_property(data_type="integer", is_read_only=True),
        )
        qtbot.addWidget(widget)
        assert isinstance(widget, QSpinBox)
        assert widget.isReadOnly() is True

    def test_minimum_width_applied(self, factory, qtbot):
        widget = factory.create_widget(_make_property(data_type="string"))
        qtbot.addWidget(widget)
        assert widget.minimumWidth() == 120


# ============================================================================
# create_widgets_for_properties — bulk + parenting
# ============================================================================

class TestCreateWidgetsForProperties:

    @pytest.fixture
    def factory(self, ontology_manager):
        return WidgetFactory(ontology_manager)

    def test_returns_dict_keyed_by_uri(self, factory, qtbot):
        from PyQt6.QtWidgets import QWidget
        parent = QWidget()
        qtbot.addWidget(parent)
        props = [
            _make_property(name="a", data_type="string"),
            _make_property(name="b", data_type="integer"),
        ]
        widgets = factory.create_widgets_for_properties(props, parent=parent)
        assert set(widgets) == {p.uri for p in props}

    def test_widgets_parented_when_parent_supplied(self, factory, qtbot):
        from PyQt6.QtWidgets import QWidget
        parent = QWidget()
        qtbot.addWidget(parent)
        widgets = factory.create_widgets_for_properties(
            [_make_property(name="a", data_type="string")], parent=parent,
        )
        widget = list(widgets.values())[0]
        assert widget.parent() is parent

    def test_no_parent_still_works(self, factory, qtbot):
        """Parent is optional — widgets are returned without a parent."""
        widgets = factory.create_widgets_for_properties(
            [_make_property(name="a", data_type="string")],
        )
        widget = list(widgets.values())[0]
        qtbot.addWidget(widget)
        assert widget.parent() is None

    def test_empty_input_returns_empty_dict(self, factory):
        assert factory.create_widgets_for_properties([]) == {}


# ============================================================================
# get_statistics + get_widget_type_coverage
# ============================================================================

class TestGetStatistics:

    @pytest.fixture
    def factory(self, ontology_manager):
        return WidgetFactory(ontology_manager)

    def test_top_level_keys_exact(self, factory):
        stats = factory.get_statistics()
        assert set(stats) == {"configuration", "execution", "health", "errors"}

    def test_configuration_carries_widget_types(self, factory):
        stats = factory.get_statistics()
        cfg = stats["configuration"]
        assert "available_widget_types" in cfg
        assert "unit_value" in cfg["available_widget_types"]
        assert cfg["ontology_manager_connected"] is True

    def test_execution_section_after_creations(self, factory, qtbot):
        for dt in ("string", "integer", "double"):
            widget = factory.create_widget(_make_property(data_type=dt))
            qtbot.addWidget(widget)
        stats = factory.get_statistics()
        ex = stats["execution"]
        assert ex["total_widgets"] == 3
        assert ex["widgets_created"]["line_edit"] == 1
        assert ex["widgets_created"]["spinbox"] == 1
        assert ex["widgets_created"]["double_spinbox"] == 1

    def test_health_combo_rate_bounded_zero_to_one(self, factory):
        stats = factory.get_statistics()
        assert 0.0 <= stats["health"]["combo_success_rate"] <= 1.0


class TestGetWidgetTypeCoverage:

    @pytest.fixture
    def factory(self, ontology_manager):
        return WidgetFactory(ontology_manager)

    def test_empty_before_creations(self, factory):
        assert factory.get_widget_type_coverage() == {}

    def test_mirrors_counter_after_creations(self, factory, qtbot):
        for _ in range(2):
            widget = factory.create_widget(_make_property(data_type="string"))
            qtbot.addWidget(widget)
        widget = factory.create_widget(_make_property(data_type="boolean"))
        qtbot.addWidget(widget)
        coverage = factory.get_widget_type_coverage()
        assert coverage["line_edit"] == 2
        assert coverage["checkbox"] == 1
