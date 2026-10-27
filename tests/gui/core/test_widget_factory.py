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
  initialises every creator entry, with no build report yet.
- ``create_widget`` returns the right Qt widget type per metadata.
- ``_apply_common_properties`` honours ``is_read_only`` for each
  widget shape (setReadOnly / QLabel native / QComboBox no-focus).
- ``create_widgets_for_properties`` parents widgets to the supplied
  parent and never raises (errors produce styled error labels).
- Every build yields a fresh ``WidgetBuildReport`` (``last_build``):
  one ``WidgetBuildRecord`` per property with requested vs created
  type, requested_by_type / created_by_type counts, mismatch detection
  (error label, degraded unit_value, unknown widget type), instance-
  query outcome (``success`` / ``empty`` / ``failed``, with the query
  stubbed so the outcome does not depend on the user-data catalog),
  reset between builds, and ``record_build`` joining.
  The report's own behaviour (landed check, summary formats, logging)
  is tested in isolation in ``test_widget_ledger.py``.
- ``get_statistics`` returns the four documented top-level sections,
  derived from the last build only, JSON-serialisable.
"""

from __future__ import annotations

import pytest

from dynamat.ontology import PropertyMetadata
from dynamat.ontology.schema.metadata import UnitInfo
from dynamat.gui.core.widget_factory import WidgetFactory, resolve_widget_type
from dynamat.gui.core.widget_ledger import WidgetBuildRecord, WidgetBuildReport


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


# DomainQueries.get_instances_of_class takes a full class URI (its
# documented contract); the schema layer always supplies range_class
# in that form, so population tests use it too.
_MATERIAL_CLASS = "https://dynamat.utep.edu/ontology#Material"
_DYN = "https://dynamat.utep.edu/ontology#"

# Two InstanceResult rows standing in for catalog materials.  The real
# ``dyn:Material`` individuals are user-data (gitignored, absent on CI),
# so object-combo population tests stub the query instead of reading them.
_STUB_MATERIALS = [
    {"uri": f"{_DYN}Al6061_T6", "name": "Al6061-T6", "label": ""},
    {"uri": f"{_DYN}SS316", "name": "SS316", "label": ""},
]


def _stub_instances(factory, monkeypatch, rows):
    """Make the factory's instance query return *rows* for any range class."""
    monkeypatch.setattr(
        factory.ontology_manager.domain_queries, "get_instances_of_class",
        lambda *args, **kwargs: list(rows),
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

    def test_starts_with_no_build_report(self, ontology_manager):
        factory = WidgetFactory(ontology_manager)
        assert factory.last_build is None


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

    @pytest.mark.parametrize("data_type", ["integer", "double"])
    def test_a_default_marks_the_spinbox_set(self, factory, qtbot, data_type):
        """A ``gui:hasDefaultValue`` is a value, 0 included (audit D2); no default is not."""
        from dynamat.gui.core.data_handler import is_value_set

        prop = _make_property(data_type=data_type)
        bare = factory.create_widget(prop)
        qtbot.addWidget(bare)
        assert not is_value_set(bare)
        prop.default_value = 0
        defaulted = factory.create_widget(prop)
        qtbot.addWidget(defaulted)
        assert defaulted.value() == 0 and is_value_set(defaulted)

    def test_a_measurement_default_fills_the_value(self, factory, qtbot):
        """A QV field's ``gui:hasDefaultValue`` opens the widget on it (the SHPB analysis settings, 2026-10-19)."""
        prop = _make_property(name="hasFrontThreshold", data_type="object", default_unit="unit:UNITLESS",
                              compatible_units=[_unit_info("-", "unit:UNITLESS")],
                              is_measurement_property=True)
        bare = factory.create_widget(prop)
        qtbot.addWidget(bare)
        assert bare.getValue() == 0
        prop.default_value = 0.08
        defaulted = factory.create_widget(prop)
        qtbot.addWidget(defaulted)
        assert defaulted.getValue() == pytest.approx(0.08)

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

    def test_single_create_is_its_own_one_record_build(self, factory, qtbot):
        widget = factory.create_widget(_make_property(data_type="string"))
        qtbot.addWidget(widget)
        report = factory.last_build
        assert report is not None
        assert report.total_widgets == 1
        assert report.created_by_type == {"line_edit": 1}

    def test_record_carries_decision_path(self, factory, qtbot):
        widget = factory.create_widget(_make_property(data_type="string"))
        qtbot.addWidget(widget)
        # The suggested->line_edit path fired
        assert factory.last_build.records[0].decision_path == "suggested->line_edit"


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
# Build ledger — WidgetBuildRecord / WidgetBuildReport
# ============================================================================

class TestBuildLedger:
    """How the factory fills each build's report (requested -> created).

    Report behaviour that needs no factory lives in test_widget_ledger.py.
    """

    @pytest.fixture
    def factory(self, ontology_manager):
        return WidgetFactory(ontology_manager)

    @pytest.fixture
    def parent(self, qtbot):
        from PyQt6.QtWidgets import QWidget
        widget = QWidget()
        qtbot.addWidget(widget)
        return widget

    def test_record_contents_for_a_clean_property(self, factory, parent):
        prop = _make_property(name="hasCount", data_type="integer")
        factory.create_widgets_for_properties([prop], parent=parent)
        assert factory.last_build.records == [
            WidgetBuildRecord(
                property_uri=prop.uri,
                property_name="hasCount",
                requested_type="spinbox",
                decision_path="suggested->spinbox",
                created_type="spinbox",
                created_class="QSpinBox",
                is_error=False,
                message=None,
                population=None,
            ),
        ]
        assert factory.last_build.mismatches == []

    def test_requested_and_created_by_type_counts(self, factory, parent):
        props = [
            _make_property(name="a", data_type="string"),
            _make_property(name="b", data_type="string"),
            _make_property(name="c", data_type="boolean"),
            _make_property(name="d", data_type="double", compatible_units=[_unit_info()]),
        ]
        factory.create_widgets_for_properties(props, parent=parent)
        report = factory.last_build
        assert report.total_widgets == 4
        assert report.requested_by_type == {"line_edit": 2, "checkbox": 1, "unit_value": 1}
        assert report.created_by_type == report.requested_by_type
        created_classes = {r.property_name: r.created_class for r in report.records}
        assert created_classes["d"] == "QuantityValueWidget"

    def test_creator_raising_is_recorded_as_error_mismatch(self, factory, parent, monkeypatch):
        def _boom(prop):
            raise RuntimeError("spinbox exploded")
        monkeypatch.setitem(factory.widget_creators, "spinbox", _boom)

        widgets = factory.create_widgets_for_properties(
            [_make_property(name="hasCount", data_type="integer"),
             _make_property(name="hasName", data_type="string")],
            parent=parent,
        )
        from PyQt6.QtWidgets import QLabel
        report = factory.last_build
        [record] = report.mismatches
        assert record.property_name == "hasCount"
        assert record.requested_type == "spinbox"
        assert record.created_type == "error"
        assert record.created_class == "QLabel"
        assert record.is_error is True
        assert "spinbox exploded" in record.message
        assert report.errors == [record]
        assert report.created_by_type == {"error": 1, "line_edit": 1}
        assert isinstance(widgets[record.property_uri], QLabel)

    def test_unit_value_without_units_degrades_to_double_spinbox(self, factory, parent):
        """Explicit ``unit_value`` with no compatible units: the QV creator
        raises and the degraded fallback builds a double spin box.  Before
        the ledger this fallback was silent; now it is a mismatch."""
        from PyQt6.QtWidgets import QDoubleSpinBox
        prop = _make_property(name="hasLen", data_type="double", widget_type="unit_value")
        widgets = factory.create_widgets_for_properties([prop], parent=parent)
        assert isinstance(widgets[prop.uri], QDoubleSpinBox)
        [record] = factory.last_build.records
        assert record.requested_type == "unit_value"
        assert record.created_type == "double_spinbox"
        assert record.is_error is False
        assert record.is_mismatch is True
        assert "no compatible units" in record.message

    def test_unknown_widget_type_falls_back_to_line_edit_as_mismatch(self, factory, parent):
        from PyQt6.QtWidgets import QLineEdit
        prop = _make_property(name="hasOdd", widget_type="no_such_widget")
        widgets = factory.create_widgets_for_properties([prop], parent=parent)
        assert isinstance(widgets[prop.uri], QLineEdit)
        [record] = factory.last_build.mismatches
        assert (record.requested_type, record.created_type) == ("no_such_widget", "line_edit")
        assert "no creator" in record.message

    def test_object_combo_records_population_success(self, factory, parent, monkeypatch):
        """A non-empty instance query is recorded as ``success``.

        The query is stubbed: the ledger classifies whatever the domain
        query returns, and the catalog materials that would make a real
        ``dyn:Material`` query non-empty live in the gitignored user-data
        tree, absent on CI.
        """
        _stub_instances(factory, monkeypatch, _STUB_MATERIALS)
        prop = _make_property(name="hasMaterial", data_type="object", range_class=_MATERIAL_CLASS)
        factory.create_widgets_for_properties([prop], parent=parent)
        [record] = factory.last_build.records
        assert record.created_type == "object_combo"
        assert record.population == "success"
        assert factory.last_build.population_counts == {"success": 1, "empty": 0, "failed": 0}
        assert factory.last_build.has_problems is False

    def test_object_combo_records_empty_population(self, factory, parent, monkeypatch):
        """An empty instance query is ``empty``: a combo with no choices,
        not a failure.  The widget is still the requested combo."""
        _stub_instances(factory, monkeypatch, [])
        prop = _make_property(name="hasMaterial", data_type="object", range_class=_MATERIAL_CLASS)
        factory.create_widgets_for_properties([prop], parent=parent)
        [record] = factory.last_build.records
        assert record.created_type == "object_combo"
        assert record.population == "empty"
        assert factory.last_build.population_counts == {"success": 0, "empty": 1, "failed": 0}
        assert factory.last_build.mismatches == []

    def test_failed_instance_query_is_a_problem(self, factory, parent, monkeypatch):
        def _raise(*args, **kwargs):
            raise RuntimeError("query down")
        monkeypatch.setattr(
            factory.ontology_manager.domain_queries, "get_instances_of_class", _raise,
        )
        prop = _make_property(name="hasMaterial", data_type="object", range_class=_MATERIAL_CLASS)
        factory.create_widgets_for_properties([prop], parent=parent)
        report = factory.last_build
        assert report.records[0].population == "failed"
        # The widget is still the requested combo (with an error placeholder).
        assert report.mismatches == []
        assert report.has_problems is True
        assert "instance query failed: hasMaterial" in report.problem_summary()

    def test_each_build_replaces_the_previous_report(self, factory, parent):
        factory.create_widgets_for_properties(
            [_make_property(name="a"), _make_property(name="b")], parent=parent,
        )
        first = factory.last_build
        factory.create_widgets_for_properties(
            [_make_property(name="c", data_type="boolean")], parent=parent,
        )
        assert factory.last_build is not first
        assert factory.last_build.total_widgets == 1
        assert factory.last_build.created_by_type == {"checkbox": 1}
        # The old report is untouched, not merged into.
        assert first.total_widgets == 2

    def test_record_build_groups_calls_and_joins_nested_builds(self, factory, qtbot):
        with factory.record_build("dyn:Specimen") as report:
            w1 = factory.create_widget(_make_property(name="a"))
            with factory.record_build("ignored") as inner:
                w2 = factory.create_widget(_make_property(name="b", data_type="boolean"))
            assert inner is report
            # Not published until the outermost block exits.
            assert factory.last_build is not report
        for w in (w1, w2):
            qtbot.addWidget(w)
        assert factory.last_build is report
        assert report.label == "dyn:Specimen"
        assert [r.property_name for r in report.records] == ["a", "b"]

    def test_empty_build(self, factory):
        assert factory.create_widgets_for_properties([]) == {}
        report = factory.last_build
        assert isinstance(report, WidgetBuildReport)
        assert report.total_widgets == 0
        assert report.summary() == "Widget build: requested 0 -> created 0 -> landed unchecked"


# ============================================================================
# get_statistics — STATISTICS_SPEC shape, derived from the last build
# ============================================================================

class TestGetStatistics:

    @pytest.fixture
    def factory(self, ontology_manager):
        return WidgetFactory(ontology_manager)

    @pytest.fixture
    def parent(self, qtbot):
        from PyQt6.QtWidgets import QWidget
        widget = QWidget()
        qtbot.addWidget(widget)
        return widget

    def test_top_level_keys_exact(self, factory):
        stats = factory.get_statistics()
        assert set(stats) == {"configuration", "execution", "health", "errors"}

    def test_configuration_carries_widget_types(self, factory):
        stats = factory.get_statistics()
        cfg = stats["configuration"]
        assert "available_widget_types" in cfg
        assert "unit_value" in cfg["available_widget_types"]
        assert cfg["ontology_manager_connected"] is True

    def test_zeroed_before_first_build(self, factory):
        stats = factory.get_statistics()
        assert stats["execution"]["total_widgets"] == 0
        assert stats["execution"]["total_landed"] is None
        assert stats["execution"]["created_by_type"] == {}
        assert stats["errors"] == {"total_errors": 0, "recent_errors": []}
        assert stats["health"]["build_consistent"] is True

    def test_execution_section_reflects_last_build_only(self, factory, parent, monkeypatch):
        factory.create_widgets_for_properties(
            [_make_property(name=f"old{i}") for i in range(5)], parent=parent,
        )

        def _boom(prop):
            raise RuntimeError("boom")
        monkeypatch.setitem(factory.widget_creators, "checkbox", _boom)
        with factory.record_build("dyn:Specimen") as report:
            factory.create_widgets_for_properties(
                [_make_property(name="s", data_type="string"),
                 _make_property(name="i", data_type="integer"),
                 _make_property(name="flag", data_type="boolean")],
                parent=parent,
            )
        report.reconcile_landed(parent)

        stats = factory.get_statistics()
        ex = stats["execution"]
        assert ex["build_label"] == "dyn:Specimen"
        assert ex["total_widgets"] == 3  # not 8: nothing accumulates
        assert ex["total_landed"] == 3
        assert ex["requested_by_type"] == {"line_edit": 1, "spinbox": 1, "checkbox": 1}
        assert ex["created_by_type"] == {"line_edit": 1, "spinbox": 1, "error": 1}
        assert ex["mismatches"] == [("flag", "checkbox", "error")]
        assert ex["not_landed"] == []
        assert stats["health"]["build_consistent"] is False
        assert stats["errors"]["total_errors"] == 1
        assert stats["errors"]["recent_errors"] == [("flag", "boom")]

    def test_statistics_are_json_serialisable(self, factory, parent, monkeypatch):
        import json
        _stub_instances(factory, monkeypatch, _STUB_MATERIALS)
        factory.create_widgets_for_properties(
            [_make_property(name="m", data_type="object", range_class=_MATERIAL_CLASS)],
            parent=parent,
        )
        stats = factory.get_statistics()
        json.dumps(stats)
        assert stats["execution"]["combo_population"] == {"success": 1, "failed": 0, "empty": 0}

    def test_health_combo_rate_bounded_zero_to_one(self, factory):
        stats = factory.get_statistics()
        assert 0.0 <= stats["health"]["combo_success_rate"] <= 1.0


# ============================================================================
# refresh_catalog_fields — mid-session catalog refill
# ============================================================================

class TestRefreshCatalogFields:
    """Refill of object_combo / object_multi_select widgets, selections kept."""

    _BRASS = {"uri": f"{_DYN}Brass", "name": "Brass", "label": ""}

    @pytest.fixture
    def factory(self, ontology_manager):
        return WidgetFactory(ontology_manager)

    @pytest.fixture
    def rows(self, factory, monkeypatch):
        """The catalog the query returns; mutate it to simulate a save or delete."""
        current = list(_STUB_MATERIALS)
        monkeypatch.setattr(
            factory.ontology_manager.domain_queries, "get_instances_of_class",
            lambda *args, **kwargs: list(current),
        )
        return current

    def _form(self, factory, qtbot, *props):
        """A bare widget carrying the ``form_fields`` contract over factory-built fields."""
        from PyQt6.QtWidgets import QWidget
        from dynamat.gui.core.form_field import FormField

        form = QWidget()
        qtbot.addWidget(form)
        form.form_fields = {}
        for prop in props:
            widget = factory.create_widget(prop)
            widget.setParent(form)
            form.form_fields[prop.uri] = FormField(
                widget=widget, property_uri=prop.uri,
                property_metadata=prop, group_name="Material",
            )
        return form

    def _items(self, widget):
        return [widget.itemText(i) for i in range(widget.count())]

    def _combo_prop(self, **kw):
        return _make_property(name="hasMaterial", data_type="object",
                              range_class=_MATERIAL_CLASS, **kw)

    def test_new_entry_offered_and_selection_kept(self, factory, rows, qtbot):
        from dynamat.gui.core.widget_factory import refresh_catalog_fields
        form = self._form(factory, qtbot, self._combo_prop())
        combo = form.form_fields[f"{_DYN}hasMaterial"].widget
        combo.setCurrentIndex(combo.findData(f"{_DYN}SS316"))
        changes = []
        combo.currentIndexChanged.connect(changes.append)
        rows.insert(0, self._BRASS)

        assert refresh_catalog_fields(form, factory.ontology_manager) == 1

        assert self._items(combo) == ["(Select...)", "Brass", "Al6061-T6", "SS316"]
        assert combo.currentData() == f"{_DYN}SS316"
        assert changes == []  # restored silently: no rule fires

    def test_required_field_has_no_placeholder(self, factory, rows, qtbot):
        from dynamat.gui.core.widget_factory import refresh_catalog_fields
        form = self._form(factory, qtbot, self._combo_prop(is_required=True))
        combo = form.form_fields[f"{_DYN}hasMaterial"].widget
        rows.append(self._BRASS)
        refresh_catalog_fields(form, factory.ontology_manager)
        assert self._items(combo) == ["Al6061-T6", "SS316", "Brass"]

    def test_deleted_selection_falls_back_and_signals(self, factory, rows, qtbot):
        from dynamat.gui.core.widget_factory import refresh_catalog_fields
        form = self._form(factory, qtbot, self._combo_prop())
        combo = form.form_fields[f"{_DYN}hasMaterial"].widget
        combo.setCurrentIndex(combo.findData(f"{_DYN}SS316"))
        changes = []
        combo.currentIndexChanged.connect(changes.append)
        rows.pop()  # SS316 deleted

        refresh_catalog_fields(form, factory.ontology_manager)

        assert combo.currentText() == "(Select...)"
        assert changes == [0]  # the rules see the field change

    def test_multi_select_keeps_selected_uris(self, factory, rows, qtbot):
        from PyQt6.QtCore import Qt
        from dynamat.gui.core.widget_factory import refresh_catalog_fields
        prop = _make_property(name="hasPhase", data_type="object",
                              range_class=_MATERIAL_CLASS, is_functional=False)
        form = self._form(factory, qtbot, prop)
        lst = form.form_fields[prop.uri].widget
        lst.item(1).setSelected(True)  # SS316
        rows.append(self._BRASS)

        refresh_catalog_fields(form, factory.ontology_manager)

        assert [lst.item(i).text() for i in range(lst.count())] == ["Al6061-T6", "SS316", "Brass"]
        assert [i.data(Qt.ItemDataRole.UserRole) for i in lst.selectedItems()] == [f"{_DYN}SS316"]

    def test_non_catalog_fields_untouched(self, factory, rows, qtbot):
        from dynamat.gui.core.widget_factory import refresh_catalog_fields
        choice = _make_property(name="hasShape", data_type="string",
                                valid_values=["Cylindrical", "Cuboid"], widget_type="combo")
        text = _make_property(name="hasNote", data_type="string")
        form = self._form(factory, qtbot, choice, text)
        form.form_fields[text.uri].widget.setText("typed")

        assert refresh_catalog_fields(form, factory.ontology_manager) == 0
        assert self._items(form.form_fields[choice.uri].widget) == ["Cylindrical", "Cuboid"]
        assert form.form_fields[text.uri].widget.text() == "typed"

    def test_finds_forms_nested_in_a_page(self, factory, rows, qtbot):
        from PyQt6.QtWidgets import QWidget
        from dynamat.gui.core.widget_factory import refresh_catalog_fields
        page = QWidget()
        qtbot.addWidget(page)
        form = self._form(factory, qtbot, self._combo_prop())
        form.setParent(page)
        rows.append(self._BRASS)

        assert refresh_catalog_fields(page, factory.ontology_manager) == 1
        assert "Brass" in self._items(form.form_fields[f"{_DYN}hasMaterial"].widget)

    def test_failed_query_keeps_placeholder_then_error_item(self, factory, monkeypatch, qtbot):
        def _boom(*args, **kwargs):
            raise RuntimeError("query failed")

        monkeypatch.setattr(factory.ontology_manager.domain_queries, "get_instances_of_class", _boom)
        combo = factory.create_widget(self._combo_prop())
        qtbot.addWidget(combo)
        assert self._items(combo) == ["(Select...)", "(Error loading data)"]
