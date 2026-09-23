"""Unit tests for dynamat.gui.builders.group_builder + default_group_builder
+ the group-builder hooks on customizable_form_builder.

GroupBuilder is the abstract base every group-level widget producer
implements. ``DefaultGroupBuilder`` is the platform's default: one
``QGroupBox`` containing a ``QFormLayout`` with one field per property.
``CustomizableFormBuilder`` extends ``OntologyFormBuilder`` with a
register / unregister hook so consumers can swap in custom builders
per group name (the SHPB pipeline uses this for specialised analysis
panels).

Validates that:
- ``DefaultGroupBuilder`` produces a ``QGroupBox`` titled per
  ``format_group_name`` and a ``FormField`` per property.
- Required fields get the ``" *"`` label suffix.
- ``CustomizableFormBuilder`` registers / unregisters group builders by
  group-name key.
- ``CustomizableFormBuilder.build_form`` records the whole group loop as
  one ``WidgetBuildReport`` (attached as ``build_report``), and its
  landed check names widgets a group builder created but never placed.
- A custom ``GroupBuilder`` subclass can inject arbitrary widgets
  alongside the standard field set.
- ``format_group_name`` (shared helper) handles camelCase / underscores /
  hyphens.
"""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QGroupBox, QLabel, QWidget

from dynamat.gui.builders import (
    CustomizableFormBuilder,
    DefaultGroupBuilder,
    GroupBuilder,
)
from dynamat.gui.builders.layout_manager import format_group_name
from dynamat.gui.core import FormField, WidgetFactory
from dynamat.ontology import PropertyMetadata


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def widget_factory(ontology_manager) -> WidgetFactory:
    return WidgetFactory(ontology_manager)


@pytest.fixture
def sample_properties() -> list[PropertyMetadata]:
    """Two synthetic properties — one required, one optional — in the
    same form group. Mirrors what GUISchemaBuilder would produce for
    a small class."""
    return [
        PropertyMetadata(
            uri="http://example.org#prop1", name="property1",
            display_name="Property 1", form_group="Test Group",
            display_order=1, group_order=1,
            data_type="http://www.w3.org/2001/XMLSchema#string",
            is_functional=False, is_required=True,
            valid_values=[], default_unit=None,
            range_class=None,
            domain_class="http://example.org#TestClass",
            description="A sample property for testing.",
        ),
        PropertyMetadata(
            uri="http://example.org#prop2", name="property2",
            display_name="Property 2", form_group="Test Group",
            display_order=2, group_order=1,
            data_type="http://www.w3.org/2001/XMLSchema#double",
            is_functional=False, is_required=False,
            valid_values=[], default_unit=None,
            range_class=None,
            domain_class="http://example.org#TestClass",
            description="Another sample property for testing.",
        ),
    ]


# ============================================================================
# DefaultGroupBuilder
# ============================================================================

class TestDefaultGroupBuilder:

    def test_returns_qgroupbox(self, widget_factory, sample_properties, qtbot):
        builder = DefaultGroupBuilder(widget_factory)
        group_widget, _ = builder.build_group("TestGroup", sample_properties)
        qtbot.addWidget(group_widget)
        assert isinstance(group_widget, QGroupBox)

    def test_title_formatted_via_helper(self, widget_factory, sample_properties, qtbot):
        builder = DefaultGroupBuilder(widget_factory)
        group_widget, _ = builder.build_group("TestGroup", sample_properties)
        qtbot.addWidget(group_widget)
        # "TestGroup" → "Test Group" via format_group_name
        assert group_widget.title() == "Test Group"

    def test_one_form_field_per_property(
        self, widget_factory, sample_properties, qtbot,
    ):
        builder = DefaultGroupBuilder(widget_factory)
        group_widget, form_fields = builder.build_group(
            "TestGroup", sample_properties,
        )
        qtbot.addWidget(group_widget)
        assert len(form_fields) == len(sample_properties)
        for prop in sample_properties:
            assert prop.uri in form_fields

    def test_required_field_label_has_asterisk(
        self, widget_factory, sample_properties, qtbot,
    ):
        builder = DefaultGroupBuilder(widget_factory)
        group_widget, form_fields = builder.build_group(
            "TestGroup", sample_properties,
        )
        qtbot.addWidget(group_widget)
        required = form_fields["http://example.org#prop1"]
        assert "*" in required.label

    def test_optional_field_label_no_asterisk(
        self, widget_factory, sample_properties, qtbot,
    ):
        builder = DefaultGroupBuilder(widget_factory)
        group_widget, form_fields = builder.build_group(
            "TestGroup", sample_properties,
        )
        qtbot.addWidget(group_widget)
        optional = form_fields["http://example.org#prop2"]
        assert "*" not in optional.label


# ============================================================================
# format_group_name — shared helper used by every group builder
# ============================================================================

class TestFormatGroupName:
    """Pure-function helper — tested without Qt."""

    def test_camelcase_splits_at_transitions(self):
        assert format_group_name("TestGroup") == "Test Group"

    def test_underscore_becomes_space(self):
        assert format_group_name("test_group") == "Test Group"

    def test_camelcase_lower_first(self):
        assert format_group_name("testGroup") == "Test Group"

    def test_hyphen_becomes_space(self):
        assert format_group_name("test-group") == "Test Group"

    def test_empty_returns_general_fallback(self):
        assert format_group_name("") == "General"


# ============================================================================
# CustomizableFormBuilder — registration hooks
# ============================================================================

class TestCustomizableFormBuilder:

    def test_initialisation_wires_components(self, ontology_manager):
        builder = CustomizableFormBuilder(ontology_manager)
        assert builder.ontology_manager is not None
        assert builder.form_manager is not None
        assert builder.widget_factory is not None

    def test_register_group_builder_records_key(
        self, ontology_manager, widget_factory,
    ):
        builder = CustomizableFormBuilder(ontology_manager)
        custom = DefaultGroupBuilder(widget_factory)
        builder.register_group_builder("CustomGroup", custom)
        assert "CustomGroup" in builder._group_builders

    def test_unregister_group_builder_removes_key(
        self, ontology_manager, widget_factory,
    ):
        builder = CustomizableFormBuilder(ontology_manager)
        custom = DefaultGroupBuilder(widget_factory)
        builder.register_group_builder("CustomGroup", custom)
        builder.unregister_group_builder("CustomGroup")
        assert "CustomGroup" not in builder._group_builders

    def test_unregister_unknown_key_is_no_op(self, ontology_manager):
        """Unregistering a key that was never registered must not raise."""
        builder = CustomizableFormBuilder(ontology_manager)
        # No exception
        builder.unregister_group_builder("NeverRegistered")


# ============================================================================
# Custom GroupBuilder subclass — proves the extension contract
# ============================================================================

class _CustomTestGroupBuilder(GroupBuilder):
    """Concrete subclass that injects an intermediate QLabel into the
    group widget — exercises the abstract-base contract."""

    def build_group(self, group_name, properties, parent=None):
        container = QWidget(parent)
        widgets = self.create_widgets_for_group(properties)

        display_label = QLabel("Intermediate Display", container)
        container.display_label = display_label

        form_fields = {}
        for prop in properties:
            if prop.uri in widgets:
                form_fields[prop.uri] = FormField(
                    widget=widgets[prop.uri],
                    property_uri=prop.uri,
                    property_metadata=prop,
                    group_name=group_name,
                    required=prop.is_required,
                    label=prop.display_name or prop.name,
                )
        return container, form_fields


class TestCustomGroupBuilder:
    """The GroupBuilder ABC is meant for subclassing — verify the
    contract works end-to-end for a custom subclass that injects
    arbitrary widgets."""

    def test_subclass_can_inject_widget(
        self, widget_factory, sample_properties, qtbot,
    ):
        builder = _CustomTestGroupBuilder(widget_factory)
        group_widget, _ = builder.build_group(
            "CustomGroup", sample_properties,
        )
        qtbot.addWidget(group_widget)
        assert hasattr(group_widget, "display_label")
        assert isinstance(group_widget.display_label, QLabel)
        assert group_widget.display_label.text() == "Intermediate Display"

    def test_subclass_still_creates_form_fields(
        self, widget_factory, sample_properties, qtbot,
    ):
        builder = _CustomTestGroupBuilder(widget_factory)
        _, form_fields = builder.build_group(
            "CustomGroup", sample_properties,
        )
        assert len(form_fields) == len(sample_properties)


# ============================================================================
# CustomizableFormBuilder — per-build report
# ============================================================================

_SPECIMEN_URI = "dyn:Specimen"


class TestCustomizableBuildReport:

    def test_build_form_attaches_reconciled_report(self, ontology_manager, qtbot):
        builder = CustomizableFormBuilder(ontology_manager)
        form = builder.build_form(_SPECIMEN_URI)
        qtbot.addWidget(form)
        report = form.build_report
        assert report is builder.widget_factory.last_build
        assert report.label == _SPECIMEN_URI
        assert report.total_widgets == form.widgets_created == form.widgets_added
        assert report.mismatches == []
        assert report.not_landed == []

    def test_unplaced_widgets_from_a_group_builder_are_reported(
        self, ontology_manager, qtbot,
    ):
        """``_CustomTestGroupBuilder`` creates widgets through the factory
        but never puts them in its container; the landed check says so."""
        group = next(iter(
            ontology_manager.get_class_metadata_for_form(_SPECIMEN_URI).form_groups
        ))
        builder = CustomizableFormBuilder(ontology_manager)
        builder.register_group_builder(group, _CustomTestGroupBuilder(builder.widget_factory))
        form = builder.build_form(_SPECIMEN_URI, include_groups={group})
        qtbot.addWidget(form)
        report = form.build_report
        assert report.total_widgets > 0
        assert report.total_landed == 0
        assert len(report.not_landed) == report.total_widgets
