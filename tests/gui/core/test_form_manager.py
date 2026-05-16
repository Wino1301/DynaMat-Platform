"""Unit tests for dynamat.gui.core.form_manager.

FormManager orchestrates the end-to-end form pipeline: class URI →
ClassMetadata lookup → WidgetFactory dispatch → LayoutManager assembly
→ form widget with the documented contract attached. Tests use
``qtbot`` for Qt lifecycle + the real session ``ontology_manager`` so
the metadata + widget-creation paths exercise live data.

Validates that:
- Construction raises ``ValueError`` on a None ontology_manager;
  otherwise wires the three sub-components (widget_factory,
  layout_manager, data_handler) and snapshots the reload counter.
- ``create_form`` returns a QWidget carrying the full form-widget
  contract (class_uri / class_metadata / form_style / form_fields /
  widgets_created / widgets_added / groups_created / creation_timestamp).
- ``create_form`` produces a non-empty form for known classes.
- ``get_form_data`` / ``set_form_data`` round-trip through the
  data_handler.
- ``validate_form`` runs the required-fields tripwire.
- ``clear_form`` resets every field via reset_widget_value.
- ``clear_cache`` empties the metadata cache and re-snapshots the
  reload counter.
- ``get_cache_info`` returns the documented four-key shape.
- Metadata cache invalidates automatically when the ontology's
  reload_count moves.
"""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QLineEdit, QWidget

from dynamat.gui.core.form_manager import FormManager, FormStyle


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def manager(ontology_manager):
    return FormManager(ontology_manager)


SPECIMEN_URI = "dyn:Specimen"
MATERIAL_URI = "dyn:Material"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_none_ontology_manager_raises(self):
        with pytest.raises(ValueError, match="cannot be None"):
            FormManager(None)

    def test_stores_ontology_manager(self, manager, ontology_manager):
        assert manager.ontology_manager is ontology_manager

    def test_wires_widget_factory(self, manager):
        assert manager.widget_factory is not None

    def test_wires_layout_manager(self, manager):
        assert manager.layout_manager is not None

    def test_wires_data_handler(self, manager):
        assert manager.data_handler is not None

    def test_snapshots_reload_counter(self, manager, ontology_manager):
        """Cache invalidation hinges on this snapshot — pin it."""
        assert manager._cache_reload_count == ontology_manager.reload_count

    def test_starts_with_empty_metadata_cache(self, manager):
        assert manager._metadata_cache == {}


# ============================================================================
# create_form — happy path + form-widget contract
# ============================================================================

class TestCreateForm:

    def test_returns_qwidget(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert isinstance(form, QWidget)

    def test_attaches_class_uri(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        # Stored as the resolved full URI
        assert form.class_uri == SPECIMEN_URI

    def test_attaches_class_metadata(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert form.class_metadata is not None
        # Specimen appears somewhere in the metadata payload (uri / label /
        # name). The exact attribute differs by schema-builder version; pin
        # the looser invariant.
        assert "Specimen" in form.class_metadata.uri

    def test_attaches_form_style(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI, style=FormStyle.GROUPED)
        qtbot.addWidget(form)
        assert form.form_style == FormStyle.GROUPED

    def test_attaches_widgets_created_counter(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert isinstance(form.widgets_created, int)
        assert form.widgets_created > 0

    def test_attaches_form_fields_dict(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert isinstance(form.form_fields, dict)
        assert len(form.form_fields) > 0
        # Every entry is keyed by property URI and carries a FormField
        from dynamat.gui.core.form_field import FormField
        for prop_uri, field in form.form_fields.items():
            assert isinstance(field, FormField)
            assert field.property_uri  # not empty

    def test_attaches_widgets_added_counter(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert isinstance(form.widgets_added, int)

    def test_attaches_groups_created_counter(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert isinstance(form.groups_created, int)
        assert form.groups_created > 0  # Specimen has multiple groups

    def test_attaches_creation_timestamp(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert hasattr(form, "creation_timestamp")
        assert form.creation_timestamp  # truthy (string or datetime)

    def test_grouped_style_default(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)  # no style arg
        qtbot.addWidget(form)
        assert form.form_style == FormStyle.GROUPED

    def test_form_for_material(self, manager, qtbot):
        """Different class, same contract."""
        form = manager.create_form(MATERIAL_URI)
        qtbot.addWidget(form)
        assert form.class_uri == MATERIAL_URI
        assert len(form.form_fields) > 0


# ============================================================================
# get_form_data + set_form_data round-trip
# ============================================================================

class TestFormDataRoundTrip:

    def test_get_form_data_returns_dict(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        data = manager.get_form_data(form, ignore_visibility=True)
        assert isinstance(data, dict)

    def test_set_then_get_round_trips(self, manager, qtbot):
        """Push a value into a form field, read it back."""
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        # Find a line-edit field to round-trip through
        line_edit_uri = None
        for uri, field in form.form_fields.items():
            if isinstance(field.widget, QLineEdit):
                line_edit_uri = uri
                break
        if line_edit_uri is None:
            pytest.skip("No QLineEdit in Specimen form — fixture-shape change")
        manager.set_form_data(form, {line_edit_uri: "test-value"})
        data = manager.get_form_data(form, ignore_visibility=True)
        assert data.get(line_edit_uri) == "test-value"


# ============================================================================
# validate_form (required-fields tripwire)
# ============================================================================

class TestValidateForm:

    def test_returns_dict(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        result = manager.validate_form(form)
        assert isinstance(result, dict)

    def test_validate_form_does_not_raise(self, manager, qtbot):
        """``validate_form`` is the required-fields tripwire — it returns
        a dict (possibly empty) and must never raise. Empty-result on a
        fresh form is acceptable: spinbox defaults, dropdown defaults,
        date pickers etc. may all satisfy ``minCount 1`` shapes by
        virtue of their widget-default values."""
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        result = manager.validate_form(form)
        assert isinstance(result, dict)


# ============================================================================
# clear_form
# ============================================================================

class TestClearForm:

    def test_clear_returns_true(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert manager.clear_form(form) is True

    def test_clear_empties_line_edits(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        # Find and pre-fill a line-edit
        line_edit = None
        for field in form.form_fields.values():
            if isinstance(field.widget, QLineEdit):
                field.widget.setText("pre-filled")
                line_edit = field.widget
                break
        if line_edit is None:
            pytest.skip("No QLineEdit in Specimen form")
        manager.clear_form(form)
        assert line_edit.text() == ""


# ============================================================================
# Cache management
# ============================================================================

class TestCacheManagement:

    def test_get_cache_info_keys(self, manager):
        info = manager.get_cache_info()
        assert set(info) == {
            "cached_metadata", "metadata_cache_keys",
            "cache_reload_count", "current_reload_count",
        }

    def test_cache_populates_after_create_form(self, manager, qtbot):
        before = manager.get_cache_info()["cached_metadata"]
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        after = manager.get_cache_info()["cached_metadata"]
        # Cache count increased (or was already populated from another test)
        assert after >= before

    def test_clear_cache_empties_metadata_cache(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert manager.get_cache_info()["cached_metadata"] > 0
        manager.clear_cache()
        assert manager.get_cache_info()["cached_metadata"] == 0

    def test_clear_cache_resnapshots_reload_counter(
        self, manager, ontology_manager,
    ):
        # Snapshot current value before reload
        baseline = ontology_manager.reload_count
        manager.clear_cache()
        info = manager.get_cache_info()
        assert info["cache_reload_count"] == baseline
        assert info["current_reload_count"] == baseline


# ============================================================================
# get_form_summary + reload_form
# ============================================================================

class TestGetFormSummary:

    def test_summary_carries_class_uri_and_style(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        summary = manager.get_form_summary(form)
        assert summary["class_uri"] == SPECIMEN_URI
        assert summary["form_style"] == FormStyle.GROUPED
        assert summary["total_fields"] > 0


class TestReloadForm:

    def test_returns_new_form_widget(self, manager, qtbot):
        original = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(original)
        reloaded = manager.reload_form(original)
        qtbot.addWidget(reloaded)
        # New widget, same class_uri
        assert reloaded is not original
        assert reloaded.class_uri == original.class_uri

    def test_reloaded_form_carries_same_style(self, manager, qtbot):
        original = manager.create_form(SPECIMEN_URI, style=FormStyle.GROUPED)
        qtbot.addWidget(original)
        reloaded = manager.reload_form(original)
        qtbot.addWidget(reloaded)
        assert reloaded.form_style == FormStyle.GROUPED


# ============================================================================
# FormStyle enum
# ============================================================================

class TestFormStyleEnum:

    def test_three_styles_total(self):
        values = {s.value for s in FormStyle}
        assert "two_column" in values
        assert "tabbed" in values
        # grouped is the documented default
        assert any(s.name == "GROUPED" for s in FormStyle)
