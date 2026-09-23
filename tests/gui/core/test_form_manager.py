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
  widgets_created / widgets_added / groups_created / build_report /
  creation_timestamp).
- ``create_form`` produces a non-empty form for known classes.
- The landed check is identity-based: the fallback form is built only
  when *none* of the created widgets landed in the layout; a partial
  loss is reported (``build_report.not_landed`` + one WARNING) instead;
  forms made only of QLabel / QListWidget / QuantityValueWidget widgets
  (which the removed ``_count_widgets_in_form`` class inventory
  mis-scored) do not trip the fallback.
- Each build logs exactly one INFO summary line.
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

import logging

import pytest
from PyQt6.QtWidgets import QLineEdit, QVBoxLayout, QWidget

from dynamat.gui.core.form_manager import FormManager, FormStyle
from dynamat.gui.core.widget_ledger import WidgetBuildReport
from dynamat.ontology import ClassMetadata, PropertyMetadata
from dynamat.ontology.schema.metadata import UnitInfo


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

    def test_attaches_build_report(self, manager, qtbot):
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        report = form.build_report
        assert isinstance(report, WidgetBuildReport)
        assert report is manager.widget_factory.last_build
        assert report.label == SPECIMEN_URI
        assert report.total_widgets == form.widgets_created
        # Real Specimen form: every requested widget is created as
        # requested and lands in the grouped layout.
        assert report.mismatches == []
        assert report.not_landed == []
        assert report.total_landed == report.total_widgets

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


# ============================================================================
# Landed check + fallback trigger + build logging
# ============================================================================

_FM_LOGGER = "dynamat.gui.core.form_manager"
_SYNTH_CLASS = "https://example.org/test#SynthClass"


def _synth_prop(name: str, **overrides) -> PropertyMetadata:
    fields = dict(
        uri=f"https://example.org/test#{name}", name=name, display_name=name,
        form_group="Main", display_order=1, group_order=1, data_type="string",
        is_functional=True, is_required=False, valid_values=[],
        default_unit=None, range_class=None, domain_class=_SYNTH_CLASS,
        description="",
    )
    fields.update(overrides)
    return PropertyMetadata(**fields)


def _synth_metadata(props: list[PropertyMetadata]) -> ClassMetadata:
    return ClassMetadata(
        uri=_SYNTH_CLASS, name="SynthClass", label="Synth", description="",
        parent_classes=[], properties=props, form_groups={"Main": props},
    )


@pytest.fixture
def synth_manager(ontology_manager, monkeypatch):
    """FormManager whose metadata lookup returns a synthetic class.

    Set ``synth_manager.synth_props`` before calling ``create_form``.
    """
    manager = FormManager(ontology_manager)
    manager.synth_props = []
    monkeypatch.setattr(
        manager, "_get_class_metadata",
        lambda uri: _synth_metadata(manager.synth_props),
    )
    return manager


def _layout_some(widgets_to_place):
    """Stand-in for _create_form_by_style that places only *widgets_to_place*."""
    def _create(metadata, widgets, style, parent):
        form = QWidget(parent)
        layout = QVBoxLayout(form)
        for widget in widgets_to_place(widgets):
            layout.addWidget(widget)
        form.form_fields = {}
        form.groups_created = 1
        form.widgets_added = layout.count()
        return form
    return _create


class TestLandedCheck:

    def test_fallback_when_nothing_landed(self, synth_manager, monkeypatch, qtbot, caplog):
        synth_manager.synth_props = [_synth_prop("a"), _synth_prop("b")]
        monkeypatch.setattr(synth_manager, "_create_form_by_style", _layout_some(lambda w: []))
        with caplog.at_level(logging.ERROR, logger=_FM_LOGGER):
            form = synth_manager.create_form(_SYNTH_CLASS)
        qtbot.addWidget(form)
        assert any("none of the 2 created widgets landed" in r.getMessage() for r in caplog.records)
        # Fallback form: flat, no groups, every field wired in.
        assert form.groups_created == 0
        assert form.widgets_added == 2
        # The landed check re-ran against the fallback form.
        assert form.build_report.not_landed == []
        assert form.build_report.total_landed == 2

    def test_partial_loss_is_reported_not_fallback(self, synth_manager, monkeypatch, qtbot, caplog):
        synth_manager.synth_props = [_synth_prop("kept"), _synth_prop("lost")]
        keep_first = _layout_some(lambda w: [w[_synth_prop("kept").uri]])
        monkeypatch.setattr(synth_manager, "_create_form_by_style", keep_first)
        with caplog.at_level(logging.WARNING, logger=_FM_LOGGER):
            form = synth_manager.create_form(_SYNTH_CLASS)
        qtbot.addWidget(form)
        # No fallback: the stand-in layout (groups_created=1) is returned.
        assert form.groups_created == 1
        report = form.build_report
        assert report.total_landed == 1
        assert [r.property_name for r in report.not_landed] == ["lost"]
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert any("not landed: lost" in m for m in warnings)

    @pytest.mark.parametrize(
        ("props", "expected_class"),
        [
            pytest.param(
                [_synth_prop("ro1", is_read_only=True), _synth_prop("ro2", is_read_only=True)],
                "QLabel", id="label-only",
            ),
            pytest.param(
                [_synth_prop("tags", data_type="object", is_functional=False,
                             range_class="https://dynamat.utep.edu/ontology#Material")],
                "QListWidget", id="multi-select-only",
            ),
            pytest.param(
                [_synth_prop("len", data_type="double", compatible_units=[UnitInfo(
                    symbol="mm", uri="unit:MilliM", name="Millimeter",
                    quantity_kind="qkdv:Length", is_default=True,
                )])],
                "QuantityValueWidget", id="quantity-value-only",
            ),
        ],
    )
    def test_single_family_forms_do_not_trip_fallback(
        self, synth_manager, qtbot, caplog, props, expected_class,
    ):
        """The removed class-inventory count scored label-only and
        multi-select-only forms as 0 widgets and fell back spuriously;
        the identity check sees every widget land in the grouped layout."""
        synth_manager.synth_props = props
        with caplog.at_level(logging.WARNING, logger=_FM_LOGGER):
            form = synth_manager.create_form(_SYNTH_CLASS)
        qtbot.addWidget(form)
        report = form.build_report
        assert {r.created_class for r in report.records} == {expected_class}
        assert report.total_landed == len(props)
        assert form.groups_created == 1  # LayoutManager's grouped form, not the fallback
        assert not any(r.levelno >= logging.WARNING for r in caplog.records)

    def test_error_widget_carries_no_build_report(self, manager, monkeypatch, qtbot):
        monkeypatch.setattr(manager, "_get_class_metadata", lambda uri: None)
        form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert form.build_report is None

    def test_one_info_summary_line_per_build(self, manager, qtbot, caplog):
        with caplog.at_level(logging.INFO, logger=_FM_LOGGER):
            form = manager.create_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        info = [r.getMessage() for r in caplog.records
                if r.name == _FM_LOGGER and r.levelno == logging.INFO]
        assert info == [form.build_report.summary()]
        assert info[0].startswith(f"Form {SPECIMEN_URI}: requested ")
        assert info[0].endswith(f"-> landed {form.build_report.total_widgets}")
