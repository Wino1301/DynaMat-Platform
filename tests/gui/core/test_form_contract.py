"""Unit tests for dynamat.gui.core.form_contract.

The form-widget contract is nine flat attributes every form widget
carries (``FORM_WIDGET_CONTRACT``), one writer (``attach_form_contract``)
and one check (``validate_form_contract``) that both ``build_form``
facades run on every widget they return.

Validates that:
- ``validate_form_contract`` raises ``FormContractError`` (an
  ``AttributeError`` subclass) naming the widget class and every missing
  attribute in contract order, and passes a widget written by
  ``attach_form_contract``.
- Every build path returns a widget carrying all nine attributes: the
  ``OntologyFormBuilder`` success form, the ``FormManager`` layout
  fallback (``_create_fallback_form``, forced the same way as
  ``TestLandedCheck.test_fallback_when_nothing_landed`` in
  ``test_form_manager.py``), the error form of each facade, and the
  ``CustomizableFormBuilder`` form.
- The error form conforms fully: caller's ``class_uri``, empty
  ``form_fields``, ``None`` metadata / style / report, zero counts, a
  ``datetime`` timestamp.
- A contract miss raises out of ``build_form`` instead of being
  converted into an error form, on the success path and on the
  error-form path.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from dynamat.gui.builders import CustomizableFormBuilder, OntologyFormBuilder
from dynamat.gui.core import (
    FORM_WIDGET_CONTRACT,
    FormContractError,
    attach_form_contract,
    validate_form_contract,
)
from dynamat.ontology import ClassMetadata, PropertyMetadata


SPECIMEN_URI = "dyn:Specimen"
_SYNTH_CLASS = "https://example.org/test#SynthClass"


# ============================================================================
# Helpers
# ============================================================================

def _synth_prop(name: str) -> PropertyMetadata:
    return PropertyMetadata(
        uri=f"https://example.org/test#{name}", name=name, display_name=name,
        form_group="Main", display_order=1, group_order=1, data_type="string",
        is_functional=True, is_required=False, valid_values=[],
        default_unit=None, range_class=None, domain_class=_SYNTH_CLASS,
        description="",
    )


def _place_nothing(metadata, widgets, style, parent):
    """Stand-in for ``FormManager._create_form_by_style`` whose layout
    lands none of the created widgets, forcing ``_create_fallback_form``."""
    form = QWidget(parent)
    QVBoxLayout(form)
    form.form_fields = {}
    form.groups_created = 1
    form.widgets_added = 0
    return form


def _build_success(ontology_manager, monkeypatch):
    return OntologyFormBuilder(ontology_manager).build_form(SPECIMEN_URI)


def _build_layout_fallback(ontology_manager, monkeypatch):
    builder = OntologyFormBuilder(ontology_manager)
    props = [_synth_prop("a"), _synth_prop("b")]
    metadata = ClassMetadata(
        uri=_SYNTH_CLASS, name="SynthClass", label="Synth", description="",
        parent_classes=[], properties=props, form_groups={"Main": props},
    )
    monkeypatch.setattr(builder.form_manager, "_get_class_metadata", lambda uri: metadata)
    monkeypatch.setattr(builder.form_manager, "_create_form_by_style", _place_nothing)
    form = builder.build_form(_SYNTH_CLASS)
    # Prove the fallback path ran: flat layout, every field landed.
    assert form.groups_created == 0
    assert form.build_report.total_landed == 2
    return form


def _build_error(ontology_manager, monkeypatch):
    return OntologyFormBuilder(ontology_manager).build_form("")


def _build_customizable(ontology_manager, monkeypatch):
    return CustomizableFormBuilder(ontology_manager).build_form(SPECIMEN_URI)


def _build_customizable_error(ontology_manager, monkeypatch):
    return CustomizableFormBuilder(ontology_manager).build_form("")


# ============================================================================
# validate_form_contract
# ============================================================================

class TestValidateFormContract:

    def test_bare_widget_message_names_every_attribute(self, qtbot):
        widget = QWidget()
        qtbot.addWidget(widget)
        with pytest.raises(FormContractError) as excinfo:
            validate_form_contract(widget)
        assert str(excinfo.value) == (
            "QWidget is missing 9 of 9 form-widget contract attributes: "
            "form_fields, class_uri, class_metadata, form_style, "
            "widgets_created, widgets_added, groups_created, build_report, "
            "creation_timestamp; set them with attach_form_contract"
        )

    def test_is_an_attribute_error(self):
        assert issubclass(FormContractError, AttributeError)

    def test_names_only_the_missing_attributes(self, qtbot):
        widget = QLabel()
        qtbot.addWidget(widget)
        attach_form_contract(
            widget, class_uri=None, class_metadata=None, form_style=None,
            widgets_created=0, form_fields={}, groups_created=0,
            widgets_added=0, build_report=None,
        )
        del widget.build_report
        with pytest.raises(FormContractError, match=r"QLabel is missing 1 of 9 .*: build_report;"):
            validate_form_contract(widget)

    def test_attach_then_validate_passes(self, qtbot):
        widget = QWidget()
        qtbot.addWidget(widget)
        attach_form_contract(
            widget, class_uri=None, class_metadata=None, form_style=None,
            widgets_created=0, form_fields={}, groups_created=0,
            widgets_added=0, build_report=None,
        )
        validate_form_contract(widget)
        assert isinstance(widget.creation_timestamp, datetime)


# ============================================================================
# Every build path carries the contract
# ============================================================================

class TestEveryBuildPathCarriesTheContract:

    @pytest.mark.parametrize(
        "build",
        [
            pytest.param(_build_success, id="ontology-builder-success"),
            pytest.param(_build_layout_fallback, id="form-manager-layout-fallback"),
            pytest.param(_build_error, id="ontology-builder-error-form"),
            pytest.param(_build_customizable, id="customizable-builder-success"),
            pytest.param(_build_customizable_error, id="customizable-builder-error-form"),
        ],
    )
    def test_all_contract_attributes_present(self, ontology_manager, monkeypatch, qtbot, build):
        form = build(ontology_manager, monkeypatch)
        qtbot.addWidget(form)
        missing = [name for name in FORM_WIDGET_CONTRACT if not hasattr(form, name)]
        assert missing == []

    def test_error_form_conforms_fully(self, ontology_manager, qtbot):
        form = OntologyFormBuilder(ontology_manager).build_form("")
        qtbot.addWidget(form)
        assert form.class_uri == ""
        assert form.form_fields == {}
        assert form.class_metadata is None
        assert form.form_style is None
        assert form.build_report is None
        assert (form.widgets_created, form.widgets_added, form.groups_created) == (0, 0, 0)
        assert isinstance(form.creation_timestamp, datetime)


# ============================================================================
# A contract miss fails loudly
# ============================================================================

class TestContractMissRaises:

    def test_success_path_miss_is_not_converted_to_error_form(
        self, ontology_manager, monkeypatch, qtbot,
    ):
        builder = OntologyFormBuilder(ontology_manager)
        bare = QWidget()
        qtbot.addWidget(bare)
        monkeypatch.setattr(builder.form_manager, "create_form", lambda uri, parent=None: bare)
        with pytest.raises(FormContractError, match="QWidget is missing 9 of 9"):
            builder.build_form(SPECIMEN_URI)
        assert sum(builder._form_errors.values()) == 0

    def test_error_path_miss_raises(self, ontology_manager, monkeypatch, qtbot):
        builder = CustomizableFormBuilder(ontology_manager)
        bare = QLabel("error")
        qtbot.addWidget(bare)
        monkeypatch.setattr(builder, "_create_error_form", lambda message, class_uri="": bare)
        with pytest.raises(FormContractError, match="QLabel is missing 9 of 9"):
            builder.build_form("")
