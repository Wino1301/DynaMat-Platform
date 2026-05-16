"""Unit tests for dynamat.gui.core.form_field (FormField dataclass).

FormField binds a PyQt6 widget to the ontology PropertyMetadata that
built it. The tests construct FormField instances with stub widget
references (``None`` is sufficient — the dataclass holds the reference
without dereferencing it) so they don't need a Qt application running.

Validates that:
- FormField construction accepts the four required fields and stores
  them verbatim.
- Optional fields (``required`` / ``label`` / ``label_widget``) default
  correctly.
- Equality is value-based.
"""

import pytest

from dynamat.gui.core.form_field import FormField
from dynamat.ontology import PropertyMetadata


def _make_property_metadata(name: str = "hasOriginalLength") -> PropertyMetadata:
    """Build a minimal PropertyMetadata for FormField construction."""
    return PropertyMetadata(
        uri=f"https://dynamat.utep.edu/ontology#{name}",
        name=name,
        display_name="",
        form_group="Geometry",
        display_order=1,
        data_type="double",
        is_functional=True,
        is_required=False,
        valid_values=[],
        default_unit="unit:MilliM",
        range_class=None,
        domain_class="dyn:Specimen",
        description="",
    )


# ============================================================================
# Construction
# ============================================================================

class TestFormFieldConstruction:

    def test_required_fields_only(self):
        pm = _make_property_metadata()
        field = FormField(
            widget=None,  # actual QWidget not needed for this test
            property_uri="dyn:hasOriginalLength",
            property_metadata=pm,
            group_name="Geometry",
        )
        assert field.widget is None
        assert field.property_uri == "dyn:hasOriginalLength"
        assert field.property_metadata is pm
        assert field.group_name == "Geometry"

    def test_optional_fields_default_correctly(self):
        field = FormField(
            widget=None,
            property_uri="dyn:hasFoo",
            property_metadata=_make_property_metadata(),
            group_name="G",
        )
        assert field.required is False
        assert field.label is None
        assert field.label_widget is None

    def test_optional_fields_settable(self):
        field = FormField(
            widget=None,
            property_uri="dyn:hasFoo",
            property_metadata=_make_property_metadata(),
            group_name="G",
            required=True,
            label="Original Length *",
            label_widget="stub-label",  # ditto — stand-in for QLabel
        )
        assert field.required is True
        assert field.label == "Original Length *"
        assert field.label_widget == "stub-label"

    def test_empty_group_name_allowed(self):
        """The fallback-form path produces FormFields with empty group
        names (no grouping). Pinned so a future tightening that requires
        a non-empty group surfaces explicitly."""
        field = FormField(
            widget=None,
            property_uri="dyn:hasFoo",
            property_metadata=_make_property_metadata(),
            group_name="",
        )
        assert field.group_name == ""


# ============================================================================
# Equality (dataclass default)
# ============================================================================

class TestFormFieldEquality:

    def test_value_equality(self):
        pm = _make_property_metadata()
        a = FormField(widget=None, property_uri="dyn:hasFoo",
                      property_metadata=pm, group_name="G")
        b = FormField(widget=None, property_uri="dyn:hasFoo",
                      property_metadata=pm, group_name="G")
        assert a == b

    def test_inequality_on_property_uri(self):
        pm = _make_property_metadata()
        a = FormField(widget=None, property_uri="dyn:hasA",
                      property_metadata=pm, group_name="G")
        b = FormField(widget=None, property_uri="dyn:hasB",
                      property_metadata=pm, group_name="G")
        assert a != b

    def test_inequality_on_group_name(self):
        pm = _make_property_metadata()
        a = FormField(widget=None, property_uri="dyn:hasFoo",
                      property_metadata=pm, group_name="G1")
        b = FormField(widget=None, property_uri="dyn:hasFoo",
                      property_metadata=pm, group_name="G2")
        assert a != b
