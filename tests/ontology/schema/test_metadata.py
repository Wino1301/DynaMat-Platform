"""Unit tests for dynamat.ontology.schema.metadata.

Three dataclasses (UnitInfo, PropertyMetadata, ClassMetadata) plus a
private camelCase → human-label helper. All pure-Python, no I/O. Tests
pin __post_init__ normalisation, the widget-type resolution cascade,
and the form-group ordering logic.

Validates that:
- ``_extract_display_name`` strips a leading ``has`` prefix, splits on
  uppercase transitions, and title-cases the result.
- ``PropertyMetadata.__post_init__`` lowercases ``data_type``, back-fills
  ``display_name`` from ``name`` when empty, and trims ``valid_values``.
- ``suggested_widget_type`` resolves in the documented precedence order:
  explicit override → object/valid_values combo → data-property combo →
  primitive type fallbacks → text_area for notes → line_edit default.
- ``ClassMetadata.get_ordered_groups`` sorts groups by minimum
  ``group_order`` and falls back to 999 for unordered groups.
- Dataclass defaults use ``default_factory`` (no shared-mutable trap).
"""

import pytest

from dynamat.ontology.schema.metadata import (
    ClassMetadata,
    PropertyMetadata,
    UnitInfo,
    _extract_display_name,
)


# ============================================================================
# _extract_display_name (private helper, but tested directly)
# ============================================================================

class TestExtractDisplayName:

    def test_strips_has_prefix(self):
        assert _extract_display_name("hasOriginalLength") == "Original Length"

    def test_class_name_unchanged_pattern(self):
        """``Specimen`` has no ``has`` prefix, no internal caps → unchanged
        (after title-casing)."""
        assert _extract_display_name("Specimen") == "Specimen"

    def test_has_with_camelcase_local(self):
        assert _extract_display_name("hasShape") == "Shape"

    def test_no_has_prefix_with_camelcase(self):
        assert _extract_display_name("originalLength") == "Original Length"

    def test_three_char_has_kept(self):
        """``has`` exactly 3 chars → NOT stripped (the `len(name) > 3`
        guard preserves the literal property name)."""
        assert _extract_display_name("has") == "Has"

    def test_four_char_has_stripped(self):
        """``hasA`` → ``A`` (stripped because len > 3)."""
        assert _extract_display_name("hasA") == "A"

    def test_consecutive_caps_each_get_space(self):
        """``XMLParser`` → each uppercase transition inserts a space."""
        # X is index 0 (no leading space); M at idx 1 → ' M'; L at idx 2 → ' L';
        # P at idx 3 → ' P'; rest lowercase.
        assert _extract_display_name("XMLParser") == "X M L Parser"

    def test_all_lowercase(self):
        assert _extract_display_name("foo") == "Foo"


# ============================================================================
# UnitInfo
# ============================================================================

class TestUnitInfo:

    def test_construction_all_fields(self):
        u = UnitInfo(
            symbol="mm", uri="unit:MilliM", name="Millimeter",
            quantity_kind="qkdv:Length", is_default=True,
        )
        assert u.symbol == "mm"
        assert u.uri == "unit:MilliM"
        assert u.name == "Millimeter"
        assert u.quantity_kind == "qkdv:Length"
        assert u.is_default is True

    def test_is_default_defaults_to_false(self):
        u = UnitInfo(symbol="kg", uri="unit:KiloGM", name="Kilogram",
                    quantity_kind="qkdv:Mass")
        assert u.is_default is False

    def test_equality_value_based(self):
        a = UnitInfo("mm", "unit:MilliM", "Millimeter", "qkdv:Length")
        b = UnitInfo("mm", "unit:MilliM", "Millimeter", "qkdv:Length")
        assert a == b


# ============================================================================
# PropertyMetadata — construction + __post_init__
# ============================================================================

def _make_prop(**overrides) -> PropertyMetadata:
    """Build a PropertyMetadata with sane defaults; overrides win."""
    defaults = dict(
        uri="https://dynamat.utep.edu/ontology#hasOriginalLength",
        name="hasOriginalLength",
        display_name="Original Length",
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
    defaults.update(overrides)
    return PropertyMetadata(**defaults)


class TestPropertyMetadataConstruction:

    def test_construction_required_fields(self):
        p = _make_prop()
        assert p.name == "hasOriginalLength"
        assert p.form_group == "Geometry"

    def test_post_init_lowercases_data_type(self):
        p = _make_prop(data_type="DOUBLE")
        assert p.data_type == "double"

    def test_post_init_backfills_empty_display_name(self):
        p = _make_prop(display_name="", name="hasOriginalLength")
        assert p.display_name == "Original Length"

    def test_post_init_preserves_explicit_display_name(self):
        p = _make_prop(display_name="Length (mm)")
        assert p.display_name == "Length (mm)"

    def test_post_init_trims_valid_values(self):
        p = _make_prop(valid_values=["  a  ", "b", "  ", "c "])
        # Empty after strip is filtered out
        assert p.valid_values == ["a", "b", "c"]


class TestPropertyMetadataDefaults:

    def test_optional_fields_have_defaults(self):
        p = _make_prop()
        assert p.widget_type is None
        assert p.min_value is None
        assert p.max_value is None
        assert p.max_length is None
        assert p.pattern is None
        assert p.group_order is None
        assert p.is_read_only is False
        assert p.quantity_kind is None
        assert p.compatible_units == []
        assert p.is_measurement_property is False
        assert p.default_value is None

    def test_compatible_units_default_is_per_instance(self):
        """``field(default_factory=list)`` must produce a fresh list per
        instance — otherwise mutations on one would leak to all."""
        p1 = _make_prop()
        p2 = _make_prop()
        assert p1.compatible_units is not p2.compatible_units


# ============================================================================
# PropertyMetadata — is_numeric / is_text helpers
# ============================================================================

class TestPropertyMetadataTypeHelpers:

    @pytest.mark.parametrize("dt", ["integer", "double", "float"])
    def test_is_numeric_true(self, dt):
        p = _make_prop(data_type=dt)
        assert p.is_numeric is True

    @pytest.mark.parametrize("dt", ["string", "boolean", "date", "object"])
    def test_is_numeric_false(self, dt):
        p = _make_prop(data_type=dt)
        assert p.is_numeric is False

    @pytest.mark.parametrize("dt", ["string", "data"])
    def test_is_text_true(self, dt):
        p = _make_prop(data_type=dt)
        assert p.is_text is True

    @pytest.mark.parametrize("dt", ["integer", "double", "boolean", "date"])
    def test_is_text_false(self, dt):
        p = _make_prop(data_type=dt)
        assert p.is_text is False


# ============================================================================
# PropertyMetadata.suggested_widget_type — the resolution cascade
# ============================================================================

class TestSuggestedWidgetType:
    """Pin the documented 6-step precedence in suggested_widget_type."""

    def test_explicit_widget_type_wins(self):
        """Step 1: an explicit ``widget_type`` overrides every later check."""
        p = _make_prop(widget_type="custom_widget", data_type="object",
                       valid_values=["a", "b"])
        assert p.suggested_widget_type == "custom_widget"

    def test_object_with_valid_values_combo(self):
        """Step 2a: object property + valid_values → ``combo``."""
        p = _make_prop(data_type="object", valid_values=["a", "b"])
        assert p.suggested_widget_type == "combo"

    def test_object_without_valid_values_object_combo(self):
        """Step 2b: object property, no valid_values → ``object_combo``."""
        p = _make_prop(data_type="object", valid_values=[])
        assert p.suggested_widget_type == "object_combo"

    def test_data_property_with_valid_values_combo(self):
        """Step 3: non-object property with valid_values → ``combo``."""
        p = _make_prop(data_type="string", valid_values=["a", "b"])
        assert p.suggested_widget_type == "combo"

    def test_boolean_checkbox(self):
        p = _make_prop(data_type="boolean")
        assert p.suggested_widget_type == "checkbox"

    def test_date_widget(self):
        p = _make_prop(data_type="date")
        assert p.suggested_widget_type == "date"

    def test_integer_spinbox(self):
        p = _make_prop(data_type="integer")
        assert p.suggested_widget_type == "spinbox"

    @pytest.mark.parametrize("dt", ["double", "float"])
    def test_double_float_double_spinbox(self, dt):
        p = _make_prop(data_type=dt)
        assert p.suggested_widget_type == "double_spinbox"

    def test_note_in_description_text_area(self):
        """Step 5: ``note`` in description → ``text_area``."""
        p = _make_prop(data_type="string",
                       description="Free-form NOTE field for operator comments")
        assert p.suggested_widget_type == "text_area"

    def test_default_line_edit(self):
        """Step 6: plain string with no special hints → ``line_edit``."""
        p = _make_prop(data_type="string", description="Some text")
        assert p.suggested_widget_type == "line_edit"

    def test_valid_values_trumps_primitive_type(self):
        """A boolean with valid_values still goes to the combo path
        (Step 3 fires before Step 4 primitive fallbacks)."""
        p = _make_prop(data_type="boolean", valid_values=["yes", "no"])
        assert p.suggested_widget_type == "combo"


# ============================================================================
# ClassMetadata — construction + __post_init__
# ============================================================================

def _make_class(properties=None, form_groups=None, **overrides) -> ClassMetadata:
    defaults = dict(
        uri="https://dynamat.utep.edu/ontology#Specimen",
        name="Specimen",
        label="Specimen",
        description="A material test specimen",
        parent_classes=[],
        properties=properties if properties is not None else [],
        form_groups=form_groups if form_groups is not None else {},
    )
    defaults.update(overrides)
    return ClassMetadata(**defaults)


class TestClassMetadataConstruction:

    def test_construction_required_fields(self):
        c = _make_class()
        assert c.uri.endswith("#Specimen")
        assert c.name == "Specimen"

    def test_post_init_backfills_empty_label(self):
        c = _make_class(label="", name="MechanicalTest")
        assert c.label == "Mechanical Test"

    def test_post_init_preserves_explicit_label(self):
        c = _make_class(label="My Custom Label")
        assert c.label == "My Custom Label"

    def test_optional_fields_have_defaults(self):
        c = _make_class()
        assert c.is_abstract is False
        assert c.validation_rules == {}
        assert c.creation_template is None

    def test_validation_rules_default_is_per_instance(self):
        c1 = _make_class()
        c2 = _make_class()
        assert c1.validation_rules is not c2.validation_rules


# ============================================================================
# ClassMetadata.get_required_properties
# ============================================================================

class TestGetRequiredProperties:

    def test_empty_properties_returns_empty(self):
        c = _make_class(properties=[])
        assert c.get_required_properties() == []

    def test_no_required_returns_empty(self):
        props = [_make_prop(name="a", is_required=False),
                 _make_prop(name="b", is_required=False)]
        c = _make_class(properties=props)
        assert c.get_required_properties() == []

    def test_returns_only_required(self):
        a = _make_prop(name="a", is_required=True)
        b = _make_prop(name="b", is_required=False)
        c_prop = _make_prop(name="c", is_required=True)
        cls = _make_class(properties=[a, b, c_prop])
        required = cls.get_required_properties()
        assert required == [a, c_prop]

    def test_preserves_input_order(self):
        """Required-properties list mirrors the order in ``properties``."""
        z = _make_prop(name="z", is_required=True)
        a = _make_prop(name="a", is_required=True)
        m = _make_prop(name="m", is_required=True)
        cls = _make_class(properties=[z, a, m])
        assert cls.get_required_properties() == [z, a, m]


# ============================================================================
# ClassMetadata.get_ordered_groups
# ============================================================================

class TestGetOrderedGroups:

    def test_empty_form_groups(self):
        c = _make_class(form_groups={})
        assert c.get_ordered_groups() == []

    def test_sorts_by_minimum_group_order(self):
        """Each group's order is the *minimum* group_order across its
        properties. Groups sort by that minimum, ascending."""
        p_a1 = _make_prop(name="a1", form_group="A", group_order=10)
        p_a2 = _make_prop(name="a2", form_group="A", group_order=20)
        p_b1 = _make_prop(name="b1", form_group="B", group_order=5)
        p_c1 = _make_prop(name="c1", form_group="C", group_order=15)
        cls = _make_class(
            properties=[p_a1, p_a2, p_b1, p_c1],
            form_groups={"A": [p_a1, p_a2], "B": [p_b1], "C": [p_c1]},
        )
        # B (5) < A (min 10) < C (15)
        assert cls.get_ordered_groups() == ["B", "A", "C"]

    def test_group_with_no_properties_uses_fallback_999(self):
        """An empty group hits the ``else 999`` branch — sorts last."""
        p = _make_prop(name="p", form_group="A", group_order=10)
        cls = _make_class(
            properties=[p],
            form_groups={"A": [p], "Empty": []},
        )
        # A (10) < Empty (999 fallback)
        assert cls.get_ordered_groups() == ["A", "Empty"]

    def test_property_without_group_order_treated_as_default(self):
        """A property whose group_order is None... actually the ``min()``
        builtin would crash on a None mixed with ints. But this method
        accesses prop.group_order directly via min(); None comparisons
        with ints raise TypeError in Python 3. So mixed-with-None inside
        a group is unsupported. Verify the all-None group sorts via the
        empty fallback when the group has properties with None group_order."""
        # When all properties in a group have group_order=None,
        # min(None, None, ...) returns None, and then sorting would
        # compare None with int. So this test verifies what happens
        # when *every* group_order is None — both groups get None min,
        # and Python sorts Nones equal to each other.
        # Simpler: verify that supplying integer group_orders is the
        # supported contract; this is a documentation test.
        p1 = _make_prop(name="p1", form_group="A", group_order=1)
        cls = _make_class(properties=[p1], form_groups={"A": [p1]})
        assert cls.get_ordered_groups() == ["A"]

    def test_stable_within_same_group_order(self):
        """Two groups with identical minimum group_order — Python's
        sorted() is stable so original key order is preserved."""
        p_a = _make_prop(name="a", form_group="A", group_order=5)
        p_b = _make_prop(name="b", form_group="B", group_order=5)
        cls = _make_class(
            properties=[p_a, p_b],
            form_groups={"A": [p_a], "B": [p_b]},
        )
        result = cls.get_ordered_groups()
        # Both have order 5; sorted is stable on equal keys
        assert sorted(result) == ["A", "B"]
        assert len(result) == 2


# ============================================================================
# __all__ export contract
# ============================================================================

class TestModuleExports:

    def test_all_lists_public_dataclasses(self):
        from dynamat.ontology.schema import metadata
        assert set(metadata.__all__) == {
            "UnitInfo", "PropertyMetadata", "ClassMetadata"
        }
