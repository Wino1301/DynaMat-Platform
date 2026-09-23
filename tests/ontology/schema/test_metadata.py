"""Unit tests for dynamat.ontology.schema.metadata.

Three dataclasses (UnitInfo, PropertyMetadata, ClassMetadata), the
shared ``order_form_groups`` function, and a private camelCase →
human-label helper. All pure-Python, no I/O. Tests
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
- ``order_form_groups`` (and ``ClassMetadata.get_ordered_groups``,
  which applies it) sorts groups by minimum ``group_order``, puts empty
  groups last, breaks ties alphabetically (case-insensitive), and
  raises a ``TypeError`` naming the group and properties when any
  property has ``group_order=None`` (no ``gui:hasGroupOrder``).
- Dataclass defaults use ``default_factory`` (no shared-mutable trap).
"""

import pytest

from dynamat.ontology.schema.metadata import (
    ClassMetadata,
    PropertyMetadata,
    UnitInfo,
    _extract_display_name,
    order_form_groups,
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
# order_form_groups / ClassMetadata.get_ordered_groups
# ============================================================================

class TestOrderFormGroups:
    """``order_form_groups`` is the single group-ordering implementation.

    ``ClassMetadata.get_ordered_groups`` and the layout layer's
    ``get_group_display_order`` both delegate to it, so the ordering
    rule and the missing-annotation error are pinned here once.
    """

    def test_empty_form_groups(self):
        assert order_form_groups({}) == []

    def test_sorts_by_minimum_group_order(self):
        """Each group's order is the *minimum* group_order across its
        properties. Groups sort by that minimum, ascending."""
        form_groups = {
            "A": [
                _make_prop(name="a1", form_group="A", group_order=10),
                _make_prop(name="a2", form_group="A", group_order=20),
            ],
            "B": [_make_prop(name="b1", form_group="B", group_order=5)],
            "C": [_make_prop(name="c1", form_group="C", group_order=15)],
        }
        # B (5) < A (min 10) < C (15)
        assert order_form_groups(form_groups) == ["B", "A", "C"]

    def test_minimum_pulls_group_forward(self):
        """One low-order property ahead of a high one pulls its group first."""
        form_groups = {
            "A": [
                _make_prop(name="a1", group_order=100),
                _make_prop(name="a2", group_order=1),
            ],
            "B": [_make_prop(name="b1", group_order=50)],
        }
        assert order_form_groups(form_groups) == ["A", "B"]

    def test_empty_group_sorts_last(self):
        form_groups = {
            "Empty": [],
            "A": [_make_prop(name="p", form_group="A", group_order=10)],
        }
        assert order_form_groups(form_groups) == ["A", "Empty"]

    def test_alphabetical_tiebreak_case_insensitive(self):
        """Equal minimum group_order: alphabetical, ignoring case, not
        insertion order (``Beta`` is inserted first)."""
        form_groups = {
            "Beta": [_make_prop(name="b", group_order=5)],
            "alpha": [_make_prop(name="a", group_order=5)],
        }
        assert order_form_groups(form_groups) == ["alpha", "Beta"]

    def test_group_without_group_order_raises_named_type_error(self):
        """Every property None: explicit TypeError, not min()'s opaque one."""
        form_groups = {
            "A": [_make_prop(name="a1", group_order=1)],
            "Unordered": [
                _make_prop(name="hasFirst", group_order=None),
                _make_prop(name="hasSecond", group_order=None),
            ],
        }
        with pytest.raises(TypeError) as excinfo:
            order_form_groups(form_groups)
        assert str(excinfo.value) == (
            "Cannot order form group 'Unordered': 2 of its 2 properties have no "
            "gui:hasGroupOrder (group_order is None): hasFirst, hasSecond"
        )

    def test_partially_unordered_group_also_raises(self):
        """One None among ordered properties is still a missing annotation,
        and min() over a mixed int/None list would fail opaquely too."""
        form_groups = {
            "Mixed": [
                _make_prop(name="hasOrdered", group_order=3),
                _make_prop(name="hasLoose", group_order=None),
            ],
        }
        with pytest.raises(
            TypeError, match=r"'Mixed': 1 of its 2 properties .*: hasLoose$"
        ):
            order_form_groups(form_groups)


class TestGetOrderedGroups:
    """``ClassMetadata.get_ordered_groups`` applies ``order_form_groups``
    to the class's own ``form_groups``."""

    def test_empty_form_groups(self):
        c = _make_class(form_groups={})
        assert c.get_ordered_groups() == []

    def test_orders_class_form_groups(self):
        p_a = _make_prop(name="a", form_group="A", group_order=10)
        p_b = _make_prop(name="b", form_group="B", group_order=5)
        cls = _make_class(
            properties=[p_a, p_b],
            form_groups={"A": [p_a], "Empty": [], "B": [p_b]},
        )
        assert cls.get_ordered_groups() == ["B", "A", "Empty"]

    def test_same_result_as_order_form_groups(self):
        """Tie-break included: the method is the shared function, not a copy."""
        p_z = _make_prop(name="z", form_group="Zeta", group_order=5)
        p_a = _make_prop(name="a", form_group="alpha", group_order=5)
        form_groups = {"Zeta": [p_z], "alpha": [p_a]}
        cls = _make_class(properties=[p_z, p_a], form_groups=form_groups)
        assert cls.get_ordered_groups() == order_form_groups(form_groups)
        assert cls.get_ordered_groups() == ["alpha", "Zeta"]

    def test_missing_group_order_raises(self):
        """The method surfaces the named TypeError rather than min()'s
        ``'<' not supported between 'NoneType' and 'int'``."""
        p = _make_prop(name="hasLoose", form_group="G", group_order=None)
        cls = _make_class(properties=[p], form_groups={"G": [p]})
        with pytest.raises(TypeError, match=r"Cannot order form group 'G'"):
            cls.get_ordered_groups()


# ============================================================================
# __all__ export contract
# ============================================================================

class TestModuleExports:

    def test_all_lists_public_api(self):
        """The three dataclasses plus the shared group-ordering function."""
        from dynamat.ontology.schema import metadata
        assert set(metadata.__all__) == {
            "UnitInfo", "PropertyMetadata", "ClassMetadata", "order_form_groups",
        }
