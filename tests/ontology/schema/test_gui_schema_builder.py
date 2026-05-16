"""Unit tests for dynamat.ontology.schema.gui_schema_builder.

GUISchemaBuilder produces the ``ClassMetadata`` payload that every form
builder in the GUI consumes. Tests exercise the public API against the
real session-scoped ``ontology_manager`` fixture so the data shapes
match what production code receives.

Validates that:
- ``get_class_metadata_for_form`` returns a fully populated
  ``ClassMetadata`` for known classes (Specimen, Material, SHPBCompression).
- Property metadata is inferred correctly (data_type, default_unit,
  measurement-property flag, widget hints).
- Form groups exist and the ordering helper returns them sorted.
- Inheritance is honoured — subclass metadata includes inherited
  properties from parent classes.
- ``get_selector_roles`` and ``get_display_properties`` return correctly
  structured lists for classes that carry the relevant annotations.
- ``get_statistics`` returns the full TypedDict shape with all four
  top-level sections; ``get_class_metadata_summary`` aggregates the
  flat summary.
"""

import pytest

from dynamat.ontology import ClassMetadata, PropertyMetadata


# ============================================================================
# get_class_metadata_for_form — core API
# ============================================================================

class TestGetClassMetadataForForm:
    """The headline API consumed by every form builder."""

    def test_specimen_metadata_basic_shape(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        assert isinstance(metadata, ClassMetadata)
        assert metadata.uri == class_uri
        assert metadata.label == "Specimen"
        assert len(metadata.properties) > 0
        assert len(metadata.form_groups) > 0

    def test_material_metadata_returns_class_metadata(self, ontology_manager):
        """A different class — same return type."""
        class_uri = str(ontology_manager.DYN.Material)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        assert isinstance(metadata, ClassMetadata)
        assert metadata.uri == class_uri

    def test_property_metadata_inference(self, ontology_manager):
        """OriginalLength: measurement, double, has default unit."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        length_prop = next(
            (p for p in metadata.properties if "OriginalLength" in p.name),
            None,
        )
        assert length_prop is not None
        assert isinstance(length_prop, PropertyMetadata)
        assert length_prop.data_type == "double"
        assert length_prop.is_measurement_property is True
        assert length_prop.default_unit is not None
        assert "unit:MilliM" in length_prop.default_unit

    def test_properties_have_form_group_assigned(self, ontology_manager):
        """Every property in the result must have a form_group — properties
        without one are filtered upstream before reaching ClassMetadata."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        for prop in metadata.properties:
            assert prop.form_group, (
                f"Property {prop.name} has no form_group — should have been "
                f"filtered upstream"
            )

    def test_form_groups_have_specimen_groups(self, ontology_manager):
        """Standard groups defined in specimen_class.ttl must be present."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        group_names = set(metadata.form_groups.keys())
        assert "Identification" in group_names
        assert "GeometryDimensions" in group_names

    def test_get_ordered_groups_returns_sorted(self, ontology_manager):
        """Identification should appear at or near the top of the order."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        groups = metadata.get_ordered_groups()
        assert "Identification" in groups[:2]

    def test_properties_carry_uri_and_display_name(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        for prop in metadata.properties:
            assert prop.uri.startswith("http"), f"{prop.name} has bad URI"
            assert prop.display_name, f"{prop.name} has no display_name"

    def test_subclass_inherits_properties(self, ontology_manager):
        """SHPBCompression inherits from MechanicalTest / Activity / Entity.
        Its metadata must include properties from those parent classes."""
        class_uri = str(ontology_manager.DYN.SHPBCompression)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        prop_names = [p.name for p in metadata.properties]
        # From Entity (via hasName/hasTestID)
        assert "hasTestID" in prop_names
        # From Activity
        assert "hasUser" in prop_names
        # From MechanicalTest
        assert "hasTestDate" in prop_names
        # SHPBCompression-specific
        assert "hasStrikerVelocity" in prop_names

    def test_property_set_is_unique(self, ontology_manager):
        """Inheritance must not produce duplicate property entries."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        names = [p.name for p in metadata.properties]
        assert len(names) == len(set(names)), (
            f"Duplicate properties detected: "
            f"{[n for n in names if names.count(n) > 1]}"
        )


# ============================================================================
# Form group ordering
# ============================================================================

class TestFormGroupOrdering:

    def test_groups_sorted_by_minimum_group_order(self, ontology_manager):
        """get_ordered_groups uses the min ``group_order`` per group."""
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        ordered = metadata.get_ordered_groups()
        # Compute expected order from the live data
        def group_order(group_name: str) -> int:
            props = metadata.form_groups.get(group_name, [])
            orders = [p.group_order for p in props if p.group_order is not None]
            return min(orders) if orders else 999
        expected = sorted(metadata.form_groups.keys(), key=group_order)
        assert ordered == expected

    def test_every_group_has_at_least_one_property(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        metadata = ontology_manager.get_class_metadata_for_form(class_uri)
        for group, props in metadata.form_groups.items():
            assert len(props) > 0, f"Group {group} is empty in form_groups"


# ============================================================================
# get_selector_roles
# ============================================================================

class TestGetSelectorRoles:
    """``gui:hasSelectorRole`` annotations group properties for selector
    dialogs (column / detail / filter). Only classes whose properties
    carry these annotations return non-empty maps."""

    def test_returns_dict(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        roles = ontology_manager.gui_schema_builder.get_selector_roles(class_uri)
        assert isinstance(roles, dict)

    def test_role_entries_have_required_keys(self, ontology_manager):
        """When the class carries selector-role annotations, every entry
        in every role list has the TypedDict shape."""
        class_uri = str(ontology_manager.DYN.Specimen)
        roles = ontology_manager.gui_schema_builder.get_selector_roles(class_uri)
        for role_name, entries in roles.items():
            for entry in entries:
                assert "uri" in entry
                assert "display_name" in entry
                assert "display_order" in entry
                assert isinstance(entry["display_order"], int)

    def test_each_role_list_sorted_by_display_order(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        roles = ontology_manager.gui_schema_builder.get_selector_roles(class_uri)
        for role_name, entries in roles.items():
            orders = [e["display_order"] for e in entries]
            assert orders == sorted(orders), (
                f"Role {role_name} entries not sorted by display_order"
            )


# ============================================================================
# get_display_properties
# ============================================================================

class TestGetDisplayProperties:
    """``gui:hasDisplayName`` annotations mark read-only display properties."""

    def test_returns_list(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        props = ontology_manager.gui_schema_builder.get_display_properties(class_uri)
        assert isinstance(props, list)

    def test_entries_have_required_keys(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        props = ontology_manager.gui_schema_builder.get_display_properties(class_uri)
        for entry in props:
            assert "uri" in entry
            assert "display_name" in entry
            assert "display_order" in entry

    def test_sorted_by_display_order(self, ontology_manager):
        class_uri = str(ontology_manager.DYN.Specimen)
        props = ontology_manager.gui_schema_builder.get_display_properties(class_uri)
        orders = [p["display_order"] for p in props]
        assert orders == sorted(orders)


# ============================================================================
# get_statistics — TypedDict shape pinning
# ============================================================================

class TestGetStatistics:
    """Statistics payload is consumed by health dashboards + the
    OntologyManager.get_statistics aggregator."""

    def test_top_level_keys_exact(self, ontology_manager):
        # Trigger at least one metadata build first
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        stats = ontology_manager.gui_schema_builder.get_statistics()
        assert set(stats.keys()) == {
            "configuration", "execution", "health", "content"
        }

    def test_configuration_readiness_flags(self, ontology_manager):
        stats = ontology_manager.gui_schema_builder.get_statistics()
        cfg = stats["configuration"]
        assert cfg["sparql_executor_ready"] is True
        assert cfg["namespace_manager_ready"] is True
        assert cfg["cache_ready"] is True
        assert cfg["qudt_manager_ready"] is True
        assert isinstance(cfg["caching_enabled"], bool)

    def test_execution_section_after_builds(self, ontology_manager):
        # Build metadata for two distinct classes
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Material)
        )
        stats = ontology_manager.gui_schema_builder.get_statistics()
        ex = stats["execution"]
        # The build counters cover at least the two classes we triggered;
        # other tests in the session may have triggered more
        assert ex["metadata_builds"]["total_builds"] >= 2
        assert ex["metadata_builds"]["unique_classes"] >= 2
        assert isinstance(ex["property_extraction"]["by_class"], dict)
        assert isinstance(ex["property_extraction"]["average_properties_per_class"], float)
        assert isinstance(ex["form_groups"]["by_class"], dict)
        assert isinstance(ex["form_groups"]["average_groups_per_class"], float)

    def test_health_unit_lookup_success_rate_bounded(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        stats = ontology_manager.gui_schema_builder.get_statistics()
        h = stats["health"]
        unit_lookups = h["unit_lookups"]
        assert "success" in unit_lookups
        assert "failed" in unit_lookups
        assert "no_quantity_kind" in unit_lookups
        # Success rate is a fraction in [0, 1]
        assert 0.0 <= h["unit_lookup_success_rate"] <= 1.0

    def test_content_widget_type_inferences_is_dict(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        stats = ontology_manager.gui_schema_builder.get_statistics()
        wt = stats["content"]["widget_type_inferences"]
        assert isinstance(wt, dict)


# ============================================================================
# get_class_metadata_summary
# ============================================================================

class TestGetClassMetadataSummary:

    def test_summary_keys_exact(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        summary = ontology_manager.gui_schema_builder.get_class_metadata_summary()
        assert set(summary.keys()) == {
            "classes_processed",
            "total_properties_extracted",
            "total_form_groups",
            "unit_lookup_success_rate",
        }

    def test_summary_classes_processed_is_list(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        summary = ontology_manager.gui_schema_builder.get_class_metadata_summary()
        assert isinstance(summary["classes_processed"], list)
        # The specimen URI should be in the processed list
        assert any("Specimen" in c for c in summary["classes_processed"])

    def test_summary_totals_are_non_negative_ints(self, ontology_manager):
        ontology_manager.get_class_metadata_for_form(
            str(ontology_manager.DYN.Specimen)
        )
        summary = ontology_manager.gui_schema_builder.get_class_metadata_summary()
        assert summary["total_properties_extracted"] >= 0
        assert summary["total_form_groups"] >= 0

    def test_summary_success_rate_bounded(self, ontology_manager):
        summary = ontology_manager.gui_schema_builder.get_class_metadata_summary()
        assert 0.0 <= summary["unit_lookup_success_rate"] <= 1.0
