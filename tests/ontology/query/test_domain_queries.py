"""Unit tests for dynamat.ontology.query.domain_queries.

DomainQueries wraps SPARQLExecutor with high-level queries in domain
terms (materials, specimens, tests, series types) plus a unit-conversion
façade backed by ``PropertyUnitResolver``. Tests use the real
session-scoped ``ontology_manager`` fixture so the queries run against
the actual platform ontology graph.

Validates that:
- Unit-conversion façade resolves ``dyn:hasUnit`` per property,
  converts scalars and numpy arrays to/from SI, and emits a one-shot
  warning per property that lacks the annotation.
- Quantity-kind façade reads ``qudt:hasQuantityKind`` per property,
  resolves a kind's SI unit, and finds the power-composed unit of a
  length unit (``MilliM`` -> ``MilliM2``), rejecting offset units.
- ``get_all_classes``, ``get_all_individuals``, and
  ``get_class_hierarchy`` return the expected base shapes against the
  loaded ontology.
- ``get_instances_of_class`` returns the canonical ``InstanceResult``
  TypedDict shape, with inheritance respected when
  ``include_subclasses=True``.
- ``get_available_materials`` includes the known A356 / Al6061-T6
  entries.
- ``find_specimens`` and ``find_tests`` return lists; filter-application
  paths execute without raising.
- Series-metadata methods return the documented dict shape for the
  SHPB pipeline (raw + windowed entries with unit / quantity_kind
  pointers).
- ``get_individual_properties_with_labels`` returns labelled property
  entries for known catalog individuals.
"""

import logging

import numpy as np
import pytest

from dynamat.ontology.types import InstanceResult


# ``require_user_materials`` — the skip-when-no-user-data guard — is a
# shared fixture defined in the top-level tests/conftest.py.


# ============================================================================
# Unit conversion façade — the load-bearing SHPB interface
# ============================================================================

class TestUnitConversionFacade:
    """``DomainQueries.convert_property_*`` is the only correct
    boundary for property-bound unit conversion. Pinned because it's
    referenced from MEMORY.md as the canonical pattern."""

    def test_get_property_unit_known_property(self, ontology_manager):
        unit = ontology_manager.domain_queries.get_property_unit(
            "dyn:hasOriginalLength"
        )
        assert unit is not None
        assert "MilliM" in unit

    def test_get_property_unit_missing_annotation_returns_none(
        self, ontology_manager,
    ):
        """A property that doesn't carry dyn:hasUnit → None + one-shot warning."""
        # hasSpecimenID is a string property; no dyn:hasUnit
        unit = ontology_manager.domain_queries.get_property_unit(
            "dyn:hasSpecimenID"
        )
        assert unit is None

    def test_convert_scalar_to_si_length(self, ontology_manager):
        """hasOriginalLength stored in mm; 10.0 mm → 0.01 m in SI."""
        result = ontology_manager.domain_queries.convert_property_to_si(
            10.0, "dyn:hasOriginalLength"
        )
        assert result == pytest.approx(0.01)

    def test_convert_scalar_from_si_length(self, ontology_manager):
        """Round-trip: 0.01 m → 10 mm."""
        result = ontology_manager.domain_queries.convert_property_from_si(
            0.01, "dyn:hasOriginalLength"
        )
        assert result == pytest.approx(10.0)

    def test_convert_scalar_round_trip(self, ontology_manager):
        """to_si + from_si should be identity."""
        original = 42.0
        si = ontology_manager.domain_queries.convert_property_to_si(
            original, "dyn:hasOriginalLength"
        )
        back = ontology_manager.domain_queries.convert_property_from_si(
            si, "dyn:hasOriginalLength"
        )
        assert back == pytest.approx(original)

    def test_convert_array_to_si_length(self, ontology_manager):
        """numpy array conversion mirrors scalar conversion element-wise."""
        arr = np.array([1.0, 10.0, 100.0])
        si = ontology_manager.domain_queries.convert_property_array_to_si(
            arr, "dyn:hasOriginalLength"
        )
        assert si == pytest.approx(np.array([0.001, 0.01, 0.1]))

    def test_convert_array_from_si_length(self, ontology_manager):
        si = np.array([0.001, 0.01, 0.1])
        result = ontology_manager.domain_queries.convert_property_array_from_si(
            si, "dyn:hasOriginalLength"
        )
        assert result == pytest.approx(np.array([1.0, 10.0, 100.0]))

    def test_convert_missing_unit_passthrough_scalar(self, ontology_manager):
        """When the property has no dyn:hasUnit, conversion returns the
        value unchanged (with a one-shot logged warning)."""
        value = 12.34
        result = ontology_manager.domain_queries.convert_property_to_si(
            value, "dyn:hasSpecimenID"
        )
        assert result == value

    def test_convert_missing_unit_passthrough_array(self, ontology_manager):
        arr = np.array([1.0, 2.0, 3.0])
        result = ontology_manager.domain_queries.convert_property_array_to_si(
            arr, "dyn:hasSpecimenID"
        )
        assert result is arr  # passthrough — same object

    def test_missing_unit_warning_is_one_shot(
        self, ontology_manager, caplog,
    ):
        """A property without dyn:hasUnit warns once per session, not on
        every call. Pins the ``_warned_missing_units`` guard."""
        # Clear the per-property guard set so this test is deterministic
        ontology_manager.domain_queries._warned_missing_units.discard(
            "dyn:hasSpecimenID"
        )
        with caplog.at_level(logging.WARNING):
            # First call: warning fires
            ontology_manager.domain_queries.get_property_unit("dyn:hasSpecimenID")
            warnings_after_first = sum(
                1 for r in caplog.records if "hasSpecimenID" in r.message
            )
            # Second call: no new warning
            ontology_manager.domain_queries.get_property_unit("dyn:hasSpecimenID")
            warnings_after_second = sum(
                1 for r in caplog.records if "hasSpecimenID" in r.message
            )
        assert warnings_after_first >= 1
        assert warnings_after_first == warnings_after_second


# ============================================================================
# Quantity-kind façade — compositional display-unit derivation
# ============================================================================

_QK = "http://qudt.org/vocab/quantitykind/"
_UNIT = "http://qudt.org/vocab/unit/"


class TestQuantityKindFacade:
    """Kind-level lookups consumed by ``DependencyManager`` to pick a
    calculated area's display unit from its length inputs."""

    def test_property_quantity_kind_area(self, ontology_manager):
        qk = ontology_manager.domain_queries.get_property_quantity_kind(
            "dyn:hasOriginalCrossSection"
        )
        assert qk == _QK + "Area"

    def test_property_quantity_kind_length(self, ontology_manager):
        qk = ontology_manager.domain_queries.get_property_quantity_kind(
            "dyn:hasOriginalDiameter"
        )
        assert qk == _QK + "Length"

    def test_property_quantity_kind_accepts_full_uri(self, ontology_manager):
        qk = ontology_manager.domain_queries.get_property_quantity_kind(
            "https://dynamat.utep.edu/ontology#hasOriginalWidth"
        )
        assert qk == _QK + "Length"

    def test_property_quantity_kind_unknown_property_is_none(
        self, ontology_manager,
    ):
        assert ontology_manager.domain_queries.get_property_quantity_kind(
            "dyn:hasNoSuchPropertyAnywhere"
        ) is None

    def test_si_unit_for_area(self, ontology_manager):
        assert ontology_manager.domain_queries.get_si_unit_for_quantity_kind(
            _QK + "Area"
        ) == _UNIT + "M2"

    def test_si_unit_for_prefixed_kind(self, ontology_manager):
        assert ontology_manager.domain_queries.get_si_unit_for_quantity_kind(
            "qkdv:Length"
        ) == _UNIT + "M"

    def test_si_unit_for_unknown_kind_is_none(self, ontology_manager):
        assert ontology_manager.domain_queries.get_si_unit_for_quantity_kind(
            _QK + "NoSuchKind"
        ) is None

    @pytest.mark.parametrize("base, expected", [
        ("unit:MilliM", "MilliM2"),
        ("unit:IN", "IN2"),
        (_UNIT + "CentiM", "CentiM2"),
    ])
    def test_compositional_unit_squares_length(
        self, ontology_manager, base, expected,
    ):
        assert ontology_manager.domain_queries.find_compositional_unit(
            base, _QK + "Area", power=2,
        ) == _UNIT + expected

    def test_compositional_unit_accepts_prefixed_kind(self, ontology_manager):
        """The target kind is normalised like the base unit; a prefixed
        ``qkdv:Area`` used to miss the full-URI-keyed kind index and
        return ``None``."""
        assert ontology_manager.domain_queries.find_compositional_unit(
            "unit:MilliM", "qkdv:Area", power=2,
        ) == _UNIT + "MilliM2"

    def test_compositional_unit_rejects_offset_unit(self, ontology_manager):
        """A non-zero-offset (interval-scale) base unit has no power."""
        assert ontology_manager.domain_queries.find_compositional_unit(
            "unit:DEG_C", _QK + "Area", power=2,
        ) is None

    def test_compositional_unit_unknown_base_is_none(self, ontology_manager):
        assert ontology_manager.domain_queries.find_compositional_unit(
            "unit:NoSuchUnit", _QK + "Area", power=2,
        ) is None


# ============================================================================
# Ontology exploration
# ============================================================================

class TestOntologyExploration:

    def test_get_all_classes_returns_nonempty_list(self, ontology_manager):
        classes = ontology_manager.domain_queries.get_all_classes()
        assert isinstance(classes, list)
        assert len(classes) > 0

    def test_get_all_classes_sorted_and_unique(self, ontology_manager):
        classes = ontology_manager.domain_queries.get_all_classes()
        assert classes == sorted(set(classes))

    def test_get_all_classes_includes_known(self, ontology_manager):
        classes = ontology_manager.domain_queries.get_all_classes()
        assert any("Specimen" in c for c in classes)
        assert any("Material" in c for c in classes)
        assert any("MechanicalTest" in c for c in classes)

    def test_get_all_individuals_returns_list(self, ontology_manager):
        individuals = ontology_manager.domain_queries.get_all_individuals()
        assert isinstance(individuals, list)
        assert len(individuals) > 0

    def test_get_class_hierarchy_default_root(self, ontology_manager):
        """No root_class → defaults to dyn:Entity."""
        hierarchy = ontology_manager.domain_queries.get_class_hierarchy()
        assert isinstance(hierarchy, dict)
        # Every value is a list of child URIs
        for parent, children in hierarchy.items():
            assert isinstance(children, list)

    def test_get_class_hierarchy_explicit_root(self, ontology_manager):
        """Explicit root → only that subtree."""
        hierarchy = ontology_manager.domain_queries.get_class_hierarchy(
            root_class=str(ontology_manager.DYN.MechanicalTest),
        )
        assert isinstance(hierarchy, dict)


class TestGetInstancesOfClass:

    def test_returns_instance_result_shape(
        self, ontology_manager, require_user_materials,
    ):
        """Each entry has the canonical InstanceResult TypedDict shape."""
        class_uri = str(ontology_manager.DYN.Material)
        instances = ontology_manager.domain_queries.get_instances_of_class(class_uri)
        assert len(instances) > 0
        for inst in instances:
            assert "uri" in inst
            assert "name" in inst
            assert "label" in inst
            assert isinstance(inst["uri"], str)
            assert isinstance(inst["name"], str)

    def test_include_subclasses_true_yields_more(self, ontology_manager):
        """With subclasses → more instances than without (when subclasses exist
        and have instances)."""
        class_uri = str(ontology_manager.DYN.Material)
        with_sub = ontology_manager.domain_queries.get_instances_of_class(
            class_uri, include_subclasses=True,
        )
        without_sub = ontology_manager.domain_queries.get_instances_of_class(
            class_uri, include_subclasses=False,
        )
        # With subclasses ≥ without subclasses (Material has subclasses w/ instances)
        assert len(with_sub) >= len(without_sub)

    def test_prefixed_class_uri_matches_full(
        self, ontology_manager, require_user_materials,
    ):
        """Prefixed and bare spellings resolve to the full class URI.

        Before the fix the prefixed string was bound as the opaque IRI
        ``<dyn:Material>`` and silently returned ``[]``.  All three
        spellings must share one cache entry keyed on the full URI.
        """
        dq = ontology_manager.domain_queries
        dq.clear_caches()
        full_uri = str(ontology_manager.DYN.Material)

        full = dq.get_instances_of_class(full_uri)
        prefixed = dq.get_instances_of_class("dyn:Material")
        bare = dq.get_instances_of_class("Material")

        assert len(full) > 0
        assert prefixed == full
        assert bare == full
        assert list(dq._instances_cache) == [(full_uri, True)]

    def test_manager_get_all_individuals_accepts_prefixed(
        self, ontology_manager, require_user_materials,
    ):
        """The documented ``get_all_individuals("dyn:Material")`` example works."""
        prefixed = ontology_manager.get_all_individuals("dyn:Material")
        full = ontology_manager.get_all_individuals(str(ontology_manager.DYN.Material))
        assert len(prefixed) > 0
        assert prefixed == full

    def test_unknown_class_returns_empty(self, ontology_manager):
        instances = ontology_manager.domain_queries.get_instances_of_class(
            "https://dynamat.utep.edu/ontology#NoSuchClass"
        )
        assert instances == []

    def test_second_call_uses_cache(self, ontology_manager):
        """Repeat calls hit the in-process cache, not the SPARQL graph."""
        dq = ontology_manager.domain_queries
        dq.clear_caches()  # start clean

        class_uri = str(ontology_manager.DYN.Material)
        first = dq.get_instances_of_class(class_uri)

        # Cache populated by the first call
        assert (class_uri, True) in dq._instances_cache

        # Force a sentinel into the cache and verify the second call
        # returns it verbatim — proves no re-query happened.
        sentinel = [{"uri": "dyn:sentinel", "name": "sentinel", "label": ""}]
        dq._instances_cache[(class_uri, True)] = sentinel
        second = dq.get_instances_of_class(class_uri)
        assert second is sentinel

    def test_include_subclasses_keyed_separately(self, ontology_manager):
        """The two branches cache independently — flipping the flag
        must not return the other branch's result."""
        dq = ontology_manager.domain_queries
        dq.clear_caches()
        class_uri = str(ontology_manager.DYN.Material)

        with_sub = dq.get_instances_of_class(class_uri, include_subclasses=True)
        without_sub = dq.get_instances_of_class(class_uri, include_subclasses=False)

        # Both keys present, both lists referenced
        assert (class_uri, True) in dq._instances_cache
        assert (class_uri, False) in dq._instances_cache
        assert dq._instances_cache[(class_uri, True)] is with_sub
        assert dq._instances_cache[(class_uri, False)] is without_sub

    def test_clear_caches_drops_instance_cache(self, ontology_manager):
        dq = ontology_manager.domain_queries
        class_uri = str(ontology_manager.DYN.Material)
        dq.get_instances_of_class(class_uri)
        assert dq._instances_cache  # at least one entry

        dq.clear_caches()
        assert dq._instances_cache == {}

    def test_manager_clear_caches_propagates(self, ontology_manager):
        """OntologyManager.clear_caches() must reach the instance cache."""
        dq = ontology_manager.domain_queries
        class_uri = str(ontology_manager.DYN.Material)
        dq.get_instances_of_class(class_uri)
        assert dq._instances_cache

        ontology_manager.clear_caches()
        assert dq._instances_cache == {}


# ============================================================================
# Materials
# ============================================================================

class TestGetAvailableMaterials:

    def test_returns_nonempty_list(self, ontology_manager, require_user_materials):
        materials = ontology_manager.domain_queries.get_available_materials()
        assert isinstance(materials, list)
        assert len(materials) > 0

    def test_includes_known_material_al6061(
        self, ontology_manager, require_user_materials,
    ):
        materials = ontology_manager.domain_queries.get_available_materials()
        al6061 = next(
            (m for m in materials if "Al6061" in str(m.get("materialName", ""))),
            None,
        )
        assert al6061 is not None
        assert "materialCode" in al6061

    def test_rows_have_material_uri_key(self, ontology_manager):
        materials = ontology_manager.domain_queries.get_available_materials()
        for m in materials:
            assert "material" in m
            assert m["material"].startswith("http")


# ============================================================================
# Specimen + test queries
# ============================================================================

class TestFindSpecimens:

    def test_no_filters_returns_list(self, ontology_manager):
        result = ontology_manager.domain_queries.find_specimens()
        assert isinstance(result, list)

    def test_with_material_filter_returns_list(self, ontology_manager):
        """Filter execution path (literal-path STR coercion) must not raise."""
        result = ontology_manager.domain_queries.find_specimens(
            material_name="Al6061-T6"
        )
        assert isinstance(result, list)

    def test_with_shape_filter_returns_list(self, ontology_manager):
        """Filter execution path (URI resolution + binding) must not raise."""
        result = ontology_manager.domain_queries.find_specimens(
            shape="dyn:Cylindrical"
        )
        assert isinstance(result, list)


class TestFindTests:

    def test_no_filters_returns_list(self, ontology_manager):
        result = ontology_manager.domain_queries.find_tests()
        assert isinstance(result, list)

    def test_with_test_type_filter_returns_list(self, ontology_manager):
        """Test-type filter resolves dyn:SHPBCompression via NM and binds
        it as URIRef."""
        result = ontology_manager.domain_queries.find_tests(
            test_type="SHPBCompression"
        )
        assert isinstance(result, list)

    def test_with_date_range_returns_list(self, ontology_manager):
        from datetime import date
        result = ontology_manager.domain_queries.find_tests(
            date_from=date(2020, 1, 1),
            date_to=date(2030, 1, 1),
        )
        assert isinstance(result, list)


# ============================================================================
# Series-type metadata (SHPB pipeline contract)
# ============================================================================

class TestGetSeriesTypeMetadata:

    def test_returns_dict_keyed_by_column(self, ontology_manager):
        metadata = ontology_manager.domain_queries.get_series_type_metadata()
        assert isinstance(metadata, dict)
        assert len(metadata) > 0

    def test_entries_have_expected_keys(self, ontology_manager):
        metadata = ontology_manager.domain_queries.get_series_type_metadata()
        sample = next(iter(metadata.values()))
        expected = {
            "series_type", "quantity_kind", "unit", "legend_template",
            "class_uri", "requires_gauge",
        }
        # Required-keys subset; the dict may have additional metadata too
        assert expected.issubset(set(sample.keys()))

    def test_column_filter_narrows_results(self, ontology_manager):
        """``column_filter="_windowed"`` should return only entries whose
        column name contains that substring."""
        all_metadata = ontology_manager.domain_queries.get_series_type_metadata()
        windowed = ontology_manager.domain_queries.get_series_type_metadata(
            column_filter="_windowed",
        )
        assert len(windowed) <= len(all_metadata)
        for column_name in windowed:
            assert "_windowed" in column_name

    def test_predicted_stress_siblings_present(self, ontology_manager):
        # The analytic predicted-stress series are model-keyed siblings:
        # JC -> sigma_jc, ZA -> sigma_za (dyn:ZAPredictedStress, added so a
        # ZA run's surface column resolves to the σ_ZA legend).
        metadata = ontology_manager.domain_queries.get_series_type_metadata()
        assert "sigma_jc" in metadata
        assert "sigma_za" in metadata
        assert metadata["sigma_za"]["legend_template"] == "σ_ZA {test}"
        assert str(metadata["sigma_za"]["series_type"]).endswith("ZAPredictedStress")


class TestGetSeriesMetadataForShpb:

    def test_returns_dict_with_known_columns(self, ontology_manager):
        metadata = ontology_manager.domain_queries.get_series_metadata_for_shpb()
        assert "time" in metadata
        assert "incident" in metadata
        # Method-suffixed entries from {analysis_method} expansion
        assert "stress" in metadata or "stress_1w" in metadata

    def test_entries_have_required_keys(self, ontology_manager):
        metadata = ontology_manager.domain_queries.get_series_metadata_for_shpb()
        sample = metadata["time"]
        assert "unit" in sample
        assert "quantity_kind" in sample
        assert "class_uri" in sample
        assert "legend_name" in sample

    def test_analysis_method_expansion_produces_1w_and_3w(self, ontology_manager):
        """When the legend template contains ``{analysis_method}``, the
        entry is expanded into ``_1w`` + ``_3w`` siblings."""
        metadata = ontology_manager.domain_queries.get_series_metadata_for_shpb()
        # stress is a method-specific quantity
        has_1w = any(k.endswith("_1w") for k in metadata)
        has_3w = any(k.endswith("_3w") for k in metadata)
        assert has_1w
        assert has_3w


class TestGetWindowedSeriesMetadata:

    def test_returns_only_windowed(self, ontology_manager):
        metadata = ontology_manager.domain_queries.get_windowed_series_metadata()
        for column_name in metadata:
            assert "_windowed" in column_name

    def test_raw_source_mapping(self, ontology_manager):
        """``time_windowed → time``, ``incident_windowed → incident``, etc.
        Pins the hardcoded raw_source_mapping in the source."""
        metadata = ontology_manager.domain_queries.get_windowed_series_metadata()
        if "time_windowed" in metadata:
            assert metadata["time_windowed"]["raw_source"] == "time"
        if "incident_windowed" in metadata:
            assert metadata["incident_windowed"]["raw_source"] == "incident"
        if "reflected_windowed" in metadata:
            # Reflected pulse is measured on the incident bar
            assert metadata["reflected_windowed"]["raw_source"] == "incident"


class TestGetSeriesForClass:

    def test_returns_list_for_known_class(self, ontology_manager):
        """SHPBCompression has hasRawSeries links to time/incident/transmitted
        per the platform ontology."""
        series = ontology_manager.domain_queries.get_series_for_class(
            "dyn:SHPBCompression", "dyn:hasRawSeries",
        )
        assert isinstance(series, list)

    def test_entries_have_required_keys(self, ontology_manager):
        series = ontology_manager.domain_queries.get_series_for_class(
            "dyn:SHPBCompression", "dyn:hasRawSeries",
        )
        if series:  # only assert shape if there are entries
            for s in series:
                assert "series_type_uri" in s
                assert "label" in s
                assert "default_column_name" in s

    def test_unknown_class_returns_empty(self, ontology_manager):
        series = ontology_manager.domain_queries.get_series_for_class(
            "dyn:NonexistentClass", "dyn:hasRawSeries",
        )
        assert series == []


class TestGetRawSeriesForClass:
    """Thin wrapper over get_series_for_class with hardcoded relationship."""

    def test_delegates_to_get_series_for_class(self, ontology_manager):
        raw = ontology_manager.domain_queries.get_raw_series_for_class(
            "dyn:SHPBCompression"
        )
        via_general = ontology_manager.domain_queries.get_series_for_class(
            "dyn:SHPBCompression", "dyn:hasRawSeries",
        )
        # Same query → same results
        assert len(raw) == len(via_general)


class TestGetOptionalRawSeriesForClass:
    def test_shpb_lists_the_laser_gate_channel_only(self, ontology_manager):
        optional = ontology_manager.domain_queries.get_optional_raw_series_for_class("dyn:SHPBCompression")
        assert [s["default_column_name"] for s in optional] == ["laser"]
        assert optional[0]["series_type_uri"].endswith("#LaserGateSignal")
        required = ontology_manager.domain_queries.get_raw_series_for_class("dyn:SHPBCompression")
        assert "laser" not in {s["default_column_name"] for s in required}


# ============================================================================
# Individual property queries
# ============================================================================

class TestGetIndividualPropertiesWithLabels:

    def test_returns_dict_keyed_by_property_uri(
        self, ontology_manager, require_user_materials,
    ):
        material_uri = str(ontology_manager.DYN.Al6061_T6)
        props = ontology_manager.domain_queries.get_individual_properties_with_labels(
            material_uri,
            ["dyn:hasDensity", "dyn:hasElasticModulus"],
        )
        assert isinstance(props, dict)
        assert "dyn:hasDensity" in props

    def test_property_entry_has_label_and_unit_symbol(
        self, ontology_manager, require_user_materials,
    ):
        material_uri = str(ontology_manager.DYN.Al6061_T6)
        props = ontology_manager.domain_queries.get_individual_properties_with_labels(
            material_uri,
            ["dyn:hasDensity"],
        )
        density = props["dyn:hasDensity"]
        assert density["label"] == "Density"
        assert density["unit_symbol"] is not None

    def test_unknown_individual_returns_empty_or_none_values(
        self, ontology_manager,
    ):
        """An individual that has none of the requested properties should
        either return an empty dict or entries with None values — must
        not raise."""
        result = ontology_manager.domain_queries.get_individual_properties_with_labels(
            "https://dynamat.utep.edu/ontology#DoesNotExist",
            ["dyn:hasDensity"],
        )
        assert isinstance(result, dict)
