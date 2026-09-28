"""Tests for the QUDT Converter layered architecture.

Layer 1 — QUDTConverter: scalar/array conversion, SI auto-resolution
Layer 2 — PropertyUnitResolver: ontology-driven property unit lookup
Layer 3 — QVHelper: QuantityValue dict helpers
"""

from __future__ import annotations

import pytest
import numpy as np
from dynamat.ontology.qudt import (
    QUDTConverter, PropertyUnitResolver, QVHelper,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(scope="session")
def converter(qudt_manager):
    """Session-scoped QUDTConverter."""
    return QUDTConverter(qudt_manager)


@pytest.fixture(scope="session")
def resolver(ontology_manager, converter):
    """Session-scoped PropertyUnitResolver."""
    return PropertyUnitResolver(ontology_manager.graph, converter)


@pytest.fixture(scope="session")
def qv_helper(converter):
    """Session-scoped QVHelper."""
    return QVHelper(converter)


# ============================================================================
# Layer 1 — QUDTConverter
# ============================================================================

class TestQUDTConverterScalar:
    """Scalar conversion tests."""

    def test_convert_mm_to_m(self, converter):
        result = converter.convert(10.0, 'unit:MilliM', 'unit:M')
        assert pytest.approx(result, rel=1e-9) == 0.01

    def test_convert_mpa_to_pa(self, converter):
        result = converter.convert(100.0, 'unit:MegaPA', 'unit:PA')
        assert pytest.approx(result, rel=1e-9) == 1e8

    def test_convert_celsius_to_kelvin(self, converter):
        result = converter.convert(100.0, 'unit:DEG_C', 'unit:K')
        assert pytest.approx(result, rel=1e-6) == 373.15

    def test_convert_same_unit_noop(self, converter):
        result = converter.convert(42.0, 'unit:MilliM', 'unit:MilliM')
        assert result == 42.0

    def test_convert_full_uri(self, converter):
        result = converter.convert(
            1.0,
            'http://qudt.org/vocab/unit/MilliM',
            'http://qudt.org/vocab/unit/M',
        )
        assert pytest.approx(result, rel=1e-9) == 0.001

    def test_convert_invalid_unit_raises(self, converter):
        with pytest.raises(ValueError):
            converter.convert(1.0, 'unit:FakeUnit', 'unit:M')


class TestQUDTConverterToFromSI:
    """SI auto-resolution tests."""

    def test_to_si_length(self, converter):
        """MilliM → SI should give meters."""
        result = converter.to_si(10.0, 'unit:MilliM')
        assert pytest.approx(result, rel=1e-9) == 0.01

    def test_to_si_pressure(self, converter):
        """MegaPA → SI should give pascals."""
        result = converter.to_si(1.0, 'unit:MegaPA')
        assert pytest.approx(result, rel=1e-9) == 1e6

    def test_to_si_time(self, converter):
        """MilliSEC → SI should give seconds."""
        result = converter.to_si(1.0, 'unit:MilliSEC')
        assert pytest.approx(result, rel=1e-9) == 0.001

    def test_to_si_temperature(self, converter):
        """DEG_C → SI should give kelvin."""
        result = converter.to_si(0.0, 'unit:DEG_C')
        assert pytest.approx(result, rel=1e-6) == 273.15

    def test_to_si_already_si(self, converter):
        """M is already SI — should return unchanged."""
        result = converter.to_si(5.0, 'unit:M')
        assert result == 5.0

    def test_from_si_length(self, converter):
        """SI meters → MilliM."""
        result = converter.from_si(0.01, 'unit:MilliM')
        assert pytest.approx(result, rel=1e-9) == 10.0

    def test_from_si_pressure(self, converter):
        """SI pascals → MegaPA."""
        result = converter.from_si(1e6, 'unit:MegaPA')
        assert pytest.approx(result, rel=1e-9) == 1.0

    def test_to_si_project_defined_microstrain(self, converter):
        """dyn:MicroSTRAIN (not a QUDT unit) → SI gives plain strain."""
        result = converter.convert(1500.0, 'dyn:MicroSTRAIN', 'unit:UNITLESS')
        assert pytest.approx(result, rel=1e-9) == 1.5e-3

    def test_to_si_project_defined_pressure_rate(self, converter):
        """dyn:MegaPA-PER-SEC (not a QUDT unit) → Pa/s."""
        result = converter.to_si(2.0, 'https://dynamat.utep.edu/ontology#MegaPA-PER-SEC')
        assert pytest.approx(result, rel=1e-9) == 2e6

    def test_from_si_energy_density(self, converter):
        """SI J/m³ → MJ/m³, the strain-energy-density display unit."""
        result = converter.from_si(5e6, 'unit:MegaJ-PER-M3')
        assert pytest.approx(result, rel=1e-9) == 5.0

    def test_roundtrip_to_si_from_si(self, converter):
        """to_si then from_si should roundtrip."""
        original = 6.5
        si = converter.to_si(original, 'unit:MilliM')
        back = converter.from_si(si, 'unit:MilliM')
        assert pytest.approx(back, rel=1e-9) == original


class TestQUDTConverterSIResolution:
    """Tests for resolve_si_unit_for()."""

    def test_resolve_si_for_mm(self, converter):
        si = converter.resolve_si_unit_for('unit:MilliM')
        assert si == 'http://qudt.org/vocab/unit/M'

    def test_resolve_si_for_megapa(self, converter):
        si = converter.resolve_si_unit_for('unit:MegaPA')
        assert si == 'http://qudt.org/vocab/unit/PA'

    def test_resolve_si_for_millisec(self, converter):
        si = converter.resolve_si_unit_for('unit:MilliSEC')
        assert si == 'http://qudt.org/vocab/unit/SEC'

    def test_resolve_si_for_project_defined_unit(self, converter):
        si = converter.resolve_si_unit_for('dyn:MegaPA-PER-SEC')
        assert si == 'http://qudt.org/vocab/unit/PA-PER-SEC'

    def test_resolve_si_for_already_si(self, converter):
        """M is already SI — should return itself."""
        si = converter.resolve_si_unit_for('unit:M')
        assert si == 'http://qudt.org/vocab/unit/M'

    def test_resolve_caches_result(self, converter):
        """Calling twice should use cache."""
        si1 = converter.resolve_si_unit_for('unit:MilliM')
        si2 = converter.resolve_si_unit_for('unit:MilliM')
        assert si1 == si2

    def test_resolve_unknown_unit_raises(self, converter):
        with pytest.raises(ValueError):
            converter.resolve_si_unit_for('unit:TotallyFakeUnit')


class TestQUDTConverterArray:
    """Array conversion tests."""

    def test_array_convert_ratio_scale(self, converter):
        arr = np.array([1.0, 2.0, 3.0])
        result = converter.convert_array(arr, 'unit:MilliM', 'unit:M')
        expected = np.array([0.001, 0.002, 0.003])
        np.testing.assert_allclose(result, expected, rtol=1e-9)

    def test_array_to_si(self, converter):
        arr = np.array([100.0, 200.0])
        result = converter.array_to_si(arr, 'unit:MegaPA')
        expected = np.array([1e8, 2e8])
        np.testing.assert_allclose(result, expected, rtol=1e-9)

    def test_array_from_si(self, converter):
        arr = np.array([1e8, 2e8])
        result = converter.array_from_si(arr, 'unit:MegaPA')
        expected = np.array([100.0, 200.0])
        np.testing.assert_allclose(result, expected, rtol=1e-9)

    def test_array_interval_scale(self, converter):
        """Temperature array conversion (interval scale)."""
        arr = np.array([0.0, 100.0])
        result = converter.convert_array(arr, 'unit:DEG_C', 'unit:K')
        expected = np.array([273.15, 373.15])
        np.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_array_same_unit_returns_copy(self, converter):
        arr = np.array([1.0, 2.0])
        result = converter.convert_array(arr, 'unit:M', 'unit:M')
        np.testing.assert_array_equal(result, arr)
        assert result is not arr  # should be a copy


class TestQUDTConverterFactor:
    """Conversion factor tests."""

    def test_factor_mm_to_m(self, converter):
        factor = converter.get_conversion_factor('unit:MilliM', 'unit:M')
        assert pytest.approx(factor, rel=1e-9) == 0.001

    def test_factor_mpa_to_pa(self, converter):
        factor = converter.get_conversion_factor('unit:MegaPA', 'unit:PA')
        assert pytest.approx(factor, rel=1e-9) == 1e6

    def test_factor_same_unit(self, converter):
        factor = converter.get_conversion_factor('unit:M', 'unit:M')
        assert factor == 1.0

    def test_factor_temperature_raises(self, converter):
        """Interval-scale units should raise."""
        with pytest.raises(ValueError, match="ratio-scale"):
            converter.get_conversion_factor('unit:DEG_C', 'unit:K')

    def test_factor_matches_hardcoded_values(self, converter):
        """Verify QUDT-computed factors match the old hardcoded values."""
        assert pytest.approx(
            converter.get_conversion_factor('unit:MegaPA', 'unit:PA'), rel=1e-9
        ) == 1e6
        assert pytest.approx(
            converter.get_conversion_factor('unit:MilliM', 'unit:M'), rel=1e-9
        ) == 0.001
        assert pytest.approx(
            converter.get_conversion_factor('unit:MilliSEC', 'unit:SEC'), rel=1e-9
        ) == 0.001
        assert pytest.approx(
            converter.get_conversion_factor('unit:PER-MilliSEC', 'unit:PER-SEC'), rel=1e-9
        ) == 1000.0


# ============================================================================
# Layer 2 — PropertyUnitResolver
# ============================================================================

class TestPropertyUnitResolver:
    """Tests for ontology-driven property unit lookup."""

    def test_get_property_unit_specimen_length(self, resolver):
        unit = resolver.get_property_unit('dyn:hasOriginalLength')
        assert unit is not None
        assert 'MilliM' in unit

    def test_get_property_unit_specimen_diameter(self, resolver):
        unit = resolver.get_property_unit('dyn:hasOriginalDiameter')
        assert unit is not None
        assert 'MilliM' in unit

    def test_get_property_unit_specimen_mass(self, resolver):
        unit = resolver.get_property_unit('dyn:hasOriginalMass')
        assert unit is not None
        assert 'GM' in unit

    def test_get_property_quantity_kind_length(self, resolver):
        qk = resolver.get_property_quantity_kind('dyn:hasOriginalLength')
        assert qk is not None
        assert 'Length' in qk

    def test_get_property_unit_nonexistent(self, resolver):
        unit = resolver.get_property_unit('dyn:hasNonExistentProperty')
        assert unit is None

    def test_property_value_to_si(self, resolver):
        """6.5 mm → 0.0065 m."""
        result = resolver.property_value_to_si(6.5, 'dyn:hasOriginalLength')
        assert pytest.approx(result, rel=1e-9) == 0.0065

    def test_property_value_from_si(self, resolver):
        """0.0065 m → 6.5 mm."""
        result = resolver.property_value_from_si(0.0065, 'dyn:hasOriginalLength')
        assert pytest.approx(result, rel=1e-9) == 6.5

    def test_property_roundtrip(self, resolver):
        original = 12.7
        si = resolver.property_value_to_si(original, 'dyn:hasOriginalDiameter')
        back = resolver.property_value_from_si(si, 'dyn:hasOriginalDiameter')
        assert pytest.approx(back, rel=1e-9) == original

    def test_property_no_unit_returns_unchanged(self, resolver):
        """Property without dyn:hasUnit should return value unchanged."""
        result = resolver.property_value_to_si(42.0, 'dyn:hasNonExistentProperty')
        assert result == 42.0

    def test_property_array_to_si(self, resolver):
        arr = np.array([6.5, 12.7, 25.4])
        result = resolver.property_array_to_si(arr, 'dyn:hasOriginalLength')
        expected = np.array([0.0065, 0.0127, 0.0254])
        np.testing.assert_allclose(result, expected, rtol=1e-9)


# ============================================================================
# Layer 3 — QVHelper
# ============================================================================

class TestQVHelper:
    """Tests for QuantityValue dict helpers."""

    def test_qv_to_si_widget_format(self, qv_helper):
        """Test with QuantityValueWidget.getData() format."""
        data = {
            'value': 6.5,
            'unit': 'http://qudt.org/vocab/unit/MilliM',
            'unit_symbol': 'mm',
            'quantity_kind': 'http://qudt.org/vocab/quantitykind/Length',
            'pattern': 'quantity_value',
            'uncertainty': None,
        }
        result = qv_helper.qv_to_si(data)
        assert pytest.approx(result, rel=1e-9) == 0.0065

    def test_qv_to_si_query_builder_format(self, qv_helper):
        """Test with the shared graph reader's format (quantity_helpers.extract_quantity_value_dict)."""
        data = {
            'value': 200.0,
            'unit': 'http://qudt.org/vocab/unit/MegaPA',
            'pattern': 'quantity_value',
        }
        result = qv_helper.qv_to_si(data)
        assert pytest.approx(result, rel=1e-9) == 2e8

    def test_qv_to_si_prefixed_uri(self, qv_helper):
        """Test with prefixed unit URI."""
        data = {'value': 10.0, 'unit': 'unit:MilliM'}
        result = qv_helper.qv_to_si(data)
        assert pytest.approx(result, rel=1e-9) == 0.01

    def test_convert_qv_to_specific_unit(self, qv_helper):
        data = {'value': 10.0, 'unit': 'unit:MilliM'}
        result = qv_helper.convert_qv(data, 'unit:CentiM')
        assert pytest.approx(result, rel=1e-6) == 1.0

    def test_qv_from_si(self, qv_helper):
        data = {'value': 6.5, 'unit': 'unit:MilliM'}
        result = qv_helper.qv_from_si(0.0065, data)
        assert pytest.approx(result, rel=1e-9) == 6.5

    def test_qv_missing_value_raises(self, qv_helper):
        with pytest.raises(KeyError, match="value"):
            qv_helper.qv_to_si({'unit': 'unit:M'})

    def test_qv_missing_unit_raises(self, qv_helper):
        with pytest.raises(KeyError, match="unit"):
            qv_helper.qv_to_si({'value': 1.0})

    def test_qv_roundtrip(self, qv_helper):
        data = {'value': 283.53, 'unit': 'unit:MilliM2'}
        si = qv_helper.qv_to_si(data)
        back = qv_helper.qv_from_si(si, data)
        assert pytest.approx(back, rel=1e-9) == 283.53
