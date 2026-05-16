"""Unit tests for dynamat.ontology.qudt.qudt_manager (QUDTManager).

QUDTManager loads the QUDT vocabulary into a graph and exposes
unit-lookup + ratio/interval-scale conversion utilities. Tests use
the session-scoped ``qudt_manager`` fixture from conftest and exercise
unit resolution by URI shape (full + prefixed), bulk lookup by quantity
kind, both conversion scale modes, and the error path.

Validates that:
- Units resolve from full URIs and from ``unit:`` prefixed shorthand
  to the same QUDTUnit.
- ``get_units_for_quantity_kind`` returns every unit registered under
  the given quantity kind.
- Ratio-scale conversion (offset = 0) matches the textbook multiplier
  for IN -> MilliM (25.4 mm per inch).
- Interval-scale conversion (offset != 0) handles Celsius<->Kelvin and
  Fahrenheit<->Celsius correctly.
- Cross-quantity-kind conversions (e.g. length -> mass) log a warning
  rather than raising — the math is still attempted when multipliers
  exist.
- Unknown unit URIs raise ``ValueError`` with a "not found" message.
"""

import pytest


# ============================================================================
# Unit lookup by URI
# ============================================================================

class TestUnitLookup:

    def test_full_uri_returns_unit(self, qudt_manager):
        unit = qudt_manager.get_unit_by_uri("http://qudt.org/vocab/unit/MilliM")
        assert unit is not None
        assert unit.symbol == "mm"
        assert unit.label.lower() == "millimetre"

    def test_full_uri_quantity_kind_link(self, qudt_manager):
        unit = qudt_manager.get_unit_by_uri("http://qudt.org/vocab/unit/MilliM")
        assert "http://qudt.org/vocab/quantitykind/Length" in unit.quantity_kinds

    def test_prefixed_uri_returns_same_unit(self, qudt_manager):
        full = qudt_manager.get_unit_by_uri("http://qudt.org/vocab/unit/MilliM")
        prefixed = qudt_manager.get_unit_by_uri("unit:MilliM")
        assert prefixed is not None
        assert prefixed.symbol == full.symbol


# ============================================================================
# Bulk lookup by quantity kind
# ============================================================================

class TestGetUnitsForQuantityKind:

    def test_returns_nonempty_for_length(self, qudt_manager):
        units = qudt_manager.get_units_for_quantity_kind(
            "http://qudt.org/vocab/quantitykind/Length"
        )
        assert len(units) > 0

    def test_includes_common_length_units(self, qudt_manager):
        units = qudt_manager.get_units_for_quantity_kind(
            "http://qudt.org/vocab/quantitykind/Length"
        )
        symbols = {u.symbol for u in units}
        assert "m" in symbols
        assert "mm" in symbols
        assert "cm" in symbols


# ============================================================================
# Conversion — ratio-scale (offset = 0)
# ============================================================================

class TestRatioScaleConversion:
    """Ratio scales convert via a single multiplier; offset is always 0."""

    def test_inch_to_millimeter(self, qudt_manager):
        # 1 in = 25.4 mm exactly
        result = qudt_manager.convert_value(10.0, "unit:IN", "unit:MilliM")
        assert result == pytest.approx(254.0, rel=1e-5)

    def test_millimeter_to_meter(self, qudt_manager):
        result = qudt_manager.convert_value(1500.0, "unit:MilliM", "unit:M")
        assert result == pytest.approx(1.5, rel=1e-9)


# ============================================================================
# Conversion — interval-scale (offset != 0)
# ============================================================================

class TestIntervalScaleConversion:
    """Interval scales (temperatures) use ``y = a*x + b`` with non-zero b."""

    def test_celsius_to_kelvin(self, qudt_manager):
        # 100 °C = 373.15 K
        result = qudt_manager.convert_value(100.0, "unit:DEG_C", "unit:K")
        assert result == pytest.approx(373.15, rel=1e-5)

    def test_fahrenheit_to_celsius(self, qudt_manager):
        # 32 °F = 0 °C exactly
        result = qudt_manager.convert_value(32.0, "unit:DEG_F", "unit:DEG_C")
        assert result == pytest.approx(0.0, abs=1e-5)


# ============================================================================
# Error path + cross-quantity-kind warning
# ============================================================================

class TestErrorPath:

    def test_invalid_unit_raises_value_error(self, qudt_manager):
        with pytest.raises(ValueError, match="Source unit not found"):
            qudt_manager.convert_value(10.0, "unit:NonExistentUnit", "unit:MilliM")

    def test_incompatible_units_warns(self, qudt_manager, caplog):
        """Cross-quantity-kind conversion (length -> mass) logs a warning
        rather than raising — the math still runs whenever both units have
        defined multipliers. Documents the soft-fail contract."""
        qudt_manager.convert_value(10.0, "unit:MilliM", "unit:KiloGM")
        assert "Unit conversion between different quantity kinds" in caplog.text
