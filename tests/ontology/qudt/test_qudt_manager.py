"""Unit tests for dynamat.ontology.qudt.qudt_manager (QUDTManager).

QUDTManager loads the curated QUDT unit dictionary (``qudt_units.ttl``)
plus the optional lab extension file and exposes unit lookup and
ratio/interval-scale conversion.  Most tests use the session-scoped
``qudt_manager`` fixture from conftest; the extension tests build a
fresh manager against a ``tmp_path`` extension file.

Validates that:
- Units resolve from full URIs and from ``unit:`` prefixed shorthand
  to the same QUDTUnit; project-defined units resolve from their full
  project-namespace URI and from ``dyn:`` shorthand, and a full
  non-QUDT URI passes ``normalize_unit_uri`` unchanged.
- ``get_units_for_quantity_kind`` returns exactly the curated units of
  a kind (Length: the seven dictionary entries, no QUDT noise), and the
  former supplemental kinds (StrainRate, VolumeRatio) come from the
  dictionary.
- Ratio-scale conversion (offset = 0) matches the textbook multiplier
  for IN -> MilliM (25.4 mm per inch), and the project-defined units
  convert to their QUDT SI units (1 με = 1e-6, 1 MPa/s = 1e6 Pa/s).
- EnergyDensity offers exactly the three joule-per-cubic-metre units.
- Interval-scale conversion (offset != 0) handles Celsius<->Kelvin and
  Fahrenheit<->Celsius correctly.
- Cross-quantity-kind conversions (e.g. length -> mass) log a warning
  rather than raising — the math is still attempted when multipliers
  exist.
- Unknown unit URIs raise ``ValueError`` with a "not found" message.
- The lab extension (``Config.QUDT_UNITS_EXTENSION``) adds units and
  adds kinds to packaged units; a conflicting factor is ignored with a
  warning; a missing file is silent; an unreadable file or an entry
  without a factor warns.
"""

from __future__ import annotations

import logging

import pytest

from dynamat.config import Config
from dynamat.ontology.qudt import QUDTManager

_UNIT = "http://qudt.org/vocab/unit/"
_QK = "http://qudt.org/vocab/quantitykind/"
_DYN = "https://dynamat.utep.edu/ontology#"
_LOGGER = "dynamat.ontology.qudt.qudt_manager"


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

    def test_project_defined_unit_by_full_uri_and_prefix(self, qudt_manager):
        full = qudt_manager.get_unit_by_uri(_DYN + "MicroSTRAIN")
        assert full is not None and full.symbol == "με"
        assert qudt_manager.get_unit_by_uri("dyn:MicroSTRAIN") is full

    def test_full_non_qudt_uri_passes_through(self, qudt_manager):
        assert qudt_manager.normalize_unit_uri(_DYN + "MegaPA-PER-SEC") == _DYN + "MegaPA-PER-SEC"
        assert qudt_manager.normalize_unit_uri("dyn:MegaPA-PER-SEC") == _DYN + "MegaPA-PER-SEC"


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

    def test_length_units_are_exactly_the_curated_set(self, qudt_manager):
        """A Length combo offers the dictionary's seven units and nothing
        else (the old download offered 39, including ``GAUGE_FR`` and
        ``PARSEC``)."""
        units = qudt_manager.get_units_for_quantity_kind(_QK + "Length")
        assert {u.uri.rsplit("/", 1)[-1] for u in units} == {
            "M", "CentiM", "MilliM", "MicroM", "NanoM", "IN", "FT",
        }

    def test_former_supplemental_kinds_come_from_the_dictionary(self, qudt_manager):
        """StrainRate and VolumeRatio, once patched in by a hard-coded
        supplemental list, are ordinary dictionary kinds."""
        strain_rate = qudt_manager.get_units_for_quantity_kind(_QK + "StrainRate")
        volume_ratio = qudt_manager.get_units_for_quantity_kind(_QK + "VolumeRatio")
        assert {u.uri for u in strain_rate} == {_UNIT + "PER-SEC", _UNIT + "PER-MilliSEC"}
        assert {u.uri for u in volume_ratio} == {_UNIT + "UNITLESS", _UNIT + "PERCENT"}

    def test_energy_density_offers_joules_per_cubic_metre_only(self, qudt_manager):
        """Strain energy density gets J/m³ units; the pascal family stays
        with the pressure kinds."""
        units = qudt_manager.get_units_for_quantity_kind(_QK + "EnergyDensity")
        assert {u.uri for u in units} == {
            _UNIT + "J-PER-M3", _DYN + "KiloJ-PER-M3", _UNIT + "MegaJ-PER-M3",
        }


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

    def test_microstrain_to_unitless(self, qudt_manager):
        assert qudt_manager.convert_value(1.0, _DYN + "MicroSTRAIN", "unit:UNITLESS") == pytest.approx(1e-6)

    def test_megapascal_per_second_to_pascal_per_second(self, qudt_manager):
        assert qudt_manager.convert_value(1.0, "dyn:MegaPA-PER-SEC", "unit:PA-PER-SEC") == pytest.approx(1e6)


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


# ============================================================================
# Lab extension file
# ============================================================================

_EXTENSION_PREFIXES = (
    "@prefix qudt: <http://qudt.org/schema/qudt/> .\n"
    "@prefix qkdv: <http://qudt.org/vocab/quantitykind/> .\n"
    "@prefix unit: <http://qudt.org/vocab/unit/> .\n"
    "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
    "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
)


@pytest.fixture
def extension(tmp_path, monkeypatch):
    """Point ``Config.QUDT_UNITS_EXTENSION`` at a tmp file; return a writer."""
    path = tmp_path / "qudt_units_extension.ttl"
    monkeypatch.setattr(Config, "QUDT_UNITS_EXTENSION", path)

    def write(body: str):
        path.write_text(_EXTENSION_PREFIXES + body, encoding="utf-8")
        return path

    return write


def _fresh_manager() -> QUDTManager:
    manager = QUDTManager()
    manager.load()
    return manager


class TestLabExtension:

    def test_adds_a_new_unit(self, extension):
        extension(
            "unit:PPM a qudt:Unit ;\n"
            "    qudt:hasQuantityKind qkdv:Strain ;\n"
            '    qudt:symbol "PPM" ;\n'
            '    rdfs:label "Parts per million"@en ;\n'
            '    qudt:conversionMultiplier "1e-06"^^xsd:double .\n'
        )
        manager = _fresh_manager()
        unit = manager.get_unit_by_uri("unit:PPM")
        assert unit is not None
        assert unit.conversion_multiplier == pytest.approx(1e-6)
        strain = manager.get_units_for_quantity_kind(_QK + "Strain")
        assert _UNIT + "PPM" in {u.uri for u in strain}
        assert manager.convert_value(1000.0, "unit:PPM", "unit:PERCENT") == pytest.approx(0.1)

    def test_adds_a_kind_to_a_packaged_unit(self, extension):
        extension(
            "unit:MegaPA a qudt:Unit ;\n"
            "    qudt:hasQuantityKind qkdv:EnergyDensity ;\n"
            '    qudt:symbol "MPa" ;\n'
            '    rdfs:label "Megapascal"@en ;\n'
            '    qudt:conversionMultiplier "1000000.0"^^xsd:double .\n'
        )
        manager = _fresh_manager()
        unit = manager.get_unit_by_uri("unit:MegaPA")
        assert _QK + "EnergyDensity" in unit.quantity_kinds
        assert _QK + "ForcePerArea" in unit.quantity_kinds
        energy_density = manager.get_units_for_quantity_kind(_QK + "EnergyDensity")
        assert _UNIT + "MegaPA" in {u.uri for u in energy_density}

    def test_conflicting_factor_is_ignored_with_warning(self, extension, caplog):
        extension(
            "unit:MilliM a qudt:Unit ;\n"
            "    qudt:hasQuantityKind qkdv:Length ;\n"
            '    qudt:symbol "mm" ;\n'
            '    rdfs:label "Millimetre"@en ;\n'
            '    qudt:conversionMultiplier "0.5"^^xsd:double .\n'
        )
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            manager = _fresh_manager()
        assert manager.get_unit_by_uri("unit:MilliM").conversion_multiplier == 0.001
        assert "keeping the packaged" in caplog.text

    def test_missing_file_is_silent(self, extension, caplog):
        # The fixture points Config at a path that is never written.
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            manager = _fresh_manager()
        assert manager.is_loaded
        assert manager.get_unit_by_uri("unit:MilliM") is not None
        assert [r for r in caplog.records if r.name == _LOGGER] == []

    def test_unreadable_file_is_skipped_with_warning(self, extension, caplog):
        extension("unit:Broken a qudt:Unit ; this is not turtle\n")
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            manager = _fresh_manager()
        assert manager.get_unit_by_uri("unit:MilliM") is not None
        assert "Ignoring unreadable QUDT unit extension" in caplog.text

    def test_unit_without_factor_warns(self, extension, caplog):
        extension(
            "unit:PPB a qudt:Unit ;\n"
            "    qudt:hasQuantityKind qkdv:Strain ;\n"
            '    qudt:symbol "PPB" ;\n'
            '    rdfs:label "Parts per billion"@en .\n'
        )
        with caplog.at_level(logging.WARNING, logger=_LOGGER):
            manager = _fresh_manager()
        assert manager.get_unit_by_uri("unit:PPB").conversion_multiplier == 1.0
        assert "no qudt:conversionMultiplier" in caplog.text
