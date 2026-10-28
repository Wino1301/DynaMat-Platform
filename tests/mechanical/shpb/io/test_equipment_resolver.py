"""Tests for dynamat.mechanical.shpb.io.equipment_resolver.

Covers :func:`resolve_equipment`, the single place bar / gauge / material
properties are gathered into the ``equipment_properties`` mapping the
stress calculation consumes.

Two behaviours carry most of the weight.  First, the function is
all-or-nothing: a missing loader, absent form data, or an unreferenced
required bar yields ``None``, never a partial dict — callers read
``None`` as "cannot compute" and a half-populated mapping would instead
produce a silently wrong stress.  Second, absent uncertainties are
*omitted* rather than written as ``None``, because downstream treats a
missing key as "not quantified" and a present-but-None key would be read
as a quantified zero.

A stub loader stands in for :class:`SpecimenLoader`; the resolver only
needs ``get_multiple_properties`` and ``get_property_uncertainty``.

Validates that:
- All three bars are required — striker included, since it sets the
  pulse duration.
- Bar geometry, its material properties, and gauge calibration values
  land under the documented keys.
- Bar uncertainties are flattened onto the bar; gauge uncertainties are
  nested under ``uncertainties``, matching what ``build_calculator``
  expects.
- Gauges are optional and keyed off ``gauge_mapping`` channels.
"""

from __future__ import annotations

from typing import Any

import pytest

from dynamat.mechanical.shpb.io.equipment_resolver import DYN_NS, resolve_equipment


# ============================================================================
# Fixtures
# ============================================================================

class StubLoader:
    """Minimal SpecimenLoader stand-in driven by two plain dicts."""

    def __init__(
        self,
        properties: dict[str, dict[str, Any]] | None = None,
        uncertainties: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self._properties = properties or {}
        self._uncertainties = uncertainties or {}

    def get_multiple_properties(self, uri: str, props: list[str]) -> dict[str, Any]:
        stored = self._properties.get(uri, {})
        return {p: stored[p] for p in props if p in stored}

    def get_property_uncertainty(self, uri: str, prop: str) -> float | None:
        return self._uncertainties.get((uri, prop))


def _bar_form(**overrides: str) -> dict[str, Any]:
    """Equipment form data referencing all three bars."""
    form = {
        DYN_NS + "hasStrikerBar": "uri:striker",
        DYN_NS + "hasIncidentBar": "uri:incident",
        DYN_NS + "hasTransmissionBar": "uri:transmission",
    }
    form.update(overrides)
    return form


@pytest.fixture
def loader():
    """Loader with geometry + material for the three bars and one gauge."""
    return StubLoader(
        properties={
            "uri:striker": {
                "hasOriginalLength": 300.0,
                "hasOriginalDiameter": 12.7,
                "hasOriginalCrossSection": 126.7,
                "hasMaterial": "uri:steel",
            },
            "uri:incident": {
                "hasOriginalLength": 1200.0,
                "hasOriginalCrossSection": 126.7,
                "hasMaterial": "uri:steel",
            },
            "uri:transmission": {
                "hasOriginalLength": 1200.0,
                "hasOriginalCrossSection": 126.7,
                "hasMaterial": "uri:steel",
            },
            "uri:steel": {
                "hasWaveSpeed": 4953.3,
                "hasElasticModulus": 200.0,
                "hasDensity": 7850.0,
                "hasSpecificHeat": 477.0,
            },
            "uri:gauge_a": {
                "hasGaugeFactor": 2.06,
                "hasGaugeResistance": 350.0,
                "hasCalibrationVoltage": 5.0,
                "hasCalibrationResistance": 59900.0,
                "hasDistanceFromSpecimen": 600.0,
            },
        },
        uncertainties={
            ("uri:incident", "hasOriginalCrossSection"): 0.5,
            ("uri:steel", "hasWaveSpeed"): 12.0,
            ("uri:gauge_a", "hasGaugeFactor"): 0.01,
            ("uri:gauge_a", "hasDistanceFromSpecimen"): 3.175,
        },
    )


# ============================================================================
# The all-or-nothing guard
# ============================================================================

class TestRefusalIsTotal:
    """Every refusal path returns None, never a partial mapping."""

    def test_missing_loader_returns_none(self):
        assert resolve_equipment(
            equipment_form_data=_bar_form(),
            gauge_mapping={},
            specimen_loader=None,
        ) is None

    def test_absent_form_data_returns_none(self, loader):
        assert resolve_equipment(
            equipment_form_data=None, gauge_mapping={}, specimen_loader=loader,
        ) is None

    def test_empty_form_data_returns_none(self, loader):
        assert resolve_equipment(
            equipment_form_data={}, gauge_mapping={}, specimen_loader=loader,
        ) is None

    @pytest.mark.parametrize(
        "dropped",
        ["hasStrikerBar", "hasIncidentBar", "hasTransmissionBar"],
    )
    def test_each_bar_is_required(self, loader, dropped):
        form = _bar_form()
        del form[DYN_NS + dropped]
        assert resolve_equipment(
            equipment_form_data=form, gauge_mapping={}, specimen_loader=loader,
        ) is None

    def test_empty_bar_uri_counts_as_missing(self, loader):
        form = _bar_form()
        form[DYN_NS + "hasStrikerBar"] = ""
        assert resolve_equipment(
            equipment_form_data=form, gauge_mapping={}, specimen_loader=loader,
        ) is None


# ============================================================================
# Bar resolution
# ============================================================================

class TestBarResolution:
    """Geometry, material properties, and flattened uncertainties."""

    def test_all_three_bar_slots_are_present(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(), gauge_mapping={},
            specimen_loader=loader,
        )
        assert set(eq) == {"striker_bar", "incident_bar", "transmission_bar"}

    def test_geometry_lands_under_documented_keys(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(), gauge_mapping={},
            specimen_loader=loader,
        )
        striker = eq["striker_bar"]
        assert striker["uri"] == "uri:striker"
        assert striker["length"] == pytest.approx(300.0)
        assert striker["diameter"] == pytest.approx(12.7)
        assert striker["cross_section"] == pytest.approx(126.7)

    def test_material_properties_are_merged_onto_the_bar(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(), gauge_mapping={},
            specimen_loader=loader,
        )
        incident = eq["incident_bar"]
        assert incident["wave_speed"] == pytest.approx(4953.3)
        assert incident["elastic_modulus"] == pytest.approx(200.0)
        assert incident["density"] == pytest.approx(7850.0)
        assert incident["specific_heat"] == pytest.approx(477.0)

    def test_absent_geometry_is_none_not_missing(self, loader):
        # The incident bar has no hasOriginalDiameter in the stub.
        eq = resolve_equipment(
            equipment_form_data=_bar_form(), gauge_mapping={},
            specimen_loader=loader,
        )
        assert eq["incident_bar"]["diameter"] is None

    def test_bar_uncertainties_are_flattened_onto_the_bar(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(), gauge_mapping={},
            specimen_loader=loader,
        )
        assert eq["incident_bar"]["cross_section_unc"] == pytest.approx(0.5)
        assert eq["incident_bar"]["wave_speed_unc"] == pytest.approx(12.0)

    def test_absent_uncertainty_key_is_omitted_entirely(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(), gauge_mapping={},
            specimen_loader=loader,
        )
        # The striker has no recorded cross-section uncertainty; the key
        # must be absent rather than present-as-None, since downstream
        # reads a missing key as "not quantified".
        assert "cross_section_unc" not in eq["striker_bar"]

    def test_bar_without_material_gets_no_material_keys(self):
        loader = StubLoader(properties={
            "uri:striker": {"hasOriginalLength": 300.0},
            "uri:incident": {"hasOriginalLength": 1200.0},
            "uri:transmission": {"hasOriginalLength": 1200.0},
        })
        eq = resolve_equipment(
            equipment_form_data=_bar_form(), gauge_mapping={},
            specimen_loader=loader,
        )
        assert "wave_speed" not in eq["striker_bar"]


# ============================================================================
# Gauge resolution
# ============================================================================

class TestGaugeResolution:
    """Gauges are optional and their uncertainties stay nested."""

    def test_no_gauge_mapping_yields_bars_only(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(), gauge_mapping=None,
            specimen_loader=loader,
        )
        assert "incident_gauge" not in eq

    def test_incident_channel_maps_to_the_incident_gauge_slot(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(),
            gauge_mapping={"incident": "uri:gauge_a"},
            specimen_loader=loader,
        )
        assert eq["incident_gauge"]["uri"] == "uri:gauge_a"

    def test_transmitted_channel_maps_to_the_transmission_gauge_slot(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(),
            gauge_mapping={"transmitted": "uri:gauge_a"},
            specimen_loader=loader,
        )
        assert eq["transmission_gauge"]["uri"] == "uri:gauge_a"

    def test_calibration_values_land_under_documented_keys(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(),
            gauge_mapping={"incident": "uri:gauge_a"},
            specimen_loader=loader,
        )
        gauge = eq["incident_gauge"]
        assert gauge["gauge_factor"] == pytest.approx(2.06)
        assert gauge["gauge_resistance"] == pytest.approx(350.0)
        assert gauge["calibration_voltage"] == pytest.approx(5.0)
        assert gauge["calibration_resistance"] == pytest.approx(59900.0)
        assert gauge["distance_from_specimen"] == pytest.approx(600.0)

    def test_gauge_uncertainties_are_nested_not_flattened(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(),
            gauge_mapping={"incident": "uri:gauge_a"},
            specimen_loader=loader,
        )
        gauge = eq["incident_gauge"]
        assert gauge["uncertainties"]["gauge_factor_unc"] == pytest.approx(0.01)
        assert "gauge_factor_unc" not in gauge

    def test_distance_uncertainty_reaches_the_gauge(self, loader):
        """The elastic wave-speed measurement reads it as ``distance_unc``
        (mm); until 2026-10-28 the resolver never read it and every elastic
        fell back to 0.5 mm."""
        eq = resolve_equipment(
            equipment_form_data=_bar_form(),
            gauge_mapping={"incident": "uri:gauge_a"},
            specimen_loader=loader,
        )
        assert eq["incident_gauge"]["uncertainties"]["distance_unc"] == pytest.approx(3.175)

    def test_unquantified_gauge_uncertainties_are_omitted(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(),
            gauge_mapping={"incident": "uri:gauge_a"},
            specimen_loader=loader,
        )
        assert "gauge_resistance_unc" not in eq["incident_gauge"]["uncertainties"]

    def test_falsy_gauge_uri_is_skipped(self, loader):
        eq = resolve_equipment(
            equipment_form_data=_bar_form(),
            gauge_mapping={"incident": None, "transmitted": ""},
            specimen_loader=loader,
        )
        assert "incident_gauge" not in eq
        assert "transmission_gauge" not in eq


# ============================================================================
# Namespace override
# ============================================================================

class TestNamespaceOverride:
    """dyn_ns selects which predicate keys are read from the form."""

    def test_custom_namespace_is_honoured(self, loader):
        form = {
            "urn:x#hasStrikerBar": "uri:striker",
            "urn:x#hasIncidentBar": "uri:incident",
            "urn:x#hasTransmissionBar": "uri:transmission",
        }
        eq = resolve_equipment(
            equipment_form_data=form, gauge_mapping={},
            specimen_loader=loader, dyn_ns="urn:x#",
        )
        assert set(eq) == {"striker_bar", "incident_bar", "transmission_bar"}

    def test_default_namespace_misses_a_custom_form(self, loader):
        form = {"urn:x#hasStrikerBar": "uri:striker"}
        assert resolve_equipment(
            equipment_form_data=form, gauge_mapping={}, specimen_loader=loader,
        ) is None
