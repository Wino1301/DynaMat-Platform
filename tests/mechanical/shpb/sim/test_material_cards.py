"""Tests for the modular SHPB material-card builders + unit conversion.

The unit arithmetic (calibration MPa / kg-m^3 -> deck GPa / kg-mm^3) is
pure and tested directly; the ansys-dependent keyword construction is
gated behind ``importorskip``. The conversion factors are pinned against
the reference template (SS316: A 324 MPa = 0.324 GPa, density 7944 kg/m^3
= 7.944e-6 kg/mm^3, E 193974 MPa = 193.974 GPa).
"""
from __future__ import annotations

import pytest

from dynamat.mechanical.shpb.sim.material_cards import (
    MODEL_SIMPLIFIED_JC,
    MaterialCardSpec,
    available_models,
    build_material_card,
    register_material_builder,
    to_deck_units,
)


def _ss316_spec(mid: int = 1) -> MaterialCardSpec:
    return MaterialCardSpec(
        mid=mid, name="SS316",
        density_kg_m3=7944.0, youngs_modulus_mpa=193974.0, poisson_ratio=0.29,
        jc_a_mpa=324.0, jc_b_mpa=1195.0, jc_n=0.3129, jc_c=0.015,
    )


class TestToDeckUnits:

    def test_matches_template_values(self):
        du = to_deck_units(_ss316_spec())
        assert du["ro"] == pytest.approx(7.944e-6)
        assert du["e"] == pytest.approx(193.974)
        assert du["a"] == pytest.approx(0.324)
        assert du["b"] == pytest.approx(1.195)

    def test_dimensionless_unchanged(self):
        du = to_deck_units(_ss316_spec())
        assert du["n"] == pytest.approx(0.3129)
        assert du["c"] == pytest.approx(0.015)
        assert du["pr"] == pytest.approx(0.29)

    def test_reference_strain_rate_default_and_override(self):
        assert to_deck_units(_ss316_spec())["epso"] == 1.0
        spec = MaterialCardSpec(
            mid=1, name="x", density_kg_m3=1.0, youngs_modulus_mpa=1.0,
            poisson_ratio=0.3, jc_a_mpa=1.0, jc_b_mpa=1.0, jc_n=0.1, jc_c=0.0,
            reference_strain_rate=1000.0,
        )
        assert to_deck_units(spec)["epso"] == 1000.0


class TestRegistry:

    def test_default_model_registered(self):
        assert MODEL_SIMPLIFIED_JC in available_models()

    def test_unknown_model_raises(self):
        spec = MaterialCardSpec(
            mid=1, name="x", density_kg_m3=1.0, youngs_modulus_mpa=1.0,
            poisson_ratio=0.3, jc_a_mpa=1.0, jc_b_mpa=1.0, jc_n=0.1, jc_c=0.0,
            model="not_a_model",
        )
        with pytest.raises(ValueError, match="No material-card builder"):
            build_material_card(spec)

    def test_register_custom_builder(self):
        class _Dummy:
            model = "dummy_model"

            def build(self, spec):
                return ("built", spec.mid)

        register_material_builder(_Dummy())
        assert "dummy_model" in available_models()
        spec = MaterialCardSpec(
            mid=7, name="x", density_kg_m3=1.0, youngs_modulus_mpa=1.0,
            poisson_ratio=0.3, jc_a_mpa=1.0, jc_b_mpa=1.0, jc_n=0.1, jc_c=0.0,
            model="dummy_model",
        )
        assert build_material_card(spec) == ("built", 7)


class TestBuildKeyword:
    """ansys-gated: the actual *MAT_SIMPLIFIED_JOHNSON_COOK keyword."""

    def test_card_carries_deck_unit_fields(self):
        pytest.importorskip("ansys.dyna.core")
        mat = build_material_card(_ss316_spec(mid=2))
        assert mat.mid == 2
        assert mat.a == pytest.approx(0.324)
        assert mat.b == pytest.approx(1.195)
        assert mat.ro == pytest.approx(7.944e-6)
        assert mat.e == pytest.approx(193.974)
        assert mat.n == pytest.approx(0.3129)
        assert mat.c == pytest.approx(0.015)
        assert mat.title == "SS316"
