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
    MODEL_ZA_FCC,
    MaterialCardSpec,
    available_models,
    build_eos_card,
    build_material_card,
    eos_ids_for_specs,
    register_material_builder,
    to_deck_units,
)


def _ss316_spec(mid: int = 1) -> MaterialCardSpec:
    return MaterialCardSpec(
        mid=mid, name="SS316",
        density_kg_m3=7944.0, youngs_modulus_mpa=193974.0, poisson_ratio=0.29,
        params={"A": 324.0, "B": 1195.0, "n": 0.3129, "C": 0.015},
    )


def _za_fcc_spec(mid: int = 1) -> MaterialCardSpec:
    # SS316 (FCC) ZA-shaped spec — params in calibration units (MPa / per-K).
    return MaterialCardSpec(
        mid=mid, name="SS316 ZA-FCC",
        density_kg_m3=7944.0, youngs_modulus_mpa=193974.0, poisson_ratio=0.29,
        params={"C1": 120.0, "C2": 400.0, "C3": 0.002, "C4": 0.0003,
                "C5": 80.0, "m": 0.45},
        reference_strain_rate=1.0, model=MODEL_ZA_FCC,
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

    def test_reference_strain_rate_converted_to_deck_time_unit(self):
        """``epso`` is 1/ms, not the spec's 1/s.

        The deck is mm-ms-kg, so LS-DYNA reads the reference rate per-ms.
        Writing the calibration's 1/s value verbatim made it 1000x too
        large, pushing every solved rate three decades below the
        reference: MAT_098 clamped its multiplier at 1 and ran
        rate-independent, MAT_065 scaled its hardening block by ~0.37.
        """
        assert to_deck_units(_ss316_spec())["epso"] == pytest.approx(1.0e-3)
        spec = MaterialCardSpec(
            mid=1, name="x", density_kg_m3=1.0, youngs_modulus_mpa=1.0,
            poisson_ratio=0.3, params={"A": 1.0, "B": 1.0, "n": 0.1, "C": 0.0},
            reference_strain_rate=1700.0,
        )
        assert to_deck_units(spec)["epso"] == pytest.approx(1.7)


class TestRegistry:

    def test_default_model_registered(self):
        assert MODEL_SIMPLIFIED_JC in available_models()

    def test_za_models_registered(self):
        models = available_models()
        assert MODEL_ZA_FCC in models
        assert "zerilli_armstrong_bcc" in models

    def test_unknown_model_raises(self):
        spec = MaterialCardSpec(
            mid=1, name="x", density_kg_m3=1.0, youngs_modulus_mpa=1.0,
            poisson_ratio=0.3, params={"A": 1.0, "B": 1.0, "n": 0.1, "C": 0.0},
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
            poisson_ratio=0.3, params={"A": 1.0, "B": 1.0, "n": 0.1, "C": 0.0},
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


class TestBuildZACard:
    """ansys-gated: the *MAT_MODIFIED_ZERILLI_ARMSTRONG (MAT_065) keyword.

    The P4c gate — a calibrated ZA-FCC spec emits a MAT_065 card that
    re-imports in pyansys with the calibrated params + derived elastics.
    """

    def test_fcc_card_carries_mapped_fields(self):
        pytest.importorskip("ansys.dyna.core")
        mat = build_material_card(_za_fcc_spec(mid=3))
        assert mat.mid == 3
        assert mat.ro == pytest.approx(7.944e-6)
        # Flow-stress terms: MPa -> GPa.
        assert mat.c1 == pytest.approx(0.120)
        assert mat.c2 == pytest.approx(0.400)
        assert mat.c5 == pytest.approx(0.080)
        # Per-Kelvin terms unchanged.
        assert mat.c3 == pytest.approx(0.002)
        assert mat.c4 == pytest.approx(0.0003)
        # FCC branch: n field 0, m field carries the FCC exponent.
        assert mat.n == pytest.approx(0.0)
        assert mat.m == pytest.approx(0.45)
        # Derived isotropic shear modulus (E=193.974 GPa, nu=0.29).
        assert mat.g == pytest.approx(193.974 / (2 * 1.29))
        # MAT_065's `bulk` is a shells-only field ("do not input for solid
        # elements") and the SHPB decks are *SECTION_SOLID, so it is left
        # unset -- the bulk modulus reaches the solver via the paired EOS.
        assert not mat.bulk
        # Temperature-independent mu(T)/mu(293).
        assert mat.b1 == pytest.approx(1.0)
        assert mat.b2 == pytest.approx(0.0)
        assert mat.b3 == pytest.approx(0.0)
        assert mat.troom == pytest.approx(293.0)
        assert mat.title == "SS316 ZA-FCC"

    def test_bcc_card_uses_n_exponent_and_c6(self):
        pytest.importorskip("ansys.dyna.core")
        from dynamat.mechanical.shpb.sim.material_cards import MODEL_ZA_BCC

        spec = MaterialCardSpec(
            mid=4, name="BCC", density_kg_m3=7800.0,
            youngs_modulus_mpa=200000.0, poisson_ratio=0.3,
            params={"C1": 100.0, "C2": 300.0, "C3": 0.003, "C4": 0.0002,
                    "C5": 500.0, "C6": 40.0, "n": 0.5},
            model=MODEL_ZA_BCC,
        )
        mat = build_material_card(spec)
        assert mat.n == pytest.approx(0.5)     # BCC exponent in n field
        assert mat.m == pytest.approx(0.0)
        assert mat.c6 == pytest.approx(0.040)  # MPa -> GPa

    def test_e0_is_in_deck_time_units(self):
        """MAT_065 ``e0`` is 1/ms -- the field the ZA runs mis-carried.

        MAT_065 has no sub-reference clamp: ``ln(edot/e0)`` goes straight
        into the thermal exponent, so a 1/s value written verbatim into an
        mm-ms-kg deck scaled the hardening block by ``exp(C4*T*ln(1e-3))``
        and flattened the flow curve by ~25% at eps=0.15.
        """
        pytest.importorskip("ansys.dyna.core")
        spec = MaterialCardSpec(
            mid=1, name="SS316 ZA-FCC",
            density_kg_m3=7944.0, youngs_modulus_mpa=193974.0,
            poisson_ratio=0.29,
            params={"C1": 120.0, "C2": 400.0, "C3": 0.002, "C4": 0.0003,
                    "C5": 80.0, "m": 0.45},
            reference_strain_rate=1700.0, model=MODEL_ZA_FCC,
        )
        assert build_material_card(spec).e0 == pytest.approx(1.7)


class TestEosPairing:
    """MAT_065 is deviatoric-only: LS-DYNA rejects it on solid elements
    without an equation of state (``*** Error 20386``), so a ZA spec must
    yield an ``*EOS_LINEAR_POLYNOMIAL`` and declare the ``*PART`` EOSID.
    """

    def test_simplified_jc_needs_no_eos(self):
        pytest.importorskip("ansys.dyna.core")
        assert build_eos_card(_ss316_spec()) is None

    def test_za_emits_linear_polynomial_with_bulk_modulus(self):
        pytest.importorskip("ansys.dyna.core")
        eos = build_eos_card(_za_fcc_spec(mid=3))
        # eosid mirrors the mid -- the pairing eos_ids_for_specs assumes.
        assert eos.eosid == 3
        # c1 = K = E / (3(1-2nu)) in GPa, so p = K*mu (linear elastic).
        assert eos.c1 == pytest.approx(193.974 / (3 * (1 - 0.58)))
        # Every other coefficient zero -- no shock / energy terms.
        for coeff in ("c0", "c2", "c3", "c4", "c5", "c6", "e0"):
            assert getattr(eos, coeff) == pytest.approx(0.0)
        # Unstressed reference state.
        assert eos.v0 == pytest.approx(1.0)

    def test_eos_ids_map_only_eos_requiring_mids(self):
        # Pure -- no ansys import, so the mesh writer can call it early.
        specs = [_ss316_spec(mid=1), _za_fcc_spec(mid=2)]
        assert eos_ids_for_specs(specs) == {2: 2}

    def test_eos_ids_empty_for_self_contained_materials(self):
        assert eos_ids_for_specs([_ss316_spec(mid=1)]) == {}

    def test_eos_ids_skips_unregistered_model(self):
        # build_material_card raises on these later with a better message.
        spec = MaterialCardSpec(
            mid=9, name="nope", density_kg_m3=1.0, youngs_modulus_mpa=1.0,
            poisson_ratio=0.3, params={}, model="not_a_registered_model",
        )
        assert eos_ids_for_specs([spec]) == {}
