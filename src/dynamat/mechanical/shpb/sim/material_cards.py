"""
Modular LS-DYNA material-card builders for SHPB simulation decks.

Role
----
Turns a calibrated material spec (SI-ish: MPa stresses, kg/m^3 density)
into an ``ansys.dyna.core`` ``*MAT_*`` keyword in the deck's mm-ms-kg
unit system. The builder is selected by ``MaterialCardSpec.model`` so new
constitutive models (full Johnson-Cook, Zerilli-Armstrong, ...) plug in
without touching the deck assembler — register a builder for a new model
key and the assembler picks it up.

Units
-----
Calibration values arrive in MPa (JC A/B, modulus) and kg/m^3 (density);
the deck is mm-ms-kg, so cards carry GPa and kg/mm^3:

- stress / modulus: MPa -> GPa  (x 1e-3)
- density:          kg/m^3 -> kg/mm^3  (x 1e-9)
- exponents / rate constants (n, C) are dimensionless — unchanged.

These factors were validated against the reference template (SS316
A=0.324 GPa = 324 MPa, ro=7.944e-6 kg/mm^3 = 7944 kg/m^3,
E=193.974 GPa).

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.deck_builder` — consumes the cards
- :mod:`dynamat.models.calibration_io.ttl_writer` — the JCParameterCard
  these specs are read from (A/B/n/C + density/modulus)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

#: MPa -> GPa (deck stress/modulus unit).
_MPA_TO_GPA: float = 1.0e-3
#: kg/m^3 -> kg/mm^3 (deck density unit).
_KG_M3_TO_KG_MM3: float = 1.0e-9

#: Model key for the simplified Johnson-Cook card (the reference default).
MODEL_SIMPLIFIED_JC: str = "simplified_johnson_cook"


@dataclass(frozen=True)
class MaterialCardSpec:
    """
    Calibrated material parameters for one ``mid``, in calibration units.

    Attributes
    ----------
    mid : int
        Material id — must match the ``*PART`` ``mid`` in the mesh.
    name : str
        Human-readable title for the ``*MAT_..._TITLE`` card.
    density_kg_m3 : float
        Density (kg/m^3).
    youngs_modulus_mpa : float
        Young's modulus (MPa).
    poisson_ratio : float
        Poisson's ratio (dimensionless).
    jc_a_mpa, jc_b_mpa : float
        Johnson-Cook yield strength A and hardening constant B (MPa).
    jc_n, jc_c : float
        Johnson-Cook hardening exponent n and strain-rate coefficient C
        (dimensionless).
    reference_strain_rate : float
        JC reference strain rate ``epso`` (1/s) the C coefficient was
        calibrated against. Defaults to 1.0 (matches the template).
    model : str
        Builder key — defaults to :data:`MODEL_SIMPLIFIED_JC`.
    """

    mid: int
    name: str
    density_kg_m3: float
    youngs_modulus_mpa: float
    poisson_ratio: float
    jc_a_mpa: float
    jc_b_mpa: float
    jc_n: float
    jc_c: float
    reference_strain_rate: float = 1.0
    model: str = MODEL_SIMPLIFIED_JC


def to_deck_units(spec: MaterialCardSpec) -> dict[str, float]:
    """
    Convert a spec into the deck's mm-ms-kg field values.

    Pure unit arithmetic — no ``ansys`` dependency — so the conversion is
    testable on its own. Returns the ``*MAT_SIMPLIFIED_JOHNSON_COOK``
    field set (``ro`` kg/mm^3, ``e`` / ``a`` / ``b`` GPa, ``pr`` / ``n`` /
    ``c`` dimensionless, ``epso`` 1/s).
    """
    return {
        "ro": spec.density_kg_m3 * _KG_M3_TO_KG_MM3,
        "e": spec.youngs_modulus_mpa * _MPA_TO_GPA,
        "pr": spec.poisson_ratio,
        "a": spec.jc_a_mpa * _MPA_TO_GPA,
        "b": spec.jc_b_mpa * _MPA_TO_GPA,
        "n": spec.jc_n,
        "c": spec.jc_c,
        "epso": spec.reference_strain_rate,
    }


@runtime_checkable
class MaterialCardBuilder(Protocol):
    """Builds an ``ansys.dyna.core`` ``*MAT_*`` keyword from a spec."""

    model: str

    def build(self, spec: MaterialCardSpec):  # -> ansys.dyna.core keyword
        ...


class SimplifiedJohnsonCookBuilder:
    """``*MAT_SIMPLIFIED_JOHNSON_COOK`` builder (the reference default).

    Maps the converted deck-unit fields onto a
    ``kwd.MatSimplifiedJohnsonCook`` keyword (titled). The simplified
    model carries no thermal-softening term (m) or EOS — it matches the
    reference SHPB template.
    """

    model = MODEL_SIMPLIFIED_JC

    def build(self, spec: MaterialCardSpec):
        from ansys.dyna.core import keywords as kwd

        fields = to_deck_units(spec)
        mat = kwd.MatSimplifiedJohnsonCook()
        mat.mid = spec.mid
        mat.ro = fields["ro"]
        mat.e = fields["e"]
        mat.pr = fields["pr"]
        mat.a = fields["a"]
        mat.b = fields["b"]
        mat.n = fields["n"]
        mat.c = fields["c"]
        mat.epso = fields["epso"]
        mat.title = spec.name
        return mat


# Registry keyed by model string — register a builder to extend coverage.
_REGISTRY: dict[str, MaterialCardBuilder] = {
    SimplifiedJohnsonCookBuilder.model: SimplifiedJohnsonCookBuilder(),
}


def register_material_builder(builder: MaterialCardBuilder) -> None:
    """Register (or replace) a builder for ``builder.model``."""
    _REGISTRY[builder.model] = builder


def available_models() -> tuple[str, ...]:
    """Model keys with a registered builder."""
    return tuple(sorted(_REGISTRY))


def build_material_card(spec: MaterialCardSpec):
    """
    Build the ``*MAT_*`` keyword for *spec* via its registered builder.

    Raises
    ------
    ValueError
        If no builder is registered for ``spec.model``.
    """
    builder = _REGISTRY.get(spec.model)
    if builder is None:
        raise ValueError(
            f"No material-card builder registered for model {spec.model!r}; "
            f"available: {available_models()}"
        )
    return builder.build(spec)
