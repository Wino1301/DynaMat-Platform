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
- strain rate:      1/s -> 1/ms  (x 1e-3)
- exponents / rate constants (n, C) are dimensionless — unchanged.

The strain-rate conversion is load-bearing, not cosmetic. LS-DYNA reads
the reference rate (``epso`` / ``e0``) in the deck's own time unit, so a
calibration value in 1/s written verbatim is 1000x too large and every
solved rate lands three decades below the reference. The two material
models then diverge: ``*MAT_SIMPLIFIED_JOHNSON_COOK`` clamps its rate
multiplier at 1 for sub-reference rates and silently absorbs the error
(the deck runs rate-independent), while ``*MAT_MODIFIED_ZERILLI_ARMSTRONG``
has no such clamp and feeds ``ln(edot*)`` straight into the thermal
exponent, scaling the hardening block by ``exp(C4*T*ln(1e-3))`` ~ 0.37.

These factors were validated against the reference template (SS316
A=0.324 GPa = 324 MPa, ro=7.944e-6 kg/mm^3 = 7944 kg/m^3,
E=193.974 GPa).

Ontology Terms
--------------
- ``dyn:JCParameterCard`` — the Johnson-Cook calibration card a
  :class:`MaterialCardSpec` is resolved from (see :mod:`.resolver`)
- ``dyn:ZAParameterCard`` — the Zerilli-Armstrong counterpart; its
  ``dyn:hasCrystalStructure`` picks :data:`MODEL_ZA_FCC` vs
  :data:`MODEL_ZA_BCC`
- ``dyn:hasDensity`` / ``dyn:hasElasticModulus`` / ``dyn:hasPoissonsRatio``
  — the material properties carried on the spec, read from
  ``qudt:QuantityValue`` BNodes by :mod:`.resolver` and converted to deck
  units here

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.deck_builder` — consumes the cards
- :mod:`dynamat.mechanical.shpb.sim.resolver` — builds a
  :class:`MaterialCardSpec` from a material's active parameter card
- :mod:`dynamat.models.calibration.io.ttl_writer` — the JC/ZA parameter
  cards these specs are read from (calibration params + density/modulus)
- :mod:`dynamat.models.constitutive` — the model keys
  (``zerilli_armstrong_fcc`` / ``_bcc``) shared with the builder registry
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    # ``ansys.dyna.core`` is an optional dependency and every builder defers
    # its import into ``build``; this branch never executes at runtime.
    from ansys.dyna.core import keywords as kwd

#: MPa -> GPa (deck stress/modulus unit).
_MPA_TO_GPA: float = 1.0e-3
#: kg/m^3 -> kg/mm^3 (deck density unit).
_KG_M3_TO_KG_MM3: float = 1.0e-9
#: 1/s -> 1/ms (deck time unit is ms, so solver strain rates are per-ms).
_PER_SEC_TO_PER_MS: float = 1.0e-3

#: MAT_065 room-temperature reference (K) — the μ(293) denominator and the
#: absolute-temperature reconstruction baseline (matches the calibration).
_T_ROOM_K: float = 293.0

#: Model key for the simplified Johnson-Cook card (the reference default).
MODEL_SIMPLIFIED_JC: str = "simplified_johnson_cook"
#: Model keys for the modified Zerilli-Armstrong (MAT_065) cards — the FCC
#: and BCC variants share one builder but carry distinct registry keys so a
#: spec resolved from a ``dyn:ZAParameterCard`` selects the right branch.
#: These match the constitutive-registry keys
#: (:mod:`dynamat.models.constitutive`).
MODEL_ZA_FCC: str = "zerilli_armstrong_fcc"
MODEL_ZA_BCC: str = "zerilli_armstrong_bcc"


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
    params : dict[str, float]
        Model-specific calibration parameters, keyed by the constitutive
        model's parameter names, in calibration units (MPa for stress-like
        terms, dimensionless / per-Kelvin otherwise).  Johnson-Cook carries
        ``{"A", "B", "n", "C"}``; Zerilli-Armstrong FCC
        ``{"C1", "C2", "C3", "C4", "C5", "m"}`` and BCC
        ``{"C1".."C6", "n"}``.  Each builder reads the keys it needs.
    reference_strain_rate : float
        Reference strain rate ``epso`` / ``e0`` (1/s) the rate term was
        calibrated against. Defaults to 1.0 (matches the template).
    model : str
        Builder key — defaults to :data:`MODEL_SIMPLIFIED_JC`.
    """

    mid: int
    name: str
    density_kg_m3: float
    youngs_modulus_mpa: float
    poisson_ratio: float
    params: dict[str, float]
    reference_strain_rate: float = 1.0
    model: str = MODEL_SIMPLIFIED_JC


def to_deck_units(spec: MaterialCardSpec) -> dict[str, float]:
    """
    Convert a (Johnson-Cook) spec into the deck's mm-ms-kg field values.

    Pure unit arithmetic — no ``ansys`` dependency — so the conversion is
    testable on its own. Reads the JC calibration params
    (``spec.params["A"/"B"/"n"/"C"]``) and returns the
    ``*MAT_SIMPLIFIED_JOHNSON_COOK`` field set (``ro`` kg/mm^3, ``e`` /
    ``a`` / ``b`` GPa, ``pr`` / ``n`` / ``c`` dimensionless, ``epso`` 1/ms).

    Parameters
    ----------
    spec : MaterialCardSpec
        Calibrated spec carrying JC params ``{"A", "B", "n", "C"}``.

    Returns
    -------
    dict of str to float
        Deck-unit field values keyed by ``*MAT_SIMPLIFIED_JOHNSON_COOK``
        field name: ``ro``, ``e``, ``pr``, ``a``, ``b``, ``n``, ``c``,
        ``epso``. ``epso`` is in 1/ms (the deck time unit), converted
        from the spec's 1/s.

    Raises
    ------
    KeyError
        If ``spec.params`` is missing any of ``A``, ``B``, ``n``, ``C``.
    """
    p = spec.params
    return {
        "ro": spec.density_kg_m3 * _KG_M3_TO_KG_MM3,
        "e": spec.youngs_modulus_mpa * _MPA_TO_GPA,
        "pr": spec.poisson_ratio,
        "a": p["A"] * _MPA_TO_GPA,
        "b": p["B"] * _MPA_TO_GPA,
        "n": p["n"],
        "c": p["C"],
        "epso": spec.reference_strain_rate * _PER_SEC_TO_PER_MS,
    }


@runtime_checkable
class MaterialCardBuilder(Protocol):
    """Builds an ``ansys.dyna.core`` ``*MAT_*`` keyword from a spec.

    Attributes
    ----------
    model : str
        Registry key this builder answers to.
    requires_eos : bool
        Whether the card is a deviatoric-only (hydrodynamic) material whose
        pressure must come from a paired ``*EOS_*`` card. When True the deck
        assembler emits :meth:`build_eos` alongside the ``*MAT_*`` card and
        the mesh's ``*PART`` must point its ``EOSID`` at ``spec.mid`` --
        LS-DYNA errors out at input phase otherwise (``*** Error 20386``).
        Builders registered without the attribute are read as False.
    """

    model: str
    requires_eos: bool

    def build(self, spec: MaterialCardSpec) -> Any:
        """
        Build the ``*MAT_*`` keyword for *spec*.

        Parameters
        ----------
        spec : MaterialCardSpec
            Calibrated parameters in calibration units (MPa, kg/m^3).

        Returns
        -------
        Any
            An ``ansys.dyna.core.keywords`` material keyword in deck units.
            Typed loosely because ``ansys`` is an optional dependency and
            each implementation returns a different keyword class.
        """
        ...

    def build_eos(self, spec: MaterialCardSpec) -> Any | None:
        """
        Build the paired ``*EOS_*`` keyword for *spec*, or None.

        Only meaningful when ``requires_eos`` is True; self-contained
        materials return None. The keyword's ``eosid`` must equal
        ``spec.mid`` -- :func:`eos_ids_for_specs` assumes that pairing when
        it stamps the mesh's ``*PART`` cards.

        Parameters
        ----------
        spec : MaterialCardSpec
            The same spec passed to :meth:`build`.

        Returns
        -------
        Any or None
            An ``ansys.dyna.core.keywords`` EOS keyword, or None when the
            material carries its own volumetric response.
        """
        ...


class SimplifiedJohnsonCookBuilder:
    """``*MAT_SIMPLIFIED_JOHNSON_COOK`` builder (the reference default).

    Maps the converted deck-unit fields onto a
    ``kwd.MatSimplifiedJohnsonCook`` keyword (titled). The simplified
    model carries no thermal-softening term (m) or EOS — it matches the
    reference SHPB template.
    """

    model = MODEL_SIMPLIFIED_JC
    #: Self-contained: E / nu give the volumetric response, no EOS needed.
    requires_eos = False

    def build(self, spec: MaterialCardSpec) -> "kwd.MatSimplifiedJohnsonCook":
        """
        Map *spec* onto a titled ``*MAT_SIMPLIFIED_JOHNSON_COOK`` keyword.

        Parameters
        ----------
        spec : MaterialCardSpec
            Must carry JC params ``{"A", "B", "n", "C"}``.

        Returns
        -------
        kwd.MatSimplifiedJohnsonCook
            The keyword in deck units (GPa stresses, kg/mm^3 density).

        See Also
        --------
        to_deck_units : The unit arithmetic this delegates to.
        """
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

    def build_eos(self, spec: MaterialCardSpec) -> None:
        """
        No EOS -- MAT_098 carries its own volumetric response.

        See Also
        --------
        MaterialCardBuilder.build_eos : The protocol contract.
        """
        return None


class ZerilliArmstrongBuilder:
    """``*MAT_MODIFIED_ZERILLI_ARMSTRONG`` (MAT_065) builder, FCC + BCC.

    Maps a calibrated ZA spec onto a ``kwd.MatModifiedZerilliArmstrong``
    keyword in deck units.  One builder handles both branches — the FCC vs
    BCC branch is read from ``spec.params`` (BCC carries ``"n"`` + ``"C6"``;
    FCC carries ``"m"``) and encoded in the card's ``n`` / ``m`` fields per
    MAT_065 semantics (``n = 0`` selects FCC and activates ``m``).

    Field mapping
    -------------
    - ``c1``, ``c2``, ``c5``, ``c6`` are flow-stress terms (MPa → GPa);
      ``c3``, ``c4`` are per-Kelvin (unchanged); ``m`` / ``n`` dimensionless.
    - Shear modulus ``g = E / (2(1+ν))`` (GPa) is derived from ``E`` / ``ν``.
      The card's ``bulk`` field is deliberately left unset: MAT_065 defines
      it for shell elements only ("do not input for solid elements"), and
      the SHPB decks are all ``*SECTION_SOLID``. The bulk modulus reaches
      the solver through the paired EOS instead (:meth:`build_eos`).
    - ``b1, b2, b3 = (1, 0, 0)`` — the temperature-independent shear-modulus
      ratio ``μ(T)/μ(293)`` (matches the calibration's first-cut choice; the
      handbook μ(T) coefficients are a later refinement).
    - ``g1..g4`` (heat-capacity polynomial) left at keyword defaults (no
      adiabatic-heating model emitted yet) and the FEA-control fields
      (``pc``, ``spall``, ``efail``, ``vp``) at their defaults.

    Notes
    -----
    MAT_065 is deviatoric-only: it supplies the flow stress and leaves the
    pressure to an equation of state. On solid elements LS-DYNA rejects the
    deck at input phase without one (``*** Error 20386``), so this builder
    also emits an ``*EOS_LINEAR_POLYNOMIAL`` (:meth:`build_eos`) and sets
    ``requires_eos``, which makes the deck assembler write the EOS card and
    the mesh writer stamp the ``*PART`` ``EOSID``.

    ``e0`` carries ``reference_strain_rate`` converted from the
    calibration's 1/s to the deck's 1/ms, matching the
    ``*MAT_SIMPLIFIED_JOHNSON_COOK`` ``epso`` field. MAT_065 is the model
    that makes this conversion load-bearing: it has no sub-reference
    clamp, so an unconverted rate scales the whole hardening block by
    ``exp(C4*T*ln(1e-3))``. See the module Units section.

    Parameters
    ----------
    model : str
        Registry key this instance answers to — :data:`MODEL_ZA_FCC` or
        :data:`MODEL_ZA_BCC`. Both keys map to this one class; the actual
        FCC/BCC branch is read from ``spec.params`` at build time, so the
        key selects the registry entry rather than the equation.

    Attributes
    ----------
    model : str
        The registry key passed in.
    requires_eos : bool
        Always True -- see the Notes above.
    """

    #: MAT_065 is deviatoric-only; pressure comes from the paired EOS.
    requires_eos = True

    def __init__(self, model: str) -> None:
        self.model = model

    def build(self, spec: MaterialCardSpec) -> "kwd.MatModifiedZerilliArmstrong":
        """
        Map *spec* onto a titled ``*MAT_MODIFIED_ZERILLI_ARMSTRONG`` keyword.

        Parameters
        ----------
        spec : MaterialCardSpec
            Must carry ``{"C1".."C5"}`` plus either ``"n"`` + ``"C6"`` (BCC)
            or ``"m"`` (FCC). The presence of ``"n"`` selects the branch.

        Returns
        -------
        kwd.MatModifiedZerilliArmstrong
            The keyword in deck units, with ``n = 0`` encoding the FCC branch
            per MAT_065 semantics.
        """
        from ansys.dyna.core import keywords as kwd

        p = spec.params
        is_bcc = "n" in p  # BCC carries the n exponent; FCC carries m.

        e_gpa = spec.youngs_modulus_mpa * _MPA_TO_GPA
        nu = spec.poisson_ratio

        mat = kwd.MatModifiedZerilliArmstrong()
        mat.mid = spec.mid
        mat.ro = spec.density_kg_m3 * _KG_M3_TO_KG_MM3
        mat.g = e_gpa / (2.0 * (1.0 + nu))
        # `bulk` is a shells-only field on MAT_065; on the solid SHPB decks
        # the volumetric response comes from `build_eos` instead.
        mat.e0 = spec.reference_strain_rate * _PER_SEC_TO_PER_MS
        mat.troom = _T_ROOM_K

        mat.c1 = p["C1"] * _MPA_TO_GPA
        mat.c2 = p["C2"] * _MPA_TO_GPA
        mat.c3 = p["C3"]                      # per-Kelvin — unchanged
        mat.c4 = p["C4"]                      # per-Kelvin — unchanged
        mat.c5 = p["C5"] * _MPA_TO_GPA
        mat.c6 = p.get("C6", 0.0) * _MPA_TO_GPA

        # μ(T)/μ(293) = b1 + b2·T + b3·T² — temperature-independent default.
        mat.b1 = 1.0
        mat.b2 = 0.0
        mat.b3 = 0.0

        # MAT_065 branch switch: n = 0 ⇒ FCC (uses m); n > 0 ⇒ BCC.
        if is_bcc:
            mat.n = p["n"]
            mat.m = 0.0
        else:
            mat.n = 0.0
            mat.m = p["m"]

        mat.title = spec.name
        return mat

    def build_eos(self, spec: MaterialCardSpec) -> "kwd.EosLinearPolynomial":
        """
        Build the paired ``*EOS_LINEAR_POLYNOMIAL`` for *spec*.

        Only ``c1`` is populated, with the isotropic bulk modulus
        ``K = E / (3(1-2ν))`` in GPa; every other coefficient stays zero,
        so the pressure law collapses to ``p = K·μ``. That is a linear
        elastic volumetric response -- the same one
        ``*MAT_SIMPLIFIED_JOHNSON_COOK`` applies internally from ``E`` /
        ``ν`` -- which keeps the ZA decks comparable to the JC decks and is
        adequate at SHPB pressures (a shock EOS would add nothing here).

        Parameters
        ----------
        spec : MaterialCardSpec
            Supplies ``youngs_modulus_mpa``, ``poisson_ratio``, and the
            ``mid`` the ``eosid`` mirrors.

        Returns
        -------
        kwd.EosLinearPolynomial
            The EOS keyword, ``eosid = spec.mid``, in deck units (GPa).

        Notes
        -----
        ``v0 = 1.0`` and ``e0 = 0.0`` set an unstressed, unheated initial
        state -- the specimen starts at its reference volume.
        """
        from ansys.dyna.core import keywords as kwd

        nu = spec.poisson_ratio
        k_gpa = (spec.youngs_modulus_mpa * _MPA_TO_GPA) / (3.0 * (1.0 - 2.0 * nu))

        eos = kwd.EosLinearPolynomial()
        eos.eosid = spec.mid
        eos.c0 = 0.0
        eos.c1 = k_gpa
        eos.c2 = 0.0
        eos.c3 = 0.0
        eos.c4 = 0.0
        eos.c5 = 0.0
        eos.c6 = 0.0
        eos.e0 = 0.0
        eos.v0 = 1.0
        return eos


# Registry keyed by model string — register a builder to extend coverage.
_REGISTRY: dict[str, MaterialCardBuilder] = {
    SimplifiedJohnsonCookBuilder.model: SimplifiedJohnsonCookBuilder(),
    MODEL_ZA_FCC: ZerilliArmstrongBuilder(MODEL_ZA_FCC),
    MODEL_ZA_BCC: ZerilliArmstrongBuilder(MODEL_ZA_BCC),
}


def register_material_builder(builder: MaterialCardBuilder) -> None:
    """
    Register (or replace) a builder for ``builder.model``.

    Parameters
    ----------
    builder : MaterialCardBuilder
        Any object satisfying the protocol; its ``model`` attribute is the
        registry key. Registering an existing key replaces the builder.
    """
    _REGISTRY[builder.model] = builder


def available_models() -> tuple[str, ...]:
    """
    Model keys with a registered builder.

    Returns
    -------
    tuple of str
        Sorted registry keys, suitable for an error message or a GUI combo.
    """
    return tuple(sorted(_REGISTRY))


def build_material_card(spec: MaterialCardSpec) -> Any:
    """
    Build the ``*MAT_*`` keyword for *spec* via its registered builder.

    Parameters
    ----------
    spec : MaterialCardSpec
        Calibrated spec; ``spec.model`` selects the builder.

    Returns
    -------
    Any
        The ``ansys.dyna.core.keywords`` material keyword produced by the
        selected builder — the concrete class varies by model.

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


def build_eos_card(spec: MaterialCardSpec) -> Any | None:
    """
    Build the ``*EOS_*`` keyword paired with *spec*'s material card.

    Parameters
    ----------
    spec : MaterialCardSpec
        Calibrated spec; ``spec.model`` selects the builder.

    Returns
    -------
    Any or None
        The EOS keyword (``eosid == spec.mid``), or None when the material
        is self-contained. Builders registered without a ``build_eos``
        method are read as None -- the hook is optional so third-party
        builders predating it keep working.

    Raises
    ------
    ValueError
        If no builder is registered for ``spec.model``.

    See Also
    --------
    build_material_card : The ``*MAT_*`` half of the pair.
    eos_ids_for_specs : The mid -> eosid map the mesh's ``*PART`` needs.
    """
    builder = _REGISTRY.get(spec.model)
    if builder is None:
        raise ValueError(
            f"No material-card builder registered for model {spec.model!r}; "
            f"available: {available_models()}"
        )
    build_eos = getattr(builder, "build_eos", None)
    return None if build_eos is None else build_eos(spec)


def eos_ids_for_specs(
    specs: Iterable[MaterialCardSpec],
) -> dict[int, int]:
    """
    Map ``mid -> eosid`` for the specs whose material needs an EOS.

    Pure -- reads the builders' ``requires_eos`` flag and never imports
    ``ansys`` -- so the mesh writer can stamp ``*PART`` ``EOSID`` fields
    before the deck is assembled. The pairing is one EOS per material, so
    ``eosid == mid``.

    Parameters
    ----------
    specs : iterable of MaterialCardSpec
        The deck's specs, one per mesh ``mid``.

    Returns
    -------
    dict of int to int
        ``{mid: eosid}`` for EOS-requiring materials only; empty when every
        material is self-contained. Specs whose model has no registered
        builder are skipped -- :func:`build_material_card` raises on them
        later with a better message.

    See Also
    --------
    dynamat.mechanical.shpb.sim.runner.set_part_eos_ids : The consumer.
    """
    out: dict[int, int] = {}
    for spec in specs:
        builder = _REGISTRY.get(spec.model)
        if builder is not None and getattr(builder, "requires_eos", False):
            out[spec.mid] = spec.mid
    return out
