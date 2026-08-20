"""Zerilli-Armstrong (MAT_065) registry descriptors — FCC + BCC variants.

Role
----
The two :class:`ConstitutiveModel` descriptors for the modified
Zerilli-Armstrong flow-stress law (LS-DYNA ``*MAT_MODIFIED_ZERILLI_ARMSTRONG``,
MAT_065).  FCC and BCC are **separate registry entries**, not a flagged
plugin: their flow-stress equations differ structurally (the FCC branch
couples plastic strain inside the thermal exponential; the BCC branch keeps
hardening athermal), and their calibration-parameter sets differ
(FCC ``{C1,C2,C3,C4,C5,m}``; BCC ``{C1,C2,C3,C4,C5,C6,n}``).  The variant
is resolved from the calibrated material's ``dyn:hasCrystalStructure``
descriptor — both descriptors declare ``selector="crystal_structure"``.

Flow-stress equation (MAT_065, pinned from ``docs/mat_065_ref.pdf``)
-------------------------------------------------------------------
With effective plastic strain ``eps``, strain rate ``edot``, the
time-unit normalised rate ``edot* = |edot| / edot_ref`` (``edot_ref`` is
the time-unit ``edot0``; ``1`` for SI seconds), absolute temperature
``T`` (Kelvin), and the shear-modulus ratio
``mu(T)/mu(293) = B1 + B2*T + B3*T**2``::

    FCC (exponent m):
        sigma = C1 + ( C2*eps**m * exp[(-C3 + C4*ln(edot*))*T] + C5 ) * mu

    BCC (exponent n):
        sigma = C1 + C2*exp[(-C3 + C4*ln(edot*))*T]
                   + ( C5*eps**n + C6 ) * mu

The branches differ structurally: FCC couples plastic strain *inside* the
thermal exponential and scales the whole thermal+strain block by ``mu``;
BCC keeps an athermal hardening block ``(C5*eps**n + C6)`` that ``mu``
scales while the bare thermal term ``C2*exp(...)`` is not mu-scaled.

Temperature reconstruction: the pipeline currency is homologous ``Tstar``;
each backend reconstructs ``T = T_room + clip(Tstar,0,1)*(T_melt - T_room)``
internally, so the upstream NN / solver / normalizer / collocation all
stay in ``Tstar`` space (the JC contract).  ``T_room`` / ``T_melt`` /
``mu_coeffs`` arrive on the shared :class:`~.base.ModelContext` (P4b) — the
uniform fifth argument ``stress(theta, eps, edot, Tstar, ctx)`` that
Johnson-Cook and Zerilli-Armstrong both accept, so a single caller drives
either family.  ``ctx.T_melt`` MUST be set for ZA (raises otherwise).

Scope status
------------
Bounds/selector metadata (P3b), the numpy/torch flow-stress backends with
a parity test (P4a), and the uniform :class:`ModelContext` contract (P4b)
are in place.  Still pending: the ``mu(T)`` ``B1..B3`` ontology/loader
plumbing (currently ``mu_coeffs`` defaults to ``(1,0,0)`` = T-independent),
the ``ZerilliArmstrongBuilder`` FEA card (P4c), and headless training
integration / the (material, model) factory (P5).

Ontology Terms
--------------
The descriptors reference (as opaque prefixed strings, resolved by the
loader):

- ``dyn:ZAParameterBounds`` — the bounds-card RDF class.
- ``dyn:hasZAYieldStrength`` (C1, gray-zone child of
  ``dyn:hasYieldStrength``).
- ``dyn:hasZA_C2`` / ``dyn:hasZA_C3`` / ``dyn:hasZA_C4`` / ``dyn:hasZA_C5``
  / ``dyn:hasZA_C6`` — private ZA kinetics predicates.
- ``dyn:hasZAHardeningExponent`` (m for FCC, n for BCC; gray-zone child of
  ``dyn:hasHardeningExponent``).

Related Modules
---------------
- :mod:`.base` — :class:`ConstitutiveModel`, the descriptor type.
- :mod:`.registry` — registers both variants at import time.
- :mod:`.johnson_cook` — the peer single-variant model.

Public API
----------
- :data:`ZA_FCC_PARAM_NAMES`, :data:`ZA_BCC_PARAM_NAMES`
- :data:`ZA_FCC_PARAM_MAP`, :data:`ZA_BCC_PARAM_MAP`
- :func:`za_stress_fcc_np`, :func:`za_stress_fcc_torch`
- :func:`za_stress_bcc_np`, :func:`za_stress_bcc_torch`
- :data:`ZERILLI_ARMSTRONG_FCC`, :data:`ZERILLI_ARMSTRONG_BCC`

Notes
-----
The FCC exponent is ``m`` and the BCC exponent is ``n`` (MAT_065 card
semantics: ``N = 0`` selects FCC and uses ``m``; ``N > 0`` selects BCC).
Both map to the same gray-zone child predicate
``dyn:hasZAHardeningExponent`` on the bounds card, so the FCC fallback
card (``dyn:FCCMetalZABounds``, which omits ``C6``) round-trips through
the FCC descriptor's six-name set.

**Torch stays optional** — each ``*_torch`` backend imports torch lazily,
so importing this module (and the registry) never requires PyTorch.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .base import DEFAULT_CONTEXT, ConstitutiveModel, ModelContext

# Numerical floor on |edot| before the log — prevents log(0) without
# flattening sub-reference rates (mirrors the Johnson-Cook guard).
_EDOT_FLOOR = 1e-3

#: MAT_065 FCC branch calibration parameters {C1, C2, C3, C4, C5, m}.
ZA_FCC_PARAM_NAMES: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "m")

#: MAT_065 BCC branch calibration parameters {C1..C6, n}.
ZA_BCC_PARAM_NAMES: tuple[str, ...] = ("C1", "C2", "C3", "C4", "C5", "C6", "n")

#: Bounds-card predicate per ZA-FCC parameter (loader side).  C1 and the
#: exponent reuse the gray-zone children of the shared material predicates;
#: C2..C5 are private ZA kinetics predicates.
ZA_FCC_BOUNDS_PROPS: dict[str, str] = {
    "C1": "dyn:hasZAYieldStrength",
    "C2": "dyn:hasZA_C2",
    "C3": "dyn:hasZA_C3",
    "C4": "dyn:hasZA_C4",
    "C5": "dyn:hasZA_C5",
    "m": "dyn:hasZAHardeningExponent",
}

#: Bounds-card predicate per ZA-BCC parameter (loader side).  Adds C6 and
#: uses ``n`` as the (gray-zone) hardening exponent.
ZA_BCC_BOUNDS_PROPS: dict[str, str] = {
    "C1": "dyn:hasZAYieldStrength",
    "C2": "dyn:hasZA_C2",
    "C3": "dyn:hasZA_C3",
    "C4": "dyn:hasZA_C4",
    "C5": "dyn:hasZA_C5",
    "C6": "dyn:hasZA_C6",
    "n": "dyn:hasZAHardeningExponent",
}

# Parameter-card maps (writer side): (property_local_name, qkdv, unit).
# C1/C2/C5/C6 are stress-like (MegaPA); C3/C4 are per-Kelvin
# (InverseTemperature); the exponent is dimensionless.  Mirrors the units on
# the ZA bounds individuals (za_calibration_individuals.ttl).
_ZA_YIELD = ("hasZAYieldStrength", "qkdv:ForcePerArea", "unit:MegaPA")
_ZA_EXP = ("hasZAHardeningExponent", "qkdv:DimensionlessRatio", "unit:UNITLESS")

#: Parameter-card map per ZA-FCC parameter (writer side).
ZA_FCC_PARAM_MAP: dict[str, tuple[str, str, str]] = {
    "C1": _ZA_YIELD,
    "C2": ("hasZA_C2", "qkdv:ForcePerArea",        "unit:MegaPA"),
    "C3": ("hasZA_C3", "qkdv:InverseTemperature",  "unit:PER-K"),
    "C4": ("hasZA_C4", "qkdv:InverseTemperature",  "unit:PER-K"),
    "C5": ("hasZA_C5", "qkdv:ForcePerArea",        "unit:MegaPA"),
    "m": _ZA_EXP,
}

#: Parameter-card map per ZA-BCC parameter (writer side).
ZA_BCC_PARAM_MAP: dict[str, tuple[str, str, str]] = {
    "C1": _ZA_YIELD,
    "C2": ("hasZA_C2", "qkdv:ForcePerArea",        "unit:MegaPA"),
    "C3": ("hasZA_C3", "qkdv:InverseTemperature",  "unit:PER-K"),
    "C4": ("hasZA_C4", "qkdv:InverseTemperature",  "unit:PER-K"),
    "C5": ("hasZA_C5", "qkdv:ForcePerArea",        "unit:MegaPA"),
    "C6": ("hasZA_C6", "qkdv:ForcePerArea",        "unit:MegaPA"),
    "n": _ZA_EXP,
}

# ---------------------------------------------------------------------------
# Flow-stress backends (MAT_065, pinned from docs/mat_065_ref.pdf)
# ---------------------------------------------------------------------------
#
# Uniform signature (both branches, both backends), shared with Johnson-Cook:
#   stress(theta, eps, edot, Tstar, ctx=DEFAULT_CONTEXT)
#
# theta : Mapping keyed by the branch param_names.
# eps/edot/Tstar : plastic strain / strain rate (/s) / homologous temperature.
# ctx   : ModelContext — ZA uses ctx.edot_ref (time-unit edot0), ctx.T_room /
#         ctx.T_melt (reconstruct absolute T = T_room + clip(Tstar,0,1)*(T_melt
#         -T_room)), and ctx.mu_coeffs = (B1, B2, B3) for mu(T)/mu(293) =
#         B1 + B2*T + B3*T**2.  ctx.T_melt MUST be set for ZA.


def _require_t_melt(ctx: ModelContext) -> float:
    """Return ``ctx.T_melt``, raising if unset (ZA needs absolute T)."""
    if ctx.T_melt is None:
        raise ValueError(
            "Zerilli-Armstrong stress requires ctx.T_melt (absolute "
            "temperature reconstruction); got ModelContext with T_melt=None"
        )
    return ctx.T_melt


def za_stress_fcc_np(
    theta: Mapping[str, float],
    eps: np.ndarray,
    edot: np.ndarray,
    Tstar: np.ndarray,
    ctx: ModelContext = DEFAULT_CONTEXT,
) -> np.ndarray:
    """Evaluate the MAT_065 FCC flow stress (numpy backend).

    ``sigma = C1 + ( C2*eps**m * exp[(-C3 + C4*ln(edot*))*T] + C5 ) * mu``.

    Parameters
    ----------
    theta : Mapping[str, float]
        Values keyed by :data:`ZA_FCC_PARAM_NAMES` (C1, C2, C3, C4, C5, m).
    eps, edot, Tstar : numpy.ndarray
        Plastic strain, strain rate /s, homologous temperature.
    ctx : ModelContext, default DEFAULT_CONTEXT
        Uses ``edot_ref``, ``T_room``, ``T_melt`` (required), ``mu_coeffs``.

    Returns
    -------
    numpy.ndarray
        Flow stress in MPa.
    """
    C1, C2, C3, C4, C5, m = (theta[k] for k in ZA_FCC_PARAM_NAMES)
    B1, B2, B3 = ctx.mu_coeffs
    T_melt = _require_t_melt(ctx)

    T = ctx.T_room + np.clip(Tstar, 0.0, 1.0) * (T_melt - ctx.T_room)
    eps_safe = np.maximum(eps, 1e-10)
    edot_star = np.maximum(np.abs(edot), _EDOT_FLOOR) / ctx.edot_ref
    thermal = np.exp((-C3 + C4 * np.log(edot_star)) * T)
    mu = B1 + B2 * T + B3 * T * T

    return C1 + (C2 * np.power(eps_safe, m) * thermal + C5) * mu


def za_stress_bcc_np(
    theta: Mapping[str, float],
    eps: np.ndarray,
    edot: np.ndarray,
    Tstar: np.ndarray,
    ctx: ModelContext = DEFAULT_CONTEXT,
) -> np.ndarray:
    """Evaluate the MAT_065 BCC flow stress (numpy backend).

    ``sigma = C1 + C2*exp[(-C3 + C4*ln(edot*))*T] + ( C5*eps**n + C6 ) * mu``.

    Parameters
    ----------
    theta : Mapping[str, float]
        Values keyed by :data:`ZA_BCC_PARAM_NAMES` (C1, C2, C3, C4, C5, C6,
        n).  Note this differs from the FCC set: BCC carries the extra
        athermal term ``C6`` and the hardening exponent ``n`` where FCC
        carries ``m``.
    eps, edot, Tstar : numpy.ndarray
        Plastic strain, strain rate /s, homologous temperature.
    ctx : ModelContext, default DEFAULT_CONTEXT
        Uses ``edot_ref``, ``T_room``, ``T_melt`` (required), ``mu_coeffs``.

    Returns
    -------
    numpy.ndarray
        Flow stress in MPa.

    Raises
    ------
    ValueError
        If ``ctx.T_melt`` is unset — the homologous-temperature
        reconstruction has no scale without it.

    See Also
    --------
    za_stress_fcc_np : the FCC branch; same ``ctx`` context, different theta.
    """
    C1, C2, C3, C4, C5, C6, n = (theta[k] for k in ZA_BCC_PARAM_NAMES)
    B1, B2, B3 = ctx.mu_coeffs
    T_melt = _require_t_melt(ctx)

    T = ctx.T_room + np.clip(Tstar, 0.0, 1.0) * (T_melt - ctx.T_room)
    eps_safe = np.maximum(eps, 1e-10)
    edot_star = np.maximum(np.abs(edot), _EDOT_FLOOR) / ctx.edot_ref
    thermal = np.exp((-C3 + C4 * np.log(edot_star)) * T)
    mu = B1 + B2 * T + B3 * T * T

    return C1 + C2 * thermal + (C5 * np.power(eps_safe, n) + C6) * mu


def za_stress_fcc_torch(
    theta: Mapping[str, "object"],
    eps: "object",
    edot: "object",
    Tstar: "object",
    ctx: ModelContext = DEFAULT_CONTEXT,
) -> "object":
    """Evaluate the MAT_065 FCC flow stress (differentiable torch backend).

    Numerically identical to :func:`za_stress_fcc_np` in torch ops so the
    result carries gradients back to any ``theta`` value that
    ``requires_grad``.  ``torch`` is imported lazily.

    See Also
    --------
    za_stress_fcc_np : numpy backend + full parameter docs.
    """
    import torch

    C1, C2, C3, C4, C5, m = (theta[k] for k in ZA_FCC_PARAM_NAMES)
    B1, B2, B3 = ctx.mu_coeffs
    T_melt = _require_t_melt(ctx)

    T = ctx.T_room + torch.clamp(Tstar, min=0.0, max=1.0) * (T_melt - ctx.T_room)
    eps_safe = torch.clamp(eps, min=1e-10)
    edot_star = torch.clamp(torch.abs(edot), min=_EDOT_FLOOR) / ctx.edot_ref
    thermal = torch.exp((-C3 + C4 * torch.log(edot_star)) * T)
    mu = B1 + B2 * T + B3 * T * T

    return C1 + (C2 * torch.pow(eps_safe, m) * thermal + C5) * mu


def za_stress_bcc_torch(
    theta: Mapping[str, "object"],
    eps: "object",
    edot: "object",
    Tstar: "object",
    ctx: ModelContext = DEFAULT_CONTEXT,
) -> "object":
    """Evaluate the MAT_065 BCC flow stress (differentiable torch backend).

    See Also
    --------
    za_stress_bcc_np : numpy backend + full parameter docs.
    """
    import torch

    C1, C2, C3, C4, C5, C6, n = (theta[k] for k in ZA_BCC_PARAM_NAMES)
    B1, B2, B3 = ctx.mu_coeffs
    T_melt = _require_t_melt(ctx)

    T = ctx.T_room + torch.clamp(Tstar, min=0.0, max=1.0) * (T_melt - ctx.T_room)
    eps_safe = torch.clamp(eps, min=1e-10)
    edot_star = torch.clamp(torch.abs(edot), min=_EDOT_FLOOR) / ctx.edot_ref
    thermal = torch.exp((-C3 + C4 * torch.log(edot_star)) * T)
    mu = B1 + B2 * T + B3 * T * T

    return C1 + C2 * thermal + (C5 * torch.pow(eps_safe, n) + C6) * mu


#: Zerilli-Armstrong FCC branch — registry descriptor.
ZERILLI_ARMSTRONG_FCC = ConstitutiveModel(
    key="zerilli_armstrong_fcc",
    family="zerilli_armstrong",
    param_names=ZA_FCC_PARAM_NAMES,
    display_name="Zerilli-Armstrong (FCC)",
    abbrev="ZA",
    bounds_props=ZA_FCC_BOUNDS_PROPS,
    bounds_class="dyn:ZAParameterBounds",
    param_map=ZA_FCC_PARAM_MAP,
    card_class="dyn:ZAParameterCard",
    activity_class="dyn:ZACalibrationActivity",
    bounds_link_prop="dyn:usedZABounds",
    ensemble_activity_class="dyn:ZAEnsembleCalibrationActivity",
    ensemble_card_class="dyn:ZAEnsembleParameterCard",
    stress_np=za_stress_fcc_np,
    stress_torch=za_stress_fcc_torch,
    selector="crystal_structure",
    # Analytic predicted-stress series column (dyn:ZAPredictedStress).
    stress_column="sigma_za",
)

#: Zerilli-Armstrong BCC branch — registry descriptor.
ZERILLI_ARMSTRONG_BCC = ConstitutiveModel(
    key="zerilli_armstrong_bcc",
    family="zerilli_armstrong",
    param_names=ZA_BCC_PARAM_NAMES,
    display_name="Zerilli-Armstrong (BCC)",
    abbrev="ZA",
    bounds_props=ZA_BCC_BOUNDS_PROPS,
    bounds_class="dyn:ZAParameterBounds",
    param_map=ZA_BCC_PARAM_MAP,
    card_class="dyn:ZAParameterCard",
    activity_class="dyn:ZACalibrationActivity",
    bounds_link_prop="dyn:usedZABounds",
    ensemble_activity_class="dyn:ZAEnsembleCalibrationActivity",
    ensemble_card_class="dyn:ZAEnsembleParameterCard",
    stress_np=za_stress_bcc_np,
    stress_torch=za_stress_bcc_torch,
    selector="crystal_structure",
    # Analytic predicted-stress series column (dyn:ZAPredictedStress).
    stress_column="sigma_za",
)
