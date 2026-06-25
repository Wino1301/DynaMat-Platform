"""Johnson-Cook flow stress — the single-source equation (numpy + torch).

Role
----
The one place the Johnson-Cook constitutive equation lives.  Both
calibration paths delegate here so a single edit changes both backends:

- :mod:`dynamat.models.calibration.fit.core.jc_model` (``jc_stress``) wraps
  :func:`jc_stress_np` for the scipy least-squares fit.
- :mod:`dynamat.models.calibration.pinn.core.parameter_layer` (``ParameterLayer``)
  wraps :func:`jc_stress_torch` inside the differentiable bounded-parameter
  layer.

The standard rate-term Johnson-Cook law::

    sigma = (A + B*eps^n) * (1 + C*ln(edot/edot_ref)) * (1 - Tstar^m)

with four numerical guards (small-strain clamp, strain-rate log floor,
rate-factor floor, homologous-temperature ceiling) applied identically
in both backends so a parameter vector evaluates to the same stress
whichever method produced it.

Ontology Terms
--------------
None at runtime.  The five parameter names (:data:`JC_PARAM_NAMES`) are
ontology-bound by the calibration writers when a fit result is
serialised; this module is pure numerics.

Related Modules
---------------
- :mod:`.base` — :class:`ConstitutiveModel`, the descriptor :data:`JOHNSON_COOK`
  instantiates.
- :mod:`.registry` — registers :data:`JOHNSON_COOK` under key
  ``"johnson_cook"``.
- :mod:`dynamat.models.calibration.fit.core.jc_model` /
  :mod:`dynamat.models.calibration.pinn.core.parameter_layer` — the two delegating
  consumers; they re-export :data:`_EDOT_FLOOR` / :data:`_RATE_FACTOR_FLOOR`
  for back-compat with existing imports.

Public API
----------
- :data:`JC_PARAM_NAMES`
- :data:`JC_BOUNDS_PROPS`
- :data:`JC_PARAM_MAP`
- :func:`jc_stress_np`
- :func:`jc_stress_torch`
- :data:`JOHNSON_COOK`

Notes
-----
**Torch stays optional.**  ``torch`` is imported lazily inside
:func:`jc_stress_torch`, so importing this module (and the registry)
never requires PyTorch — only *calling* the torch backend does.  This
preserves the JC_fit lazy-import contract (numpy-only path stays
torch-free).

**Sign convention.**  Compression-positive; strain is ``|true_strain|``,
stress comes back positive.  Callers normalise upstream.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from .base import DEFAULT_CONTEXT, ConstitutiveModel, ModelContext

#: Canonical Johnson-Cook parameter ordering.
JC_PARAM_NAMES: tuple[str, ...] = ("A", "B", "n", "C", "m")

# Numerical floor on |edot| before the log — prevents log(0) without
# flattening sub-reference rates (NOT clamped up to edot_ref).
_EDOT_FLOOR = 1e-3

# Lower clamp on the rate factor (1 + C*ln(edot/edot_ref)) so it never
# goes <= 0 for rates far below the reference rate.
_RATE_FACTOR_FLOOR = 0.05


def jc_stress_np(
    theta: Mapping[str, float],
    eps: np.ndarray,
    edot: np.ndarray,
    Tstar: np.ndarray,
    ctx: ModelContext = DEFAULT_CONTEXT,
) -> np.ndarray:
    """Evaluate the Johnson-Cook equation (numpy backend).

    Parameters
    ----------
    theta : Mapping[str, float]
        Parameter values keyed by :data:`JC_PARAM_NAMES`.
    eps : np.ndarray
        True (compression-positive) strain.  Clamped to ``1e-10`` for
        the ``eps^n`` term.
    edot : np.ndarray
        True strain rate /s.  ``|edot|`` is floored at :data:`_EDOT_FLOOR`
        before the log; sub-reference rates are rate-softened, not
        flattened.
    Tstar : np.ndarray
        Homologous temperature ``(T - T_room) / (T_melt - T_room)``,
        clipped to ``[0, 1 - 1e-7]``.
    ctx : ModelContext, default DEFAULT_CONTEXT
        Evaluation context; Johnson-Cook reads only ``ctx.edot_ref``
        (the reference strain rate ``edot_0``).

    Returns
    -------
    np.ndarray
        Flow stress in MPa.
    """
    edot_ref = ctx.edot_ref
    A, B, n, C, m = (theta[k] for k in JC_PARAM_NAMES)

    eps_safe = np.maximum(eps, 1e-10)
    hardening = A + B * np.power(eps_safe, n)

    edot_safe = np.maximum(np.abs(edot), _EDOT_FLOOR)
    rate = np.maximum(
        1.0 + C * np.log(edot_safe / edot_ref), _RATE_FACTOR_FLOOR,
    )

    Tstar_safe = np.clip(Tstar, 0.0, 1.0 - 1e-7)
    thermal = 1.0 - np.power(Tstar_safe, m)

    return hardening * rate * thermal


def jc_stress_torch(
    theta: Mapping[str, "object"],
    eps: "object",
    edot: "object",
    Tstar: "object",
    ctx: ModelContext = DEFAULT_CONTEXT,
) -> "object":
    """Evaluate the Johnson-Cook equation (differentiable torch backend).

    Numerically identical to :func:`jc_stress_np` but in torch ops so the
    result carries gradients back to any ``theta`` value that
    ``requires_grad`` (the bounded-parameter layer's δ).  ``torch`` is
    imported lazily here so the module stays importable without it.

    Parameters
    ----------
    theta : Mapping[str, torch.Tensor]
        Parameter values keyed by :data:`JC_PARAM_NAMES` (typically 0-d
        tensors that are views into the layer's bounded-parameter vector,
        so autograd flows back to δ).
    eps, edot, Tstar : torch.Tensor
        Strain, strain rate /s, and homologous temperature.  Same clamps
        as :func:`jc_stress_np`.
    ctx : ModelContext, default DEFAULT_CONTEXT
        Evaluation context; only ``ctx.edot_ref`` is used.

    Returns
    -------
    torch.Tensor
        Flow stress in MPa.
    """
    import torch

    edot_ref = ctx.edot_ref
    A, B, n, C, m = (theta[k] for k in JC_PARAM_NAMES)

    eps_safe = torch.clamp(eps, min=1e-10)
    hardening = A + B * torch.pow(eps_safe, n)

    edot_safe = torch.clamp(torch.abs(edot), min=_EDOT_FLOOR)
    rate = torch.clamp(
        1.0 + C * torch.log(edot_safe / edot_ref), min=_RATE_FACTOR_FLOOR,
    )

    Tstar_safe = torch.clamp(Tstar, min=0.0, max=1.0 - 1e-7)
    thermal = 1.0 - torch.pow(Tstar_safe, m)

    return hardening * rate * thermal


#: Bounds-card predicate per JC parameter (loader side).  A/n use the
#: JC-specific gray-zone subproperties (material_class.ttl split); B/C/m
#: stay on their bare predicates (JC-only, no ZA equivalent).
JC_BOUNDS_PROPS: dict[str, str] = {
    "A": "dyn:hasJCYieldStrength",
    "B": "dyn:hasHardeningConstant",
    "n": "dyn:hasJCHardeningExponent",
    "C": "dyn:hasStrainRateCoefficient",
    "m": "dyn:hasThermalSofteningCoefficient",
}

#: Parameter-card map per JC parameter (writer side):
#: ``(property_local_name, qkdv_prefixed, unit_prefixed)``.  The canonical
#: source for the calibration TTL writer's per-parameter QV emission;
#: ``calibration_io.ttl_writer.JC_PARAM_MAP`` aliases this.  A/n use the
#: gray-zone children so consensus never pools JC + ZA values.
JC_PARAM_MAP: dict[str, tuple[str, str, str]] = {
    "A": ("hasJCYieldStrength",             "qkdv:ForcePerArea",       "unit:MegaPA"),
    "B": ("hasHardeningConstant",           "qkdv:ForcePerArea",       "unit:MegaPA"),
    "n": ("hasJCHardeningExponent",         "qkdv:DimensionlessRatio", "unit:UNITLESS"),
    "C": ("hasStrainRateCoefficient",       "qkdv:DimensionlessRatio", "unit:UNITLESS"),
    "m": ("hasThermalSofteningCoefficient", "qkdv:DimensionlessRatio", "unit:UNITLESS"),
}

#: The Johnson-Cook model as a registry descriptor.
JOHNSON_COOK = ConstitutiveModel(
    key="johnson_cook",
    family="johnson_cook",
    param_names=JC_PARAM_NAMES,
    display_name="Johnson-Cook",
    abbrev="JC",
    bounds_props=JC_BOUNDS_PROPS,
    bounds_class="dyn:JCParameterBounds",
    param_map=JC_PARAM_MAP,
    card_class="dyn:JCParameterCard",
    activity_class="dyn:JCCalibrationActivity",
    bounds_link_prop="dyn:usedJCBounds",
    ensemble_activity_class="dyn:EnsembleCalibrationActivity",
    ensemble_card_class="dyn:EnsembleParameterCard",
    stress_np=jc_stress_np,
    stress_torch=jc_stress_torch,
    selector=None,
    # LS-DYNA tabulated deck target: MAT_224 (*MAT_TABULATED_JOHNSON_COOK).
    # ZA leaves this None (no native tabulated card -> surrogate only).
    tabulated_card="MAT_224",
    # Analytic predicted-stress series column (dyn:JCPredictedStress).
    stress_column="sigma_jc",
)
