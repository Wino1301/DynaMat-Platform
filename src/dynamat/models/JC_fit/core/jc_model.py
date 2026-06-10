"""Pure-NumPy Johnson-Cook flow-stress equation.

Role
----
The closed-form Johnson-Cook constitutive equation as a vectorised
NumPy function plus a thin callable adapter that bakes a parameter
dict into a ``(eps, eps_dot, T_star)``-only signature for use with
forward solvers that expect a curve-of-best-fit callable.

The numerical guards (small-strain clamp + strain-rate log floor +
rate-factor floor + homologous-temperature ceiling) mirror those in
:mod:`dynamat.models.JC_PINN.core.jc_layer` so the simplified-fit
path produces stresses comparable to the PINN's differentiable JC
layer for the same parameter vector.  See
:class:`dynamat.models.JC_PINN.core.jc_layer.JCParameterLayer` for
the corresponding torch implementation.

Ontology Terms
--------------
None directly used at runtime.  The five parameter names this module
operates on (``A``, ``B``, ``n``, ``C``, ``m``) are ontology-bound
via :data:`dynamat.models.calibration_io.ttl_writer.JC_PARAM_MAP`
when the writer serialises a fit result.

Related Modules
---------------
- :mod:`dynamat.models.JC_fit.core.fit` — primary consumer; calls
  :func:`jc_stress` inside the scipy ``least_squares`` residual
  function.
- :mod:`dynamat.models.JC_fit.assessment.diagnostics` — calls
  :func:`jc_stress` at fit-time to compute per-test predicted stresses
  for the residual + DQV metrics.
- :mod:`dynamat.models.JC_PINN.core.jc_layer` — torch sibling
  carrying the same numerical guards; the two implementations must
  stay in sync so JC parameter values transfer cleanly between
  calibration methods.

Public API
----------
- :data:`PARAM_NAMES` — canonical ordering ``("A", "B", "n", "C", "m")``.
- :func:`jc_stress`
- :func:`jc_stress_callable`

Notes
-----
**Sign convention.**  Compression-positive throughout — strain is
``|true_strain|``, stress comes back positive.  The platform's SHPB
data pipeline normalises raw signals to this convention upstream
(see :class:`dynamat.mechanical.shpb.core.PulseAligner`); callers
in other contexts should ``np.abs`` their strain inputs before
invoking :func:`jc_stress` if their data carries the engineering
sign convention.
"""

from collections.abc import Callable

import numpy as np

PARAM_NAMES: tuple[str, ...] = ("A", "B", "n", "C", "m")

# Numerical floor on |eps_dot| before the log — prevents log(0) without
# flattening sub-reference rates.  Mirrors jc_layer._EDOT_FLOOR (kept
# as a local copy so this module stays torch-free).
_EDOT_FLOOR = 1e-3

# Lower clamp on the rate factor (1 + C·ln(edot/edot_ref)) so it never
# goes <= 0 far below the reference rate.  Mirrors
# jc_layer._RATE_FACTOR_FLOOR.
_RATE_FACTOR_FLOOR = 0.05


def jc_stress(
    params: np.ndarray,
    eps: np.ndarray,
    eps_dot: np.ndarray,
    T_star: np.ndarray,
    eps_dot_0: float = 1.0,
) -> np.ndarray:
    """Evaluate the standard Johnson-Cook equation.

    ::

        σ = (A + B·ε^n) · (1 + C·ln(ε̇/ε̇₀)) · (1 − T*^m)

    Parameters
    ----------
    params : np.ndarray
        Shape ``(5,)`` array of ``[A, B, n, C, m]``.
    eps : np.ndarray
        True (compression-positive) strain, shape ``(N,)``.
    eps_dot : np.ndarray
        True strain rate /s, shape ``(N,)``.  Absolute value is taken
        internally so engineering-sign callers don't need to ``np.abs``.
    T_star : np.ndarray
        Homologous temperature ``(T - T_room) / (T_melt - T_room)``,
        shape ``(N,)``.  Clipped to ``[0, 1 - 1e-7]`` to keep the
        thermal-softening term real-valued at melting.
    eps_dot_0 : float, default 1.0
        Reference strain rate (units must match ``eps_dot``).  Rates
        below ``eps_dot_0`` are NOT flattened — they yield a genuine
        sub-unity rate factor, floored at :data:`_RATE_FACTOR_FLOOR`;
        only :data:`_EDOT_FLOOR` guards the log against zero rates.

    Returns
    -------
    np.ndarray
        JC stress in MPa, shape ``(N,)``.

    Notes
    -----
    The numerical guards (``eps_safe``, ``edot_safe`` +
    rate-factor floor, ``Tstar_safe``) are exactly those used by
    :class:`dynamat.models.JC_PINN.core.jc_layer.JCParameterLayer` so
    a parameter vector calibrated by either method evaluates to the
    same numerical stress here.
    """
    A, B, n, C, m = params

    eps_safe = np.maximum(eps, 1e-10)
    hardening = A + B * np.power(eps_safe, n)

    edot_safe = np.maximum(np.abs(eps_dot), _EDOT_FLOOR)
    rate = np.maximum(
        1.0 + C * np.log(edot_safe / eps_dot_0), _RATE_FACTOR_FLOOR,
    )

    Tstar_safe = np.clip(T_star, 0.0, 1.0 - 1e-7)
    thermal = 1.0 - np.power(Tstar_safe, m)

    return hardening * rate * thermal


def jc_stress_callable(
    params_dict: dict[str, float],
    eps_dot_0: float = 1.0,
) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
    """Bind a parameter dict into a forward-solver-compatible callable.

    Returns a function with signature ``σ(eps, eps_dot, T_star)`` so
    downstream code that consumes constitutive-model callables (forward
    ODE solvers, plotting helpers, MAT_224 export) doesn't need to know
    the JC parameter ordering or carry a closure separately.

    Parameters
    ----------
    params_dict : dict[str, float]
        Parameter values keyed by name.  Must contain every key in
        :data:`PARAM_NAMES`.
    eps_dot_0 : float, default 1.0
        Reference strain rate passed through to :func:`jc_stress` on
        every call.

    Returns
    -------
    Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
        Closure that takes ``(eps, eps_dot, T_star)`` arrays and
        returns stress in MPa.
    """
    params = np.array([params_dict[p] for p in PARAM_NAMES])
    return lambda eps, edot, Ts: jc_stress(params, eps, edot, Ts, eps_dot_0)
