"""Pure NumPy Johnson-Cook stress equation.

Numerical guards match JC_PINN/jc_layer.py:61-70.
"""

import numpy as np
from typing import Callable, Dict, Tuple

PARAM_NAMES = ("A", "B", "n", "C", "m")


def jc_stress(
    params: np.ndarray,
    eps: np.ndarray,
    eps_dot: np.ndarray,
    T_star: np.ndarray,
    eps_dot_0: float = 1.0,
) -> np.ndarray:
    """Evaluate the standard Johnson-Cook equation.

    sigma = (A + B * eps^n) * (1 + C * ln(edot/edot0)) * (1 - T*^m)

    Args:
        params: Array of [A, B, n, C, m].
        eps: True strain (N,).
        eps_dot: True strain rate /s (N,).
        T_star: Homologous temperature (N,).
        eps_dot_0: Reference strain rate (default 1.0 /s).

    Returns:
        JC stress in MPa (N,).
    """
    A, B, n, C, m = params

    eps_safe = np.maximum(eps, 1e-10)
    hardening = A + B * np.power(eps_safe, n)

    edot_safe = np.maximum(np.abs(eps_dot), eps_dot_0)
    rate = 1.0 + C * np.log(edot_safe / eps_dot_0)

    Tstar_safe = np.clip(T_star, 0.0, 1.0 - 1e-7)
    thermal = 1.0 - np.power(Tstar_safe, m)

    return hardening * rate * thermal


def jc_stress_callable(
    params_dict: Dict[str, float],
    eps_dot_0: float = 1.0,
) -> Callable:
    """Return a callable sigma(eps, eps_dot, T_star) for forward solver interop.

    Args:
        params_dict: Dict with keys A, B, n, C, m.
        eps_dot_0: Reference strain rate.

    Returns:
        Callable accepting (eps, eps_dot, T_star) arrays.
    """
    params = np.array([params_dict[p] for p in PARAM_NAMES])
    return lambda eps, edot, Ts: jc_stress(params, eps, edot, Ts, eps_dot_0)
