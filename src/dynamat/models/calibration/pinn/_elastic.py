"""Elastic-cap helpers — sub-yield stress correction shared across JC-PINN.

Role
----
The single source of truth for the elastic-cap rule
``σ = min(E·max(ε, 0), σ_model)`` applied throughout JC-PINN at the
boundary between the elastic (sub-yield) and plastic regimes.
Without this cap, the network surface can over-predict in the
sub-elastic regime where its training signal is weakest;
``σ ≤ E·ε`` is the physical constraint.

Two pure-function helpers, scalar and vectorised — chosen at the
call site by input shape:

- :func:`elastic_cap` — scalar ``(float, float, float | None) -> float``.
  Used by the forward solver's ODE RHS where one σ is queried per step.
- :func:`elastic_cap_array` — vectorised ``(ndarray, ndarray, float | None) -> ndarray``.
  Used by grid-based surfaces, per-test trajectory caps in the
  assessor, and ensemble-predictor Mode 1 aggregate curves.

Both accept ``E_mpa = None`` as a "cap disabled" sentinel and return
``sigma_model`` unchanged in that case.  No numpy required at module
scope when callers only need the scalar form (numpy is imported once
at top, but the scalar function doesn't touch it).

Ontology Terms
--------------
None.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.forward.solver` — scalar call site
  inside scipy ODE RHS (:func:`constitutive_predict`,
  :func:`shpb_predict`).
- :mod:`dynamat.models.calibration.pinn.assessment.model_assessor` — vectorised
  call site capping per-test σ_NN / σ_JC over the full time series.
- :mod:`dynamat.models.calibration.pinn.assessment.surfaces` — vectorised
  consumer; the four grid surface methods (sigma_vs_eps,
  sigma_vs_edot, residual_surface, sensitivity) call
  :func:`elastic_cap_array` on the σ-valued surfaces.
- :mod:`dynamat.models.calibration.pinn.ensemble.predictor` — vectorised call
  site in Mode 1 (aggregate trajectory curve).

Public API
----------
- :func:`elastic_cap`
- :func:`elastic_cap_array`

Notes
-----
The module is intentionally leaf-only — zero imports back into any
JC-PINN subpackage, so any subpackage can import without creating a
cross-subpackage edge.  Lift-able to ``models/_elastic.py`` (one
directory up) if a future material-model subpackage (e.g. JC_fit)
needs the same rule; the API surface (two free functions) is stable
across the move.
"""

import numpy as np


def elastic_cap(
    sigma_model: float, eps: float, E_mpa: float | None,
) -> float:
    """Apply the scalar elastic-cap rule: ``σ = min(E·max(ε, 0), σ_model)``.

    Parameters
    ----------
    sigma_model : float
        Model-predicted stress in MPa (typically a single-point NN
        query inside an ODE RHS).
    eps : float
        Current scalar strain.
    E_mpa : float or None
        Specimen elastic modulus in MPa.  ``None`` disables the cap
        and the function returns ``sigma_model`` unchanged.

    Returns
    -------
    float
        Stress in MPa, capped at the elastic limit when ``E_mpa`` is
        provided.

    Examples
    --------
    >>> elastic_cap(100.0, 0.01, None)
    100.0
    >>> elastic_cap(10000.0, 0.01, 70000.0)
    700.0
    >>> elastic_cap(50.0, 0.01, 70000.0)
    50.0
    """
    if E_mpa is None:
        return sigma_model
    return min(E_mpa * max(eps, 0.0), sigma_model)


def elastic_cap_array(
    sigma_model: np.ndarray, eps: np.ndarray, E_mpa: float | None,
) -> np.ndarray:
    """Apply the vectorised elastic-cap rule.

    Numpy-broadcast equivalent of :func:`elastic_cap`: returns
    ``np.minimum(E_mpa · np.maximum(eps, 0), sigma_model)``.  Both
    inputs must broadcast against each other (the caller is
    responsible for shape compatibility); the cap rule itself is
    elementwise.

    Parameters
    ----------
    sigma_model : np.ndarray
        Model-predicted stress in MPa, any shape.
    eps : np.ndarray
        Strain, broadcastable against ``sigma_model``.
    E_mpa : float or None
        Specimen elastic modulus in MPa.  ``None`` disables the cap
        and the function returns ``sigma_model`` unchanged (without
        copying).

    Returns
    -------
    np.ndarray
        Stress in MPa with the elementwise elastic cap applied when
        ``E_mpa`` is provided.

    Examples
    --------
    >>> import numpy as np
    >>> sigma = np.array([100.0, 200.0, 10000.0])
    >>> eps = np.array([0.001, 0.05, 0.01])
    >>> elastic_cap_array(sigma, eps, E_mpa=70000.0)
    array([ 70., 200., 700.])
    """
    if E_mpa is None:
        return sigma_model
    return np.minimum(E_mpa * np.maximum(eps, 0.0), sigma_model)
