"""Cross-seed constitutive-parameter aggregation primitives.

Role
----
Pure-function aggregation primitives consumed by both :mod:`runner`
and :mod:`predictor`: median + IQR per parameter across N seeds,
plus the canonical "median seed" selection (the seed whose parameter
vector has the smallest IQR-weighted L1 distance from the per-param
median).  Single audit point for the aggregation algorithm.

Median seed = ``argmin_i Σ_p |p_i − median_p| / iqr_safe_p`` — the
seed whose parameter vector has the smallest IQR-weighted L1 distance
from the per-param median.  ``iqr_safe_p`` is the raw ``iqr_p`` (which
is what makes the parameters commensurable), falling back to ``1.0``
only when that IQR collapses to numerical zero (``iqr_p <= 1e-10``,
i.e. all seeds agree on the parameter to numerical precision) so the
score divides by ~0 nowhere.  This is a near-collapse guard, *not* a
``max(iqr, 1.0)`` floor — the latter would flatten every sub-unit IQR
to 1 and defeat the commensurability the division is for.

Model-agnostic: parameter names are taken from the per-seed dicts
themselves (insertion order — the callers build them by iterating
``model.param_names``), so JC's five and ZA's six/seven flow through
the same helper with no registered list kept here.

Ontology Terms
--------------
None.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` —
  :class:`EnsembleRunner._aggregate` consumes
  :func:`aggregate_params` after collecting per-seed
  ``training_result.jc_params``.
- :mod:`dynamat.models.calibration.pinn.ensemble.predictor` —
  :class:`EnsemblePredictor._extract_jc_params` consumes the same
  helper after collecting per-seed ``jc.get_params()``.
- :mod:`dynamat.models.calibration.pinn.ensemble.snapshot` —
  re-aggregates a stage-re-derived ensemble through the same four
  primitives, so a rebuilt consensus and a freshly-trained one are
  computed by identical code.

Public API
----------
- :data:`ADEQUACY_RHO_R_THRESHOLD`
- :func:`aggregate_params`
- :func:`param_spread`
- :func:`adequacy_concordance`
- :func:`surface_uncertainty_grid`
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

# Concordance threshold for "adequate" rho_r.  A seed's median
# per-test |rho_r| below this value is treated as model-adequate
# (residual lag-1 autocorrelation small enough that the constitutive
# form captures the NN surface well).  0.3 is the conventional cutoff
# used in the calibration audit notes.  Re-exported from
# :mod:`.runner` for backwards compatibility with existing importers.
ADEQUACY_RHO_R_THRESHOLD: float = 0.3

#: Surface-uncertainty probe grid — 50 strain × 20 log-spaced rate
#: points at ``T* = 0``.  Fixed so the metric is comparable across
#: runs of the same material.
_SURFACE_GRID_N_EPS: int = 50
_SURFACE_GRID_N_EDOT: int = 20


def aggregate_params(
    per_seed: Sequence[dict[str, float]],
) -> tuple[dict[str, float], dict[str, float], int]:
    """Compute per-parameter median + IQR + median-seed index across seeds.

    Parameters
    ----------
    per_seed : Sequence[dict[str, float]]
        One dict per seed, keyed by the model's parameter names in
        canonical order (JC: A/B/n/C/m; ZA: C1..C5/C6/n).  All seeds
        must share the first seed's key set.  The runner pulls these
        from ``sr.training_result.jc_params``; the predictor pulls
        from ``parameter_layer.get_params()``.

    Returns
    -------
    median : dict[str, float]
        Per-parameter median across seeds, keyed by parameter name.
    iqr : dict[str, float]
        Per-parameter inter-quartile range (Q3 − Q1) across seeds.
    median_seed_index : int
        0-based index of the seed minimizing
        ``Σ_p |p_i − median_p| / iqr_safe_p`` (the raw ``iqr_p``, or
        ``1.0`` where ``iqr_p <= 1e-10``).

    Notes
    -----
    The IQR-weighted L1 distance is normalised so different
    parameters contribute commensurably (an A-deviation of 50 MPa
    and an n-deviation of 0.1 are weighted by their respective
    IQRs).  The ``iqr_p if iqr_p > 1e-10 else 1.0`` guard handles the
    degenerate case of an IQR that collapses to numerical zero —
    without it, any non-zero deviation in that parameter would
    dominate the score via division by ~1e-15.  It is deliberately a
    near-collapse guard, *not* a ``max(iqr, 1.0)`` floor: flooring
    every sub-unit IQR to 1 would de-weight the small-spread
    parameters (n, C, m) and let A/B dominate the seed selection.
    """
    n_seeds = len(per_seed)
    if n_seeds == 0:
        raise ValueError("aggregate_params: per_seed is empty")

    # Parameter names from the first seed dict — insertion order is the
    # canonical model.param_names order the callers built the dicts in.
    param_names = tuple(per_seed[0].keys())

    # Per-parameter median + IQR
    values = {p: np.array([s[p] for s in per_seed]) for p in param_names}
    median = {p: float(np.median(values[p])) for p in param_names}
    iqr = {
        p: float(np.percentile(values[p], 75) - np.percentile(values[p], 25))
        for p in param_names
    }

    # Median seed: argmin of IQR-weighted L1 distance from median vector.
    best_idx = 0
    best_score = float("inf")
    for idx, params in enumerate(per_seed):
        score = 0.0
        for p in param_names:
            iqr_safe = iqr[p] if iqr[p] > 1e-10 else 1.0
            score += abs(params[p] - median[p]) / iqr_safe
        if score < best_score:
            best_score = score
            best_idx = idx

    return median, iqr, best_idx


def param_spread(per_seed: Sequence[dict[str, float]]) -> float:
    """Maximum coefficient of variation across the model's parameters.

    The ``dyn:ParamSpreadMetric`` value: ``max_p std_p / |mean_p|``
    over the seeds.  A parameter whose mean collapses to numerical
    zero contributes ``0.0`` rather than dividing by ~0.

    Parameters
    ----------
    per_seed : Sequence[dict[str, float]]
        Same shape :func:`aggregate_params` takes.

    Returns
    -------
    float
        Largest per-parameter CV; ``0.0`` for an empty sequence.
    """
    if not per_seed:
        return 0.0
    cvs = []
    for name in per_seed[0]:
        arr = np.array([s[name] for s in per_seed], dtype=float)
        mean = float(np.mean(arr))
        cvs.append(float(np.std(arr)) / abs(mean) if abs(mean) > 1e-10 else 0.0)
    return max(cvs) if cvs else 0.0


def seed_rho_r_median(assessment: dict[str, Any] | None) -> float:
    """Median per-test ``|rho_r|`` of one seed's assessment.

    Returns ``0.0`` (i.e. adequate) when the assessment carries no
    per-test rows or no ``rho_r`` values — a partial-data seed must
    not suppress concordance, and the CSV writer needs the same
    number the concordance count is derived from.
    """
    per_test = (assessment or {}).get("per_test", []) or []
    values = [t["rho_r"] for t in per_test if t.get("rho_r") is not None]
    if not values:
        return 0.0
    return float(np.median(np.abs(values)))


def adequacy_concordance(
    assessments: Sequence[dict[str, Any] | None],
) -> float:
    """Fraction of seeds whose median per-test ``|rho_r|`` is adequate.

    Parameters
    ----------
    assessments : Sequence[dict or None]
        One :class:`AssessmentResult` per seed.

    Returns
    -------
    float
        ``n_adequate / n_seeds`` against
        :data:`ADEQUACY_RHO_R_THRESHOLD`; ``0.0`` for an empty
        sequence.
    """
    if not assessments:
        return 0.0
    n_adequate = sum(
        1 for a in assessments
        if seed_rho_r_median(a) < ADEQUACY_RHO_R_THRESHOLD
    )
    return n_adequate / len(assessments)


def surface_uncertainty_grid(
    networks: Sequence[Any],
    dataset: Any,
    device: str = "cpu",
) -> tuple[float, list[dict[str, float]]]:
    """Median cross-seed IQR of σ̂ over a fixed (ε, ε̇) grid at ``T* = 0``.

    Parameters
    ----------
    networks : Sequence
        One :class:`SeparableNetwork` per seed, already describing
        whichever snapshot stage the ensemble ships.
    dataset : CalibrationDataset
        Supplies ``strain_range`` / ``strain_rate_range`` — the grid
        spans the data envelope, not the normalization box.
    device : str, default "cpu"
        Torch device the forward passes run on.

    Returns
    -------
    tuple[float, list[dict[str, float]]]
        ``(median_iqr, grid_data)`` — the scalar
        ``dyn:SurfaceUncertaintyMetric`` (MPa) and one dict per grid
        point with keys ``eps`` / ``edot`` / ``sigma_median`` /
        ``sigma_iqr``, in the column order
        ``ensemble_summary/surface_uncertainty.csv`` expects.

    Notes
    -----
    Overlaps :meth:`SurfaceGenerator.generate_residual_surface`'s grid
    construction but not its semantics: this takes the IQR *across
    seeds* at each grid point, while the residual surface takes
    ``σ_NN − σ_model`` within a single seed.
    """
    import torch

    if not networks:
        return 0.0, []

    n_eps, n_edot = _SURFACE_GRID_N_EPS, _SURFACE_GRID_N_EDOT
    eps_vals = np.linspace(
        dataset.strain_range[0] + 1e-4, dataset.strain_range[1], n_eps,
    )
    edot_vals = np.logspace(
        np.log10(max(dataset.strain_rate_range[0], 1.0)),
        np.log10(dataset.strain_rate_range[1]),
        n_edot,
    )

    eps_grid, edot_grid = np.meshgrid(eps_vals, edot_vals, indexing="ij")
    device_t = torch.device(device)
    eps_flat = torch.tensor(
        eps_grid.ravel(), dtype=torch.float32, device=device_t)
    edot_flat = torch.tensor(
        edot_grid.ravel(), dtype=torch.float32, device=device_t)
    Ts_flat = torch.zeros_like(eps_flat)

    grid_size = n_eps * n_edot
    sigma_all = np.empty((len(networks), grid_size))
    for idx, network in enumerate(networks):
        network.eval()
        with torch.no_grad():
            sigma_all[idx] = network(
                eps_flat, edot_flat, Ts_flat).cpu().numpy()

    point_median = np.median(sigma_all, axis=0)
    point_iqr = (
        np.percentile(sigma_all, 75, axis=0)
        - np.percentile(sigma_all, 25, axis=0)
    )

    eps_ravel, edot_ravel = eps_grid.ravel(), edot_grid.ravel()
    grid_data = [
        {
            "eps": float(eps_ravel[k]),
            "edot": float(edot_ravel[k]),
            "sigma_median": float(point_median[k]),
            "sigma_iqr": float(point_iqr[k]),
        }
        for k in range(grid_size)
    ]
    return float(np.median(point_iqr)), grid_data
