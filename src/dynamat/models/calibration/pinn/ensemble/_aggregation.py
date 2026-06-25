"""Cross-seed JC parameter aggregation primitives.

Role
----
Pure-function aggregation primitives consumed by both :mod:`runner`
and :mod:`predictor`: median + IQR per JC parameter across N seeds,
plus the canonical "median seed" selection (the seed whose parameter
vector has the smallest IQR-weighted L1 distance from the per-param
median).  Single audit point for the aggregation algorithm.

Median seed = ``argmin_i Σ_p |p_i − median_p| / max(iqr_p, 1.0)`` —
the seed whose JC parameter vector has the smallest IQR-weighted
L1 distance from the per-param median.  The ``1.0`` fallback when
IQR collapses keeps the score stable in degenerate cases (all seeds
agree to numerical precision on a parameter).

Ontology Terms
--------------
None.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` —
  :class:`EnsembleRunner._aggregate` consumes
  :func:`aggregate_jc_params` after collecting per-seed
  ``training_result.jc_params``.
- :mod:`dynamat.models.calibration.pinn.ensemble.predictor` —
  :class:`EnsemblePredictor._extract_jc_params` consumes the same
  helper after collecting per-seed ``jc.get_params()``.

Public API
----------
- :func:`aggregate_jc_params`
"""

from collections.abc import Sequence

import numpy as np

# Canonical JC parameter ordering — matches JCParameterLayer.PARAM_NAMES
# but kept here as a module-level constant so the helper has zero
# imports back to the core/ subpackage.
PARAM_NAMES: tuple[str, ...] = ("A", "B", "n", "C", "m")


def aggregate_jc_params(
    per_seed: Sequence[dict[str, float]],
) -> tuple[dict[str, float], dict[str, float], int]:
    """Compute per-parameter median + IQR + median-seed index across seeds.

    Parameters
    ----------
    per_seed : Sequence[dict[str, float]]
        One dict per seed; each must contain the 5 JC parameter keys
        ``A``, ``B``, ``n``, ``C``, ``m``.  The runner pulls these
        from ``sr.training_result.jc_params``; the predictor pulls
        from ``jc_layer.get_params()``.

    Returns
    -------
    median : dict[str, float]
        Per-parameter median across seeds, keyed by parameter name.
    iqr : dict[str, float]
        Per-parameter inter-quartile range (Q3 − Q1) across seeds.
    median_seed_index : int
        0-based index of the seed minimizing
        ``Σ_p |p_i − median_p| / max(iqr_p, 1.0)``.

    Notes
    -----
    The IQR-weighted L1 distance is normalised so different
    parameters contribute commensurably (an A-deviation of 50 MPa
    and an n-deviation of 0.1 are weighted by their respective
    IQRs).  The ``max(iqr, 1.0)`` floor handles the degenerate case
    of an IQR that collapses to numerical zero — without it, any
    non-zero deviation in that parameter would dominate the score
    via division by ~1e-15.
    """
    n_seeds = len(per_seed)
    if n_seeds == 0:
        raise ValueError("aggregate_jc_params: per_seed is empty")

    # Per-parameter median + IQR
    values = {p: np.array([s[p] for s in per_seed]) for p in PARAM_NAMES}
    median = {p: float(np.median(values[p])) for p in PARAM_NAMES}
    iqr = {
        p: float(np.percentile(values[p], 75) - np.percentile(values[p], 25))
        for p in PARAM_NAMES
    }

    # Median seed: argmin of IQR-weighted L1 distance from median vector.
    best_idx = 0
    best_score = float("inf")
    for idx, params in enumerate(per_seed):
        score = 0.0
        for p in PARAM_NAMES:
            iqr_safe = iqr[p] if iqr[p] > 1e-10 else 1.0
            score += abs(params[p] - median[p]) / iqr_safe
        if score < best_score:
            best_score = score
            best_idx = idx

    return median, iqr, best_idx
