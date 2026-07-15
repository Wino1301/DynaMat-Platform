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

Public API
----------
- :func:`aggregate_params`
"""

from collections.abc import Sequence

import numpy as np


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
