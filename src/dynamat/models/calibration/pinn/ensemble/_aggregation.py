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
:func:`assess_consensus` re-shapes its summary into DQV metric
references (as opaque prefixed strings, resolved by the writers):
``dyn:RMSEMetric`` / ``dyn:NRMSEMetric`` / ``dyn:CCCMetric`` /
``dyn:MeanBiasMetric`` / ``dyn:MaxAbsErrorMetric`` /
``dyn:ResidualAutocorrDataMetric`` — the same six the SimplifiedFit
card emits, because both describe a *constitutive parameter vector
against experimental data* (unlike the per-seed cards, whose fit
metrics describe the NN surface).

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` —
  :class:`EnsembleRunner._aggregate` consumes
  :func:`aggregate_ensemble` after collecting per-seed
  ``training_result.jc_params`` (+ assessments, networks, stages).
- :mod:`dynamat.models.calibration.pinn.ensemble.predictor` —
  :class:`EnsemblePredictor._extract_jc_params` consumes
  :func:`aggregate_params` after collecting per-seed ``jc.get_params()``.
- :mod:`dynamat.models.calibration.pinn.ensemble.snapshot` —
  re-aggregates a stage-re-derived ensemble through the same
  :func:`aggregate_ensemble`, so a rebuilt consensus and a
  freshly-trained one are computed by identical code.
- :mod:`dynamat.models.calibration.io._metrics` — the scalar metric
  primitives :func:`assess_consensus` shares with the SimplifiedFit
  diagnostics.

Public API
----------
- :data:`ADEQUACY_RHO_R_THRESHOLD`, :data:`ADEQUACY_RATIO_THRESHOLD`
- :func:`aggregate_params`
- :func:`param_spread`
- :func:`seed_rho_r_median`, :func:`seed_adequacy_ratio_median`
- :func:`adequacy_concordance`
- :func:`surface_uncertainty_grid`
- :func:`select_aggregation_indices`
- :func:`majority_flags`
- :func:`assess_consensus`
- :func:`aggregate_ensemble`
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

# Historical rho_r cutoff, kept ONLY as an ungated diagnostic label in
# ``adequacy_concordance.csv`` (and for existing importers).  At the
# 25k-points-per-test sampling density the lag-1 autocorrelation of
# residuals between two smooth curves is ~1 by construction, so this
# threshold can never fire and carries no discriminating power — the
# SS316 ensemble campaign (2026-08-05) measured rho_r ≥ 0.9995 on
# every seed of every run.  The concordance gate now uses
# :data:`ADEQUACY_RATIO_THRESHOLD` instead.
ADEQUACY_RHO_R_THRESHOLD: float = 0.3

# Concordance threshold for "adequate" model-form error.  A seed is
# adequate when its median per-test ``adequacy_ratio`` — the
# constitutive-form deviation from the NN surface relative to the
# NN-vs-data error, ``RMSE_r / RMSE`` — is below 1.0, i.e. the
# constitutive form loses less accuracy against the NN than the NN
# already loses against the data.  Unlike the rho_r gate this ratio
# is sampling-density-independent and actually varies across runs
# (0.09–0.28 over the SS316 campaign).
ADEQUACY_RATIO_THRESHOLD: float = 1.0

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

    Ungated diagnostic only — see :data:`ADEQUACY_RHO_R_THRESHOLD`
    for why rho_r no longer drives the concordance count.  Returns
    ``0.0`` when the assessment carries no per-test rows or no
    ``rho_r`` values.
    """
    per_test = (assessment or {}).get("per_test", []) or []
    values = [t["rho_r"] for t in per_test if t.get("rho_r") is not None]
    if not values:
        return 0.0
    return float(np.median(np.abs(values)))


def seed_adequacy_ratio_median(assessment: dict[str, Any] | None) -> float:
    """Median per-test ``adequacy_ratio`` of one seed's assessment.

    Returns ``0.0`` (i.e. adequate) when the assessment carries no
    per-test rows or no ``adequacy_ratio`` values — a partial-data
    seed must not suppress concordance, and the CSV writer needs the
    same number the concordance count is derived from.
    """
    per_test = (assessment or {}).get("per_test", []) or []
    values = [
        t["adequacy_ratio"] for t in per_test
        if t.get("adequacy_ratio") is not None
    ]
    if not values:
        return 0.0
    return float(np.median(values))


def adequacy_concordance(
    assessments: Sequence[dict[str, Any] | None],
) -> float:
    """Fraction of seeds whose median per-test ``adequacy_ratio`` is adequate.

    A seed counts as adequate when
    :func:`seed_adequacy_ratio_median` is below
    :data:`ADEQUACY_RATIO_THRESHOLD` — the constitutive form deviates
    from the NN surface by less than the NN already deviates from the
    data.  (The gate was rho_r-based until 2026-08-05; see
    :data:`ADEQUACY_RHO_R_THRESHOLD` for why that criterion is
    structurally unattainable at SHPB sampling density.)

    Parameters
    ----------
    assessments : Sequence[dict or None]
        One :class:`AssessmentResult` per seed.

    Returns
    -------
    float
        ``n_adequate / n_seeds`` against
        :data:`ADEQUACY_RATIO_THRESHOLD`; ``0.0`` for an empty
        sequence.
    """
    if not assessments:
        return 0.0
    n_adequate = sum(
        1 for a in assessments
        if seed_adequacy_ratio_median(a) < ADEQUACY_RATIO_THRESHOLD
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


# Minimum number of latched seeds for stage-filtered aggregation.
# Below this the consensus falls back to every seed — a median over
# 1-2 points is statistically meaningless (mirrors EnsembleRunner.run's
# 3-seed floor for the ensemble as a whole).
_MIN_AGGREGATED_SEEDS: int = 3

# Flag severity for majority-vote tie-breaking: ties resolve to the
# MOST pessimistic flag among the tied candidates.
_FLAG_SEVERITY: dict[str, int] = {
    "identified": 0,
    "fixed": 1,
    "prior_dominated": 2,
    "unidentifiable": 3,
    "unknown": 4,
}

#: Consensus-assessment summary key → DQV metric URI.  Same six the
#: SimplifiedFit card emits — both describe a constitutive parameter
#: vector evaluated against experimental data.
CONSENSUS_DQV_METRIC_URIS: tuple[tuple[str, str], ...] = (
    ("RMSE_median",          "dyn:RMSEMetric"),
    ("NRMSE_median",         "dyn:NRMSEMetric"),
    ("CCC_median",           "dyn:CCCMetric"),
    ("mean_bias_median",     "dyn:MeanBiasMetric"),
    ("max_abs_error_median", "dyn:MaxAbsErrorMetric"),
    ("rho_e_median",         "dyn:ResidualAutocorrDataMetric"),
)


def select_aggregation_indices(
    stages: Sequence[str],
    requested_stage: str,
) -> tuple[list[int], list[int]]:
    """Split seed indices into (aggregated, excluded) by snapshot stage.

    A seed whose requested stage never latched falls back to
    ``final`` during re-derivation; its head is documented to drift
    off the starved-delta consensus (see the runner module docstring),
    so mixing it into the median/IQR inflates the spread with a
    non-comparable point.  Seeds matching ``requested_stage`` are
    aggregated; fallback seeds are excluded — *from the consensus
    statistics only*.  Their per-seed artefacts are untouched and the
    exclusion is recorded on the card / JSON.

    Falls back to aggregating every seed when fewer than
    :data:`_MIN_AGGREGATED_SEEDS` latched (including the none-latched
    case, where all seeds describe the same fallback stage and are at
    least mutually comparable).

    Parameters
    ----------
    stages : Sequence[str]
        Effective snapshot stage per seed, positionally aligned with
        the ensemble's seed list.
    requested_stage : str
        The stage the ensemble asked every seed for.

    Returns
    -------
    tuple[list[int], list[int]]
        ``(aggregated, excluded)`` index lists into ``stages``.
        ``excluded`` is empty whenever the fallback path engages.
    """
    matching = [i for i, s in enumerate(stages) if s == requested_stage]
    if len(matching) < _MIN_AGGREGATED_SEEDS:
        return list(range(len(stages))), []
    excluded = [i for i in range(len(stages)) if i not in set(matching)]
    return matching, excluded


def majority_flags(
    flag_dicts: Sequence[dict[str, str] | None],
) -> dict[str, str]:
    """Per-parameter majority vote over per-seed identifiability flags.

    The correlation-based flag is a property of the model + data, so
    seeds mostly agree; the vote absorbs the occasional seed that
    lands in a differently-conditioned basin.  Ties resolve to the
    most pessimistic tied flag (severity: identified < fixed <
    prior_dominated < unidentifiable) so a 50/50 split never
    upgrades a parameter.

    Parameters
    ----------
    flag_dicts : Sequence[dict or None]
        One ``identifiability_flags`` dict per aggregated seed.

    Returns
    -------
    dict[str, str]
        Parameter name → majority flag.  Empty when no seed carries
        flags.
    """
    from collections import Counter

    per_param: dict[str, list[str]] = {}
    for flags in flag_dicts:
        for name, flag in (flags or {}).items():
            per_param.setdefault(name, []).append(flag)

    result: dict[str, str] = {}
    for name, votes in per_param.items():
        counts = Counter(votes)
        top = max(counts.values())
        tied = [f for f, c in counts.items() if c == top]
        result[name] = max(
            tied, key=lambda f: _FLAG_SEVERITY.get(f, len(_FLAG_SEVERITY)),
        )
    return result


def assess_consensus(
    params: dict[str, float],
    dataset: Any,
    model: Any = None,
    ctx: Any = None,
) -> dict[str, Any]:
    """Assess a consensus parameter vector against the experimental data.

    The component-wise median mixes parameters from different seeds,
    so it is *not* a jointly-fitted point — on a curved ridge it can
    fit worse than any member.  This evaluates the constitutive model
    directly (``model.stress_np``; no NN involved) so the ensemble
    card carries honest fit metrics for the exact vector it reports.

    Metric semantics match the SimplifiedFit card (constitutive
    σ(θ) vs experimental stress over each test's assessment window),
    NOT the per-seed cards (whose RMSE/CCC describe the NN surface).

    Parameters
    ----------
    params : dict[str, float]
        Consensus parameter values keyed by the model's parameter
        names.
    dataset : CalibrationDataset
        Supplies ``tests`` (with ``assessment_mask``) and the
        resolved ``model`` fallback.
    model : ConstitutiveModel or None, default None
        Resolved constitutive model; falls back to ``dataset.model``,
        then Johnson-Cook.
    ctx : ModelContext or None, default None
        Evaluation context.  When ``None`` it is derived from the
        dataset via
        :func:`~dynamat.models.constitutive.context_from_dataset`,
        which carries ``T_room`` / ``T_melt`` as well as ``edot_ref``
        — so a Zerilli-Armstrong consensus resolves its absolute
        temperature instead of raising.  The old fallback built
        ``ModelContext(edot_ref=...)`` only, which JC tolerates and ZA
        rejects: every ZA ensemble failed here *after* all seeds had
        trained.

    Returns
    -------
    dict[str, Any]
        ``{"per_test": [...], "summary": {...}, "dqv_metrics": [...]}``
        — per-test rows with the six fit-quality metrics, their
        median/IQR aggregate, and the DQV re-shape keyed by
        :data:`CONSENSUS_DQV_METRIC_URIS`.
    """
    from dynamat.models.constitutive import JOHNSON_COOK, context_from_dataset

    from ...io._metrics import (
        autocorrelation_lag1,
        concordance_correlation,
        max_abs_error,
        mean_bias,
        nrmse,
        rmse,
    )

    model = model or getattr(dataset, "model", None) or JOHNSON_COOK
    if ctx is None:
        ctx = context_from_dataset(dataset)

    per_test: list[dict[str, Any]] = []
    for test in dataset.tests:
        sigma_model = model.stress_np(
            params, test.strain, test.strain_rate, test.T_star, ctx,
        )
        mask = test.assessment_mask
        obs = test.stress[mask]
        pred = sigma_model[mask]
        e = pred - obs
        per_test.append({
            "test_id": test.test_id,
            "specimen_id": test.specimen_id,
            "n_points": int(np.sum(mask)),
            "strain_rate_mean": float(np.mean(np.abs(test.strain_rate[mask]))),
            "RMSE": rmse(pred, obs),
            "NRMSE": nrmse(pred, obs),
            "CCC": concordance_correlation(pred, obs),
            "mean_bias": mean_bias(pred, obs),
            "max_abs_error": max_abs_error(pred, obs),
            "rho_e": autocorrelation_lag1(e),
        })

    numeric_keys = (
        "RMSE", "NRMSE", "CCC", "mean_bias", "max_abs_error", "rho_e",
    )
    summary: dict[str, Any] = {"n_tests": len(per_test)}
    for key in numeric_keys:
        values = np.array([t[key] for t in per_test], dtype=float)
        if values.size:
            summary[f"{key}_median"] = float(np.median(values))
            summary[f"{key}_iqr"] = float(
                np.percentile(values, 75) - np.percentile(values, 25)
            )
        else:
            summary[f"{key}_median"] = None
            summary[f"{key}_iqr"] = None

    dqv_metrics = [
        {"metric_uri": uri, "value": summary[key]}
        for key, uri in CONSENSUS_DQV_METRIC_URIS
        if summary.get(key) is not None
    ]
    return {
        "per_test": per_test,
        "summary": summary,
        "dqv_metrics": dqv_metrics,
    }


def aggregate_ensemble(
    *,
    per_seed_params: Sequence[dict[str, float]],
    per_seed_assessments: Sequence[dict[str, Any] | None],
    per_seed_networks: Sequence[Any],
    per_seed_flag_dicts: Sequence[dict[str, str] | None],
    per_seed_flag_m: Sequence[str | None],
    per_seed_stages: Sequence[str],
    requested_stage: str,
    dataset: Any,
    device: str = "cpu",
    model: Any = None,
    ctx: Any = None,
) -> dict[str, Any]:
    """Compute every ensemble-level consensus quantity in one pass.

    Single audit point shared by the fresh-run path
    (:meth:`EnsembleRunner._aggregate`) and the snapshot rebuild
    (:func:`..snapshot.aggregate_snapshot_consensus`) — the two must
    produce identical numbers from identical inputs or a rebuilt card
    diverges from the freshly-trained one.

    Applies :func:`select_aggregation_indices` first: every statistic
    (median, IQR, spread, concordance, surface grid, flags) is
    computed over the stage-matched seed subset; excluded fallback
    seeds are reported, not silently dropped.

    Parameters
    ----------
    per_seed_params, per_seed_assessments, per_seed_networks,
    per_seed_flag_dicts, per_seed_flag_m, per_seed_stages : Sequence
        Positionally-aligned per-seed inputs (one entry per seed, in
        ensemble order).
    requested_stage : str
        The snapshot stage the ensemble asked for.
    dataset : CalibrationDataset
        Shared dataset (drives the surface grid envelope and the
        consensus re-assessment).
    device, model, ctx
        Forwarded to :func:`surface_uncertainty_grid` /
        :func:`assess_consensus`.

    Returns
    -------
    dict[str, Any]
        Keys: ``consensus_params``, ``param_iqr``,
        ``median_seed_index`` (an index into the FULL seed list, not
        the subset), ``param_spread``, ``adequacy_concordance``,
        ``surface_uncertainty``, ``surface_grid_data``,
        ``aggregated_indices``, ``excluded_indices``,
        ``consensus_assessment``, ``consensus_flags``,
        ``consensus_flag_m``.
    """
    agg_idx, excl_idx = select_aggregation_indices(
        per_seed_stages, requested_stage,
    )

    sub_params = [per_seed_params[i] for i in agg_idx]
    consensus_params, param_iqr, sub_median_idx = aggregate_params(sub_params)
    median_seed_index = agg_idx[sub_median_idx]

    spread = param_spread(sub_params)
    concordance = adequacy_concordance(
        [per_seed_assessments[i] for i in agg_idx]
    )
    surface_uncertainty, surface_grid_data = surface_uncertainty_grid(
        [per_seed_networks[i] for i in agg_idx], dataset, device=device,
    )

    consensus_flags = majority_flags(
        [per_seed_flag_dicts[i] for i in agg_idx]
    )
    flag_m_votes = [
        {"m": per_seed_flag_m[i]} for i in agg_idx
        if per_seed_flag_m[i]
    ]
    consensus_flag_m = majority_flags(flag_m_votes).get("m", "unknown")

    consensus_assessment = assess_consensus(
        consensus_params, dataset, model=model, ctx=ctx,
    )

    return {
        "consensus_params": consensus_params,
        "param_iqr": param_iqr,
        "median_seed_index": median_seed_index,
        "param_spread": spread,
        "adequacy_concordance": concordance,
        "surface_uncertainty": surface_uncertainty,
        "surface_grid_data": surface_grid_data,
        "aggregated_indices": agg_idx,
        "excluded_indices": excl_idx,
        "consensus_assessment": consensus_assessment,
        "consensus_flags": consensus_flags,
        "consensus_flag_m": consensus_flag_m,
    }
