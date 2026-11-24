"""Unbounded reference fit + corridor proposal for bounds derivation.

Role
----
The numerical half of the bounds derivation tool: a free (box-less)
Levenberg-Marquardt fit of a constitutive model to a
:class:`CalibrationDataset`, and the corridor-proposal rule that turns
its ``theta +/- sigma`` into a bounds-card draft.  This is the same
analysis the ``SS316_JCBounds`` card's comment records as its own
provenance ("informed by an unbounded reference fit"), promoted from an
ad-hoc script to a first-class engine.

The fitted parameters are corridor-authoring **evidence**, never a
calibration deliverable — no parameter card, no FEA export.

Ontology Terms
--------------
- :class:`dyn:BoundsDerivationActivity` / ``dyn:UnboundedFit`` — what a
  run of this engine becomes on disk (via :mod:`.writer`).
- ``dyn:hasProposalSigmaMultiplier`` — the ``k`` recorded on the
  activity so a card's corridor widths are auditable.
- ``dyn:hasCorridorProvenanceFlag`` — ``carried_over`` marks the
  parameters this engine did NOT derive (see ``carry_over`` below).

Related Modules
---------------
- :mod:`..fit.core.fit` — the bounded sibling; the residual construction
  here mirrors its ``sqrt(w_point * w_test)`` weighting exactly so the
  two fits disagree only in the box, never in the objective.
- :mod:`.writer` — serialises the result + operator-edited corridors
  into the derivation folder.

Public API
----------
- :class:`UnboundedFitResult`
- :func:`run_unbounded_fit`
- :func:`propose_corridors`
"""

from __future__ import annotations

import logging
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares

from dynamat.models.constitutive import (
    JOHNSON_COOK, ConstitutiveModel, context_from_dataset,
)

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)

#: Default corridor half-width in sigma units (center +/- k*sigma).
_DEFAULT_SIGMA_MULTIPLIER = 2.0

#: Hard physical floor applied to every proposed lower edge.  All JC/ZA
#: parameters are non-negative; C's floor at exactly 0 admits a
#: rate-insensitive material.
_PHYSICAL_FLOOR = 0.0


@dataclass
class UnboundedFitResult:
    """Outcome of one free reference fit.

    Attributes
    ----------
    params : dict[str, float]
        Fitted values, every ``model.param_names`` entry present
        (fixed ones at their held value).
    sigma : dict[str, float]
        Per-parameter standard error from the Jacobian estimate
        ``s^2 (J^T J)^-1`` over the free subset; ``0.0`` for fixed
        parameters.  This is the *conditional* (per-point iid) estimate —
        honest for corridor proposal, optimistic as a marginal
        uncertainty; the card records it as authoring evidence only.
    rms_residual : float
        Weighted RMS residual (MPa) over effective points.
    n_tests, n_effective : int
        Campaign size and in-window observation count.
    fixed_params : dict[str, float]
        Parameters held during the fit (candidates for ``carried_over``
        corridors downstream).
    model_key : str
        Resolved model registry key (e.g. ``"johnson_cook"``).
    """

    params: dict = field(default_factory=dict)
    sigma: dict = field(default_factory=dict)
    rms_residual: float = 0.0
    n_tests: int = 0
    n_effective: int = 0
    fixed_params: dict = field(default_factory=dict)
    model_key: str = ""


def run_unbounded_fit(
    dataset: "CalibrationDataset",
    model: ConstitutiveModel = JOHNSON_COOK,
    fixed_params: Mapping[str, float] | None = None,
    x0: Mapping[str, float] | None = None,
) -> UnboundedFitResult:
    """Free LM fit of ``model`` to ``dataset`` — no box, no sigmoid.

    Residual construction mirrors :func:`..fit.core.fit.fit_parameters`
    exactly (``sqrt(w_point * w_test)`` weighting over concatenated
    tests) so this fit and the bounded one share their objective.  The
    optimiser is Levenberg-Marquardt, which supports no bounds — that is
    the point: where the parameters *want* to go is the evidence a
    corridor is authored from.

    Parameters
    ----------
    dataset : CalibrationDataset
        Loader output; must carry ``tests``, ``edot_ref``, and for ZA
        the thermal context fields.
    model : ConstitutiveModel, optional
        Model to fit; default Johnson-Cook.
    fixed_params : mapping, optional
        ``{name: value}`` held out of the fit (e.g. ``{"m": 1.0}`` —
        m is unidentifiable from adiabatic SHPB data).  Fixed
        parameters report ``sigma = 0`` and are the natural
        ``carried_over`` corridor candidates downstream.
    x0 : mapping, optional
        Starting values per free parameter.  Defaults to a
        unit-magnitude heuristic start (A=500, B=1000, n=0.5, C=0.05
        pattern generalised: 1.0 per parameter, overridden by any
        entry given).  LM is not start-sensitive on these smooth
        residuals in practice; the option exists for pathological
        campaigns.

    Returns
    -------
    UnboundedFitResult

    Raises
    ------
    ValueError
        If the dataset has no tests, or ``fixed_params`` names an
        unknown parameter or fixes everything.
    """
    if not dataset.tests:
        raise ValueError("run_unbounded_fit: dataset has no tests")

    param_names = list(model.param_names)
    fixed = dict(fixed_params or {})
    for name in fixed:
        if name not in param_names:
            raise ValueError(
                f"fixed_params names {name!r}, not a {model.key} parameter "
                f"({', '.join(param_names)})"
            )
    free_names = [n for n in param_names if n not in fixed]
    if not free_names:
        raise ValueError("fixed_params fixes every parameter — nothing to fit")

    ctx = context_from_dataset(dataset)

    eps = np.concatenate([t.strain for t in dataset.tests])
    edot = np.concatenate([t.strain_rate for t in dataset.tests])
    tstar = np.concatenate([t.T_star for t in dataset.tests])
    stress = np.concatenate([t.stress for t in dataset.tests])
    w_point = np.concatenate([t.w_point for t in dataset.tests])
    w_test = np.concatenate([
        np.full(len(t.stress), t.w_test) for t in dataset.tests
    ])
    weight = np.sqrt(w_point) * np.sqrt(w_test)

    # Evaluate only the points the objective can see.  A zero-weight
    # point's residual is identically 0 — it adds nothing to the cost,
    # the Jacobian, or the dof — yet LM's finite-difference Jacobian paid
    # a full model evaluation for it (n_free + 1) times per iteration.
    # Off-window rows are most of each record (82% on the 27-test
    # Al7075-T6 campaign), so dropping them is the PINN trainer's same
    # exact cut (see pinn.core.training) and leaves the fit unchanged.
    keep = weight > 0.0
    eps, edot, tstar, stress, weight = (
        eps[keep], edot[keep], tstar[keep], stress[keep], weight[keep],
    )
    n_effective = int(weight.size)

    # Heuristic start: JC-magnitude defaults where the name matches,
    # else 1.0.  Only the free subset enters the optimiser.
    _START = {"A": 500.0, "B": 1000.0, "n": 0.5, "C": 0.05, "m": 1.0,
              "C1": 500.0, "C2": 1000.0, "C3": 1e-3, "C4": 1e-4,
              "C5": 100.0, "C6": 500.0}
    start = {n: _START.get(n, 1.0) for n in free_names}
    if x0:
        start.update({k: float(v) for k, v in x0.items() if k in start})
    x0_vec = np.array([start[n] for n in free_names])

    def residual(free_vec: np.ndarray) -> np.ndarray:
        """Weighted stress residual for the free-parameter vector."""
        theta = dict(zip(free_names, free_vec))
        theta.update(fixed)
        return (model.stress_np(theta, eps, edot, tstar, ctx) - stress) * weight

    out = least_squares(residual, x0=x0_vec, method="lm")

    n_free = len(free_names)
    dof = max(n_effective - n_free, 1)
    s2 = 2.0 * out.cost / dof
    try:
        cov = s2 * np.linalg.inv(out.jac.T @ out.jac)
        se_free = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        logger.warning(
            "Unbounded fit: singular J^T J — standard errors unavailable "
            "(a parameter is unidentifiable on this dataset)"
        )
        se_free = np.full(n_free, float("nan"))

    params = dict(zip(free_names, (float(v) for v in out.x)))
    params.update({k: float(v) for k, v in fixed.items()})
    sigma = dict(zip(free_names, (float(v) for v in se_free)))
    sigma.update({k: 0.0 for k in fixed})

    rms = float(math.sqrt(2.0 * out.cost / max(n_effective, 1)))
    logger.info(
        "Unbounded %s fit: %s  (rms %.2f MPa, %d tests, %d points)",
        model.key,
        "  ".join(f"{n}={params[n]:.5g}+/-{sigma[n]:.3g}"
                  for n in param_names),
        rms, len(dataset.tests), n_effective,
    )
    return UnboundedFitResult(
        params={n: params[n] for n in param_names},
        sigma={n: sigma[n] for n in param_names},
        rms_residual=rms,
        n_tests=len(dataset.tests),
        n_effective=n_effective,
        fixed_params=fixed,
        model_key=model.key,
    )


def _default_workers() -> int:
    """Bootstrap process count: the CPUs this process may use, capped.

    Capped at 8 — past that the per-worker spawn import (the GUI's entry
    module re-imports under ``spawn``) outweighs the remaining refits on
    the 50-replicate default, and the desktop stays responsive.
    """
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        n = os.cpu_count() or 1
    return max(1, min(n, 8))


#: Per-process bootstrap context, set once by :func:`_boot_init` so the
#: tests are pickled to each worker once, not once per replicate.
_BOOT_STATE: dict = {}


def _boot_init(tests, ctx_attrs, model, fixed) -> None:
    """Pool initializer: stash the windowed tests + fit configuration."""
    _BOOT_STATE.update(tests=tests, ctx_attrs=ctx_attrs, model=model,
                       fixed=fixed)


def _boot_fit(pick) -> tuple:
    """One bootstrap replicate: refit on the resampled tests.

    Returns ``(params_list, None)`` or ``(None, error_message)`` —
    failures come back as values so one bad replicate is logged and
    dropped (in the parent) rather than tearing down the pool.
    """
    st = _BOOT_STATE
    ds = SimpleNamespace(tests=[st["tests"][j] for j in pick],
                         **st["ctx_attrs"])
    try:
        r = run_unbounded_fit(ds, model=st["model"],
                              fixed_params=st["fixed"] or None)
    except Exception as exc:  # noqa: BLE001 — reported per replicate
        return None, str(exc)
    return [r.params[k] for k in st["model"].param_names], None


def cluster_bootstrap_sigma(
    dataset: "CalibrationDataset",
    model: ConstitutiveModel = JOHNSON_COOK,
    fixed_params: Mapping[str, float] | None = None,
    n_replicates: int = 200,
    seed: int = 0,
    progress_cb: Callable[[int, int], None] | None = None,
    n_workers: int | None = None,
) -> dict:
    """Per-parameter corridor sigma via cluster (whole-test) bootstrap.

    The Jacobian estimate in :func:`run_unbounded_fit` treats every one
    of ~250k points as independent; on SHPB data they are anything but,
    and the resulting sigmas propose corridors a fraction of an MPa wide
    — degenerate as bounds (measured on the 22-test SS316 campaign:
    A +/- 0.43 analytic vs +/- 58 on the card's own authored fit).
    Resampling whole tests with replacement and refitting captures the
    test-to-test scatter that actually limits the parameters, mirroring
    the SimplifiedFit bootstrap estimator's rationale.

    Parameters
    ----------
    dataset, model, fixed_params
        As for :func:`run_unbounded_fit`; each replicate refits the
        same objective on a resampled campaign.
    n_replicates : int, optional
        Replicate count; 200 is the conventional floor for stable
        percentile tails.  Each replicate is a seconds-scale LM fit.
    seed : int, optional
        Seed for the resample draw, so a proposed corridor reproduces.
    progress_cb : callable, optional
        ``progress_cb(i, n_replicates)`` invoked before replicate ``i``
        (0-based) — lets a GUI worker mirror the seconds-per-replicate
        pace to a status line.  With parallel workers ``i`` counts
        replicates *completed* so far, so it rises monotonically but not
        in replicate order.  Exceptions from the callback propagate.
    n_workers : int, optional
        Refit processes.  ``None`` (default) picks
        :func:`_default_workers`; ``1`` runs serially in-process.  The
        result does not depend on it: the resamples are drawn up front
        from ``seed`` and each replicate's fit is deterministic.

    Returns
    -------
    dict[str, float]
        Replicate standard deviation per parameter (0.0 for fixed).
        Replicates that fail to fit are dropped with a warning.
    """
    rng = np.random.default_rng(seed)
    tests = list(dataset.tests)
    n = len(tests)
    if n < 3:
        raise ValueError(
            f"cluster bootstrap needs >= 3 tests, got {n} — the resample "
            "space is degenerate below that"
        )
    # Draw every resample up front, in replicate order, so the picks —
    # and hence sigma — are identical however the refits are scheduled.
    picks = [rng.integers(0, n, size=n) for _ in range(n_replicates)]

    # Ship each test's window only (zero-weight rows are inert, see
    # run_unbounded_fit) plus the context fields the fit reads, as plain
    # namespaces: cheap to pickle, and context_from_dataset reads them
    # defensively.
    window_tests = []
    for t in tests:
        keep = (np.sqrt(t.w_point) * np.sqrt(t.w_test)) > 0.0
        window_tests.append(SimpleNamespace(
            strain=t.strain[keep], strain_rate=t.strain_rate[keep],
            T_star=t.T_star[keep], stress=t.stress[keep],
            w_point=t.w_point[keep], w_test=t.w_test,
        ))
    ctx_attrs = {k: getattr(dataset, k, None)
                 for k in ("edot_ref", "T_room", "melting_point")}
    state = (window_tests, ctx_attrs, model, dict(fixed_params or {}))

    workers = n_workers if n_workers is not None else _default_workers()
    workers = max(1, min(int(workers), n_replicates))

    results: list = [None] * n_replicates
    if progress_cb is not None:
        progress_cb(0, n_replicates)
    if workers == 1:
        _boot_init(*state)
        for i, pick in enumerate(picks):
            if i and progress_cb is not None:
                progress_cb(i, n_replicates)
            results[i] = _boot_fit(pick)
    else:
        # Processes, not threads: LM's residual callback holds the GIL,
        # so a thread pool plateaus near 1.7x.  spawn (not fork) because
        # this runs under a Qt event loop on a worker QThread, and a
        # forked child would inherit that half-held state.
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=ctx,
            initializer=_boot_init, initargs=state,
        ) as ex:
            futs = {ex.submit(_boot_fit, pick): i
                    for i, pick in enumerate(picks)}
            try:
                for done, fut in enumerate(as_completed(futs), start=1):
                    results[futs[fut]] = fut.result()
                    if progress_cb is not None and done < n_replicates:
                        progress_cb(done, n_replicates)
            except BaseException:
                ex.shutdown(wait=False, cancel_futures=True)
                raise

    replicates: list = []
    for i, (params, err) in enumerate(results):
        if err is not None:
            logger.warning("bootstrap replicate %d failed: %s", i, err)
        else:
            replicates.append(params)
    if len(replicates) < max(10, n_replicates // 4):
        raise ValueError(
            f"only {len(replicates)}/{n_replicates} bootstrap replicates "
            "converged — corridor sigma would be unreliable"
        )
    arr = np.asarray(replicates)
    sig = {name: float(arr[:, j].std(ddof=1))
           for j, name in enumerate(model.param_names)}
    for name in (fixed_params or {}):
        sig[name] = 0.0
    logger.info(
        "Cluster bootstrap (%d/%d replicates): %s",
        len(replicates), n_replicates,
        "  ".join(f"sigma_{k}={v:.4g}" for k, v in sig.items()),
    )
    return sig


def propose_corridors(
    result: UnboundedFitResult,
    k: float = _DEFAULT_SIGMA_MULTIPLIER,
    carry_over: Mapping[str, tuple] | None = None,
    sigma_override: Mapping[str, float] | None = None,
) -> dict:
    """Corridor draft ``{param: (lo, hi)}`` from a fit result.

    The rule: ``center +/- k*sigma``, lower edge clipped to the physical
    floor (0.0 — all JC/ZA parameters are non-negative).  Parameters in
    ``carry_over`` take the given corridor verbatim instead — the
    ``carried_over`` provenance case (fixed-during-fit parameters have
    ``sigma = 0``, which would propose a zero-width corridor, itself the
    signal that the dataset carries no evidence for them).

    A NaN sigma (singular fit) also requires a carry-over entry; raising
    beats silently proposing a NaN corridor.

    Parameters
    ----------
    result : UnboundedFitResult
    k : float, optional
        Sigma multiplier; default 2.0.  Recorded on the activity via
        ``dyn:hasProposalSigmaMultiplier``.
    carry_over : mapping, optional
        ``{param: (lo, hi)}`` corridors taken from a predecessor card.
    sigma_override : mapping, optional
        Per-parameter sigma replacing ``result.sigma`` — in practice the
        :func:`cluster_bootstrap_sigma` output.  The GUI ALWAYS passes
        it: the Jacobian sigma treats every point as independent and
        proposes degenerate sub-MPa corridors on SHPB data (see
        :func:`cluster_bootstrap_sigma`).  The fallback to
        ``result.sigma`` exists for headless quick-look use only.

    Returns
    -------
    dict[str, tuple[float, float]]
        One corridor per ``result.params`` entry.

    Raises
    ------
    ValueError
        If a parameter has zero/NaN sigma and no carry-over corridor.
    """
    carry = dict(carry_over or {})
    sigmas = dict(sigma_override) if sigma_override else dict(result.sigma)
    corridors: dict = {}
    for name, center in result.params.items():
        if name in carry:
            lo, hi = carry[name]
            corridors[name] = (float(lo), float(hi))
            continue
        s = sigmas.get(name, float("nan"))
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(
                f"Parameter {name!r} has no usable sigma ({s}) — the "
                "dataset carries no evidence for a corridor.  Supply a "
                "carry_over entry from the predecessor card instead."
            )
        lo = max(center - k * s, _PHYSICAL_FLOOR)
        hi = center + k * s
        corridors[name] = (float(lo), float(hi))
    return corridors
