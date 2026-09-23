"""Member generation for a SimplifiedFit ensemble — the two modes.

Role
----
A scipy least-squares fit is deterministic: ``x0`` is the midpoint of
the bounds corridor and there is no RNG anywhere in the objective, so
running it N times returns the same answer N times.  "Ensemble" therefore
cannot mean the PINN's seed sweep here — it has to mean *perturb
something specific and refit*, and what gets perturbed determines what
the spread is evidence of.

Two modes, answering different questions:

**Bootstrap** (:func:`bootstrap_indices`) resamples whole *tests* with
replacement.  The spread across members estimates how much the
calibration would move on a different draw of specimens from the same
population, which is the sampling distribution the reported standard
error is supposed to describe.  This is the SE of record — see the
module Notes for why the analytic Jacobian SE is not adequate for this
data.

**Multi-start** (:func:`multistart_points`) keeps the data fixed and
varies the optimiser's starting point across the bounds box.  The
spread is evidence about the *objective surface*, not about sampling:
members that disagree mean the problem has multiple local minima and
the reported parameters depend on where the search began.  Near-zero
spread is the expected and desired outcome — it is a uniqueness
certificate, not an uncertainty band, and must never be reported as one.

Notes
-----
**Cluster, not point, resampling.**  Bootstrap members resample tests,
never individual (strain, stress) samples.  Points within one SHPB test
are strongly autocorrelated — a single loading curve is a smooth
trajectory, not N independent observations — so resampling points would
treat one test's ~10,000 samples as 10,000 independent draws and shrink
the interval by roughly the square root of that.  The test is the
independent experimental unit; the cluster bootstrap is the estimator
that respects it.

**Why bootstrap rather than the analytic SE.**  ``Cov = s²(JᵀJ)⁻¹``
assumes independent, identically distributed, homoscedastic residuals
at an interior optimum.  The SHPB calibration data violates all three:
residuals are correlated within a test, their scale varies with strain
rate, and on the SS316 campaign two of five JC parameters (``A`` at its
lower bound, ``m`` at its upper) sit exactly *on* the corridor edge,
where the asymptotic normal theory does not hold at all — a symmetric
interval there runs into infeasible parameter space.  The cluster
bootstrap needs none of those assumptions; a parameter pinned at a
bound simply shows a resample distribution piled up against it, which
is an honest description rather than a broken one.

Ontology Terms
--------------
None emitted here.  The mode reaches the TTL as ``dyn:hasEnsembleMode``
and the requested member count as ``dyn:hasResampleCount``, both on the
activity's ``dyn:SimplifiedFitHyperparameterConfig``; the converged
member count is written to the training-card JSON only
(``ensemble.n_converged``), never as ``dyn:hasEnsembleSize``.  See
:mod:`.runner` for the full list.

Related Modules
---------------
- :mod:`.runner` — drives these generators and refits per member.
- :mod:`._aggregation` — turns the member parameter sets into a point
  estimate, standard errors and intervals.
- :mod:`dynamat.models.calibration.fit.core.fit` — the per-member fit.

Public API
----------
- :func:`bootstrap_indices`
- :func:`multistart_points`
- :func:`resample_dataset`
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dynamat.models.constitutive import ConstitutiveModel, ParameterBounds

logger = logging.getLogger(__name__)

#: Ensemble modes.  ``bootstrap`` resamples tests (uncertainty);
#: ``multistart`` varies the optimiser start (uniqueness).
MODE_BOOTSTRAP: str = "bootstrap"
MODE_MULTISTART: str = "multistart"
ENSEMBLE_MODES: tuple[str, ...] = (MODE_BOOTSTRAP, MODE_MULTISTART)

#: Below this many tests a cluster bootstrap is not meaningful — the
#: resample distribution is dominated by which of a handful of tests
#: got drawn.  The runner warns rather than refusing, because a small
#: campaign is still worth a spread estimate as long as its weakness is
#: on the record.
MIN_BOOTSTRAP_TESTS: int = 8


def bootstrap_indices(
    n_tests: int,
    n_members: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Draw cluster-bootstrap test indices, one array per member.

    Parameters
    ----------
    n_tests : int
        Number of tests in the source dataset.
    n_members : int
        Ensemble size.
    rng : numpy.random.Generator
        Seeded generator; the runner owns the seed so a run reproduces.

    Returns
    -------
    list[numpy.ndarray]
        ``n_members`` integer arrays, each of length ``n_tests``, drawn
        with replacement from ``range(n_tests)``.

    Raises
    ------
    ValueError
        If ``n_tests`` or ``n_members`` is not positive.

    Notes
    -----
    Each member draws ``n_tests`` tests *with replacement*, so a member
    typically contains duplicates and omits roughly ``1/e ≈ 37 %`` of
    the tests.  That is the standard nonparametric bootstrap, not a
    defect: the omitted fraction is what makes the spread an estimate
    of sampling variability.
    """
    if n_tests <= 0:
        raise ValueError(f"n_tests must be positive, got {n_tests}")
    if n_members <= 0:
        raise ValueError(f"n_members must be positive, got {n_members}")
    if n_tests < MIN_BOOTSTRAP_TESTS:
        logger.warning(
            "Cluster bootstrap over only %d tests (recommended minimum "
            "%d): the resample distribution will be dominated by which "
            "few tests each member happened to draw, so the standard "
            "errors are optimistic.  Reported anyway; treat as "
            "indicative.",
            n_tests, MIN_BOOTSTRAP_TESTS,
        )
    return [
        rng.integers(0, n_tests, size=n_tests, dtype=np.intp)
        for _ in range(n_members)
    ]


def multistart_points(
    bounds: "ParameterBounds",
    param_names: tuple[str, ...],
    n_members: int,
    rng: np.random.Generator,
    fixed_params: dict[str, float] | None = None,
) -> list[np.ndarray]:
    """Draw random starting points inside the bounds box.

    Parameters
    ----------
    bounds : ParameterBounds
        Dict-backed corridor; ``bounds[name]`` is ``(lower, upper)``.
    param_names : tuple[str, ...]
        The active model's canonical parameter order.
    n_members : int
        Ensemble size.
    rng : numpy.random.Generator
        Seeded generator.
    fixed_params : dict[str, float] or None, default None
        Parameters pinned rather than fitted.  Excluded from the
        returned vectors, since they are not part of the optimised
        problem — a start point must line up with the free subset the
        fit actually searches over.

    Returns
    -------
    list[numpy.ndarray]
        ``n_members`` vectors, each of length ``len(free names)``, drawn
        uniformly within each free parameter's corridor.

    Notes
    -----
    Uniform sampling in the raw parameter box, deliberately, not in a
    log or normalised coordinate: the corridor *is* the physically
    admissible region declared by the bounds card, and a start is only
    meant to be an arbitrary admissible point.
    """
    if n_members <= 0:
        raise ValueError(f"n_members must be positive, got {n_members}")
    fixed = fixed_params or {}
    free = [name for name in param_names if name not in fixed]
    if not free:
        raise ValueError(
            "every parameter is fixed — a multi-start ensemble has "
            "nothing to vary."
        )
    lower = np.array([bounds[name][0] for name in free], dtype=float)
    upper = np.array([bounds[name][1] for name in free], dtype=float)
    return [
        lower + (upper - lower) * rng.random(len(free))
        for _ in range(n_members)
    ]


def resample_dataset(dataset: Any, indices: np.ndarray) -> Any:
    """Return a shallow view of ``dataset`` holding the selected tests.

    Parameters
    ----------
    dataset : CalibrationDataset
        Source dataset.  Not mutated.
    indices : numpy.ndarray
        Test positions to include; duplicates are expected and are what
        makes this a bootstrap resample rather than a subset.

    Returns
    -------
    CalibrationDataset
        A copy whose ``tests`` is the resampled sequence.  Every other
        attribute (bounds, ``edot_ref``, material metadata, the model)
        is shared with the source by reference — the resample varies
        *which experiments* are in play, nothing else.

    Notes
    -----
    Uses :func:`copy.copy`, not ``deepcopy``: the per-test arrays are
    large and read-only in the fit, so duplicating them per member would
    multiply memory by the ensemble size for no benefit.  The test
    objects themselves are shared, and a member that draws the same test
    twice genuinely holds two references to one object — which is
    correct, since a duplicate draw means that experiment counts twice.
    """
    import copy

    member = copy.copy(dataset)
    member.tests = [dataset.tests[int(i)] for i in indices]
    return member
