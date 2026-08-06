"""Turn fit-ensemble members into a point estimate and an interval.

Role
----
The statistics half of the SimplifiedFit ensemble.  Deliberately *not*
the PINN's :func:`aggregate_params`, because the two ensembles estimate
different things and the correct summary differs accordingly.

The PINN ensemble varies the RNG seed; no member is privileged, so the
consensus is the median across members and the spread is the IQR.

A bootstrap ensemble has a privileged member that is not in the
ensemble at all: the fit on the *original* data.  Standard bootstrap
practice is

- **point estimate** — the original-data fit, never the resample median;
- **standard error** — the standard deviation of the replicates;
- **interval** — the percentile method, ``[2.5, 97.5]`` by default;
- **bias** — ``mean(replicates) − original``, reported rather than
  silently subtracted.

Using the resample median as the point estimate would discard the
original fit and quietly build the bootstrap's own bias into the
published parameters.

Multi-start is different again: every member fits the *same* data from
a different start, so a spread is not uncertainty at all — it is
evidence of multiple local minima.  :func:`summarise_multistart` reports
the best-cost member as the point estimate and characterises agreement,
and deliberately does not produce a standard error.

Ontology Terms
--------------
None emitted here; :mod:`.runner` and the writers own that.  The
standard errors produced by :func:`summarise_bootstrap` are what reach
``qudt:standardUncertainty`` on the parameter card when the mode is
bootstrap.

Related Modules
---------------
- :mod:`.resample` — generates the members these functions summarise.
- :mod:`.runner` — orchestrates and records provenance.
- :mod:`dynamat.models.calibration.fit.assessment.uncertainty` — the
  analytic Jacobian estimate this supersedes for reporting, and which
  is kept alongside for comparison.

Public API
----------
- :class:`BootstrapSummary`
- :class:`MultistartSummary`
- :func:`summarise_bootstrap`
- :func:`summarise_multistart`
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

#: Percentile-method interval endpoints, in percent.  95 % central.
_CI_LOW_PCT: float = 2.5
_CI_HIGH_PCT: float = 97.5

#: A bootstrap SE below this fraction of |value| is reported as-is but
#: flagged: it usually means the parameter is pinned at a bound in
#: nearly every replicate, so the interval is degenerate rather than
#: tight.  Note this catches only the extreme case — the practical
#: detector is the collapsed percentile interval, see
#: :func:`summarise_bootstrap`.
_DEGENERATE_REL_SE: float = 1e-6

#: Multi-start members whose parameters agree to within this relative
#: tolerance are treated as having found the same optimum.
_UNIQUENESS_RTOL: float = 1e-3


@dataclass
class BootstrapSummary:
    """Bootstrap statistics for one ensemble.

    Attributes
    ----------
    point_params : dict[str, float]
        The original-data fit — the published parameter values.  Not
        the resample median (see the module docstring).
    standard_errors : dict[str, float]
        Standard deviation of the replicates, per parameter.  These are
        the values that reach ``qudt:standardUncertainty``.
    ci_lower, ci_upper : dict[str, float]
        Percentile-method interval endpoints.
    bias : dict[str, float]
        ``mean(replicates) − point``, per parameter.  Reported, never
        subtracted: a large bias means the estimator is skewed on this
        data and the percentile interval should be read with care, which
        is information the user needs rather than something to correct
        away silently.
    member_params : list[dict[str, float]]
        Every replicate, retained so the distribution can be plotted and
        so a downstream consumer can recompute a different interval.
    n_members : int
        Number of replicates that converged and were aggregated.
    n_failed : int
        Replicates whose fit did not converge and were dropped.
    degenerate : list[str]
        Parameters whose percentile interval collapsed to a point (or
        whose SE is vanishing) — a parameter resting on a
        bounds-corridor edge in essentially every replicate.  The
        interval is not tight, it is uninformative: the bound is
        determining the value, not the data.  Observed on SS316, where
        ``m`` pins at its upper bound 1.2 with CI ``[1.2, 1.2]``.
    """

    point_params: dict[str, float]
    standard_errors: dict[str, float]
    ci_lower: dict[str, float]
    ci_upper: dict[str, float]
    bias: dict[str, float]
    member_params: list[dict[str, float]]
    n_members: int
    n_failed: int = 0
    degenerate: list[str] = field(default_factory=list)


@dataclass
class MultistartSummary:
    """Multi-start agreement statistics for one ensemble.

    Carries no standard error by design: every member fits identical
    data, so the spread describes the objective surface rather than any
    sampling distribution.  Reporting it as an uncertainty would be a
    category error.

    Attributes
    ----------
    point_params : dict[str, float]
        Parameters of the lowest-cost member — the best optimum found.
    best_cost : float
        That member's cost.
    param_range : dict[str, float]
        ``max − min`` across members, per parameter.  The honest
        description of how much the answer depends on where the search
        started.
    unique_fraction : float
        Fraction of members agreeing with the best member on every
        parameter to within :data:`_UNIQUENESS_RTOL`.  ``1.0`` means
        every start converged to one optimum.
    distinct_optima : int
        Number of distinct optima found, clustering members by the same
        tolerance.
    member_params : list[dict[str, float]]
        Every member.
    member_costs : list[float]
        Final cost per member, index-aligned with ``member_params``.
    n_members : int
        Members that converged and were aggregated.
    n_failed : int
        Members whose fit did not converge.
    """

    point_params: dict[str, float]
    best_cost: float
    param_range: dict[str, float]
    unique_fraction: float
    distinct_optima: int
    member_params: list[dict[str, float]]
    member_costs: list[float]
    n_members: int
    n_failed: int = 0


def summarise_bootstrap(
    point_params: dict[str, float],
    member_params: Sequence[dict[str, float]],
    n_failed: int = 0,
    fixed_params: dict[str, float] | None = None,
) -> BootstrapSummary:
    """Summarise bootstrap replicates against the original-data fit.

    Parameters
    ----------
    point_params : dict[str, float]
        The original-data fit.  Carried through as the point estimate.
    member_params : Sequence[dict[str, float]]
        One dict per converged replicate, each keyed like
        ``point_params``.
    n_failed : int, default 0
        Replicates dropped for non-convergence, recorded for the report.
    fixed_params : dict[str, float] or None, default None
        Parameters pinned rather than fitted.  Their SE is exactly 0 and
        their interval collapses to the pinned value — a pin is a
        choice, not an estimate, so it carries no sampling variability.

    Returns
    -------
    BootstrapSummary

    Raises
    ------
    ValueError
        If ``member_params`` is empty.
    """
    if not member_params:
        raise ValueError(
            "no converged bootstrap replicates to summarise — every "
            "member failed."
        )
    fixed = fixed_params or {}
    names = list(point_params.keys())

    standard_errors: dict[str, float] = {}
    ci_lower: dict[str, float] = {}
    ci_upper: dict[str, float] = {}
    bias: dict[str, float] = {}
    degenerate: list[str] = []

    for name in names:
        if name in fixed:
            value = float(point_params[name])
            standard_errors[name] = 0.0
            ci_lower[name] = value
            ci_upper[name] = value
            bias[name] = 0.0
            continue
        draws = np.array(
            [float(m[name]) for m in member_params if name in m],
            dtype=float,
        )
        if draws.size == 0:
            standard_errors[name] = 0.0
            ci_lower[name] = ci_upper[name] = float(point_params[name])
            bias[name] = 0.0
            continue
        # ddof=1: the replicates are a sample from the bootstrap
        # distribution, so the unbiased estimator is the right one.
        se = float(draws.std(ddof=1)) if draws.size > 1 else 0.0
        standard_errors[name] = se
        ci_lower[name] = float(np.percentile(draws, _CI_LOW_PCT))
        ci_upper[name] = float(np.percentile(draws, _CI_HIGH_PCT))
        bias[name] = float(draws.mean() - point_params[name])

        # Two ways a replicate distribution degenerates, and the second
        # is the one that actually shows up: a parameter resting on a
        # corridor edge stays there in nearly every replicate, so the
        # percentile interval collapses to a point even though the
        # standard deviation is small-but-nonzero (the few replicates
        # that escape the bound still contribute spread).  On the SS316
        # campaign, m sits at its upper bound with CI [1.2, 1.2] and
        # SE 0.0049 — an SE-only test misses it entirely.
        value = abs(float(point_params[name]))
        collapsed_ci = ci_upper[name] == ci_lower[name]
        tiny_se = value > 0 and se / value < _DEGENERATE_REL_SE
        if collapsed_ci or tiny_se:
            degenerate.append(name)

    if degenerate:
        logger.warning(
            "Bootstrap interval is degenerate for %s — these parameters "
            "sit on a bounds-corridor edge in essentially every "
            "replicate, so the interval collapses to a point.  Read "
            "that as 'the bound determines this parameter, not the "
            "data', NOT as a precise estimate.  If the edge is not "
            "physically meant, widen the bounds card.",
            ", ".join(degenerate),
        )

    return BootstrapSummary(
        point_params=dict(point_params),
        standard_errors=standard_errors,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        bias=bias,
        member_params=[dict(m) for m in member_params],
        n_members=len(member_params),
        n_failed=int(n_failed),
        degenerate=degenerate,
    )


def summarise_multistart(
    member_params: Sequence[dict[str, float]],
    member_costs: Sequence[float],
    n_failed: int = 0,
) -> MultistartSummary:
    """Summarise multi-start members: which optimum, and how many.

    Parameters
    ----------
    member_params : Sequence[dict[str, float]]
        One dict per converged member.
    member_costs : Sequence[float]
        Final cost per member, index-aligned with ``member_params``.
    n_failed : int, default 0
        Members dropped for non-convergence.

    Returns
    -------
    MultistartSummary

    Raises
    ------
    ValueError
        If ``member_params`` is empty or the two sequences differ in
        length.
    """
    if not member_params:
        raise ValueError(
            "no converged multi-start members to summarise — every "
            "member failed."
        )
    if len(member_params) != len(member_costs):
        raise ValueError(
            f"member_params ({len(member_params)}) and member_costs "
            f"({len(member_costs)}) must be the same length."
        )

    costs = [float(c) for c in member_costs]
    best = int(np.argmin(costs))
    point = dict(member_params[best])
    names = list(point.keys())

    param_range = {
        name: float(
            max(m[name] for m in member_params)
            - min(m[name] for m in member_params)
        )
        for name in names
    }

    agree = [
        m for m in member_params
        if all(
            np.isclose(m[name], point[name], rtol=_UNIQUENESS_RTOL,
                       atol=abs(point[name]) * _UNIQUENESS_RTOL)
            for name in names
        )
    ]
    unique_fraction = len(agree) / len(member_params)

    # Cluster members into distinct optima by the same tolerance.
    clusters: list[dict[str, float]] = []
    for m in member_params:
        if not any(
            all(
                np.isclose(m[name], c[name], rtol=_UNIQUENESS_RTOL,
                           atol=abs(c[name]) * _UNIQUENESS_RTOL)
                for name in names
            )
            for c in clusters
        ):
            clusters.append(m)

    if len(clusters) > 1:
        logger.warning(
            "Multi-start found %d distinct optima across %d members "
            "(%.0f%% reached the best one).  The reported parameters "
            "depend on the optimiser's starting point — a single fit's "
            "answer is not unique on this data.",
            len(clusters), len(member_params), 100.0 * unique_fraction,
        )

    return MultistartSummary(
        point_params=point,
        best_cost=costs[best],
        param_range=param_range,
        unique_fraction=unique_fraction,
        distinct_optima=len(clusters),
        member_params=[dict(m) for m in member_params],
        member_costs=costs,
        n_members=len(member_params),
        n_failed=int(n_failed),
    )
