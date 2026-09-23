"""Run an N-member SimplifiedFit ensemble in either mode.

Role
----
Orchestrates :mod:`.resample` (what varies per member) and
:mod:`._aggregation` (how members become a reported number), and owns
the provenance: which mode ran, how many members converged, and which
standard-error estimator the parameter card should carry.

The single most important thing this module decides is **where the
published standard error comes from**:

- ``bootstrap`` — the replicate standard deviation supersedes the
  analytic Jacobian SE on the parameter card.  The analytic value is
  still computed and kept in :attr:`FitEnsembleResult.analytic_uncertainty`
  so the two can be compared, but it is not what gets published.
- ``multistart`` — the analytic SE stands, because multi-start produces
  no sampling distribution to estimate one from.

Always fits the original data first.  That fit is the point estimate in
bootstrap mode and the reference the replicates are measured against;
it also means an ensemble run is a strict superset of a single-seed run,
so nothing is lost by choosing the ensemble path.

Ontology Terms
--------------
None emitted here: this module returns a :class:`FitEnsembleResult`
and the run's writers (:func:`dynamat.models.calibration.fit.io.writer.write_outputs`
and the calibration wizard's ``calibration_writer``) serialise it.  A
fit ensemble stays a single-seed run on disk (a
``dyn:JCCalibrationActivity`` / ``dyn:ZACalibrationActivity`` and its
single ``dyn:JCParameterCard`` / ``dyn:ZAParameterCard``), not a
merged ensemble (``dyn:EnsembleAggregationActivity`` /
``dyn:EnsembleAggregationCard``); in particular ``dyn:hasEnsembleSize``,
which counts a merged ensemble's member runs, is never written.  What
reaches the TTL:

- ``dyn:hasEnsembleMode`` (``dyn:EnsembleMode_Bootstrap`` /
  ``dyn:EnsembleMode_Multistart``), ``dyn:hasResampleCount`` (members
  *requested*) and ``dyn:hasResampleSeed`` (the RNG seed, so a resample
  draw reproduces) — on the activity's
  ``dyn:SimplifiedFitHyperparameterConfig``, shadowed from the
  :class:`JCFitConfig` fields ``ensemble_mode`` / ``n_members`` /
  ``seed``, so a card's spread says what it is evidence of.
- ``dyn:hasUncertaintySource`` — on the parameter card, which estimator
  produced the published ``qudt:standardUncertainty``:
  ``"bootstrap"`` or ``"jacobian"``.

The converged member count (:meth:`FitEnsembleResult.n_converged`) is
written to the training-card JSON only, as ``ensemble.n_converged``
beside ``n_requested``, ``seed``, ``mode`` and the member distribution.

Related Modules
---------------
- :mod:`.resample` — member generation for both modes.
- :mod:`._aggregation` — :class:`BootstrapSummary` /
  :class:`MultistartSummary`.
- :mod:`dynamat.models.calibration.fit.core.fit` — the per-member fit.
- :mod:`dynamat.models.calibration.fit.assessment.uncertainty` — the
  analytic estimate, computed on the original-data fit either way.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — the PINN
  sibling.  Deliberately not shared: that ensemble varies an RNG seed
  over one dataset and aggregates by median/IQR, which is a different
  estimator answering a different question.

Public API
----------
- :class:`FitEnsembleConfig`
- :class:`FitEnsembleResult`
- :func:`run_fit_ensemble`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from dynamat.models.constitutive import JOHNSON_COOK, ConstitutiveModel

from ..core.fit import JCFitConfig, fit_parameters
from ._aggregation import (
    BootstrapSummary,
    MultistartSummary,
    summarise_bootstrap,
    summarise_multistart,
)
from .resample import (
    ENSEMBLE_MODES,
    MODE_BOOTSTRAP,
    MODE_MULTISTART,
    bootstrap_indices,
    multistart_points,
    resample_dataset,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

    from ..assessment.uncertainty import UncertaintyResult
    from ..core.fit import FitResult

logger = logging.getLogger(__name__)

#: Default member count.  200 is the conventional floor for a
#: percentile interval to be stable in the tails; each member is a
#: seconds-scale scipy fit, so this costs minutes, not hours.
DEFAULT_N_MEMBERS: int = 200

#: Uncertainty-source labels recorded on the card.
SOURCE_BOOTSTRAP: str = "bootstrap"
SOURCE_JACOBIAN: str = "jacobian"


@dataclass
class FitEnsembleConfig:
    """Configuration for a SimplifiedFit ensemble run.

    Attributes
    ----------
    mode : str, default ``"bootstrap"``
        ``"bootstrap"`` (resample tests; estimates uncertainty) or
        ``"multistart"`` (vary the optimiser start; tests uniqueness).
    n_members : int, default 200
        Ensemble size.
    seed : int, default 0
        RNG seed for the resample draw or the start points.
    fit_config : JCFitConfig or None, default None
        Per-member optimiser configuration, including
        ``fixed_params``.  ``None`` uses :class:`JCFitConfig` defaults.
        The same config drives every member and the original-data fit,
        so a pin applies uniformly.
    """

    mode: str = MODE_BOOTSTRAP
    n_members: int = DEFAULT_N_MEMBERS
    seed: int = 0
    fit_config: JCFitConfig | None = None

    def __post_init__(self) -> None:
        if self.mode not in ENSEMBLE_MODES:
            raise ValueError(
                f"mode {self.mode!r} is not a known ensemble mode; "
                f"expected one of {list(ENSEMBLE_MODES)}."
            )
        if self.n_members <= 0:
            raise ValueError(
                f"n_members must be positive, got {self.n_members}"
            )
        if self.fit_config is None:
            self.fit_config = JCFitConfig()

    @classmethod
    def from_fit_config(cls, fit_config: JCFitConfig) -> "FitEnsembleConfig":
        """Unpack the ensemble fields the GUI collected onto a JCFitConfig.

        The wizard's SimplifiedFit form maps to a single
        :class:`JCFitConfig` (that dataclass is what
        :class:`dyn:SimplifiedFitHyperparameterConfig` shadows), so the
        mode / count / seed arrive attached to the optimiser config.
        This lifts them into the ensemble config while leaving the
        optimiser half intact for the per-member fits.

        Parameters
        ----------
        fit_config : JCFitConfig
            Carries ``ensemble_mode`` / ``n_members`` / ``seed``.

        Returns
        -------
        FitEnsembleConfig

        Raises
        ------
        ValueError
            If ``fit_config.ensemble_mode`` is ``"none"`` — that means
            no ensemble was requested and the caller should run a plain
            :func:`fit_parameters` instead.  Silently defaulting to
            bootstrap here would spend minutes of compute the user did
            not ask for.
        """
        mode = getattr(fit_config, "ensemble_mode", "none") or "none"
        if mode == "none":
            raise ValueError(
                "ensemble_mode is 'none' — no ensemble was requested; "
                "call fit_parameters directly."
            )
        return cls(
            mode=mode,
            n_members=int(getattr(fit_config, "n_members", DEFAULT_N_MEMBERS)),
            seed=int(getattr(fit_config, "seed", 0)),
            fit_config=fit_config,
        )


@dataclass
class FitEnsembleResult:
    """Outcome of a SimplifiedFit ensemble run.

    Attributes
    ----------
    mode : str
        The mode that ran.
    full_fit : FitResult
        The original-data fit.  The point estimate in bootstrap mode.
    analytic_uncertainty : UncertaintyResult
        Jacobian-based estimate from ``full_fit``.  Retained in both
        modes; it is the *published* estimate only in multi-start mode.
    bootstrap : BootstrapSummary or None
        Present in bootstrap mode.
    multistart : MultistartSummary or None
        Present in multi-start mode.
    uncertainty_source : str
        ``"bootstrap"`` or ``"jacobian"`` — which estimator produced
        :meth:`published_standard_errors`.
    seed : int
        RNG seed used.
    n_requested : int
        Members requested, before convergence failures.
    """

    mode: str
    full_fit: "FitResult"
    analytic_uncertainty: "UncertaintyResult"
    uncertainty_source: str
    seed: int
    n_requested: int
    bootstrap: BootstrapSummary | None = None
    multistart: MultistartSummary | None = None

    @property
    def params(self) -> dict[str, float]:
        """The published parameter values for this ensemble.

        The original-data fit in bootstrap mode; the best-cost member in
        multi-start mode (where a member that beats the midpoint start
        is a strictly better answer, not a resample).
        """
        if self.multistart is not None:
            return dict(self.multistart.point_params)
        return dict(self.full_fit.params)

    def published_standard_errors(self) -> dict[str, float]:
        """Standard errors that belong on the parameter card.

        Bootstrap replicate standard deviations when the mode is
        bootstrap, else the analytic Jacobian estimate.  Callers should
        record :attr:`uncertainty_source` beside these — the two are not
        interchangeable and a card that does not say which it carries
        cannot be interpreted.
        """
        if self.bootstrap is not None:
            return dict(self.bootstrap.standard_errors)
        return dict(self.analytic_uncertainty.standard_errors)

    def n_converged(self) -> int:
        """Members that converged and were aggregated."""
        if self.bootstrap is not None:
            return self.bootstrap.n_members
        if self.multistart is not None:
            return self.multistart.n_members
        return 0


def run_fit_ensemble(
    dataset: "CalibrationDataset",
    config: FitEnsembleConfig | None = None,
    model: ConstitutiveModel = JOHNSON_COOK,
    progress_cb: Callable[[int, int], None] | None = None,
) -> FitEnsembleResult:
    """Run an ensemble of least-squares fits and summarise it.

    Parameters
    ----------
    dataset : CalibrationDataset
        Source dataset; never mutated.  Bootstrap members are shallow
        views over resampled test lists.
    config : FitEnsembleConfig or None, default None
        ``None`` uses the dataclass defaults (bootstrap, 200 members,
        seed 0).
    model : ConstitutiveModel, optional
        Model to fit.  Defaults to Johnson-Cook.
    progress_cb : callable or None, default None
        Called as ``progress_cb(completed, total)`` after each member,
        for GUI progress reporting.  Exceptions raised by the callback
        propagate — a cancel signal is the intended use.

    Returns
    -------
    FitEnsembleResult

    Raises
    ------
    ValueError
        Propagated from the original-data fit (bad pins, empty free
        set) or from the summariser when every member failed.

    Notes
    -----
    A member whose fit raises or fails to converge is dropped with a
    debug log and counted in ``n_failed`` rather than aborting the run.
    Bootstrap replicates legitimately fail sometimes — a draw can omit
    every high-rate test, leaving ``C`` unidentifiable — and discarding
    the whole ensemble for that would bias it toward easy resamples.
    """
    if config is None:
        config = FitEnsembleConfig()
    fit_config = config.fit_config or JCFitConfig()
    rng = np.random.default_rng(config.seed)

    # The original-data fit: point estimate, analytic reference, and the
    # thing that fails loudly if the configuration is wrong at all.
    from ..assessment.uncertainty import compute_uncertainty

    full_fit = fit_parameters(dataset, fit_config, model)
    analytic = compute_uncertainty(full_fit)

    n = config.n_members
    logger.info(
        "Fit ensemble: mode=%s members=%d seed=%d model=%s%s",
        config.mode, n, config.seed, model.key,
        f" fixed={fit_config.fixed_params}" if fit_config.fixed_params else "",
    )

    member_params: list[dict[str, float]] = []
    member_costs: list[float] = []
    n_failed = 0

    if config.mode == MODE_BOOTSTRAP:
        draws = bootstrap_indices(len(dataset.tests), n, rng)
        for i, indices in enumerate(draws):
            try:
                member = fit_parameters(
                    resample_dataset(dataset, indices), fit_config, model,
                )
            except Exception as exc:
                n_failed += 1
                logger.debug("Bootstrap member %d failed: %s", i, exc)
            else:
                if member.success:
                    member_params.append(dict(member.params))
                    member_costs.append(float(member.cost))
                else:
                    n_failed += 1
                    logger.debug(
                        "Bootstrap member %d did not converge: %s",
                        i, member.message,
                    )
            if progress_cb is not None:
                progress_cb(i + 1, n)
    else:
        starts = multistart_points(
            dataset.jc_bounds, model.param_names, n, rng,
            fit_config.fixed_params,
        )
        for i, x0 in enumerate(starts):
            try:
                member = fit_parameters(
                    dataset, fit_config, model, x0=x0,
                )
            except Exception as exc:
                n_failed += 1
                logger.debug("Multi-start member %d failed: %s", i, exc)
            else:
                if member.success:
                    member_params.append(dict(member.params))
                    member_costs.append(float(member.cost))
                else:
                    n_failed += 1
                    logger.debug(
                        "Multi-start member %d did not converge: %s",
                        i, member.message,
                    )
            if progress_cb is not None:
                progress_cb(i + 1, n)

    if n_failed:
        logger.warning(
            "%d of %d %s members did not converge and were dropped; "
            "summarising the remaining %d.",
            n_failed, n, config.mode, len(member_params),
        )

    if config.mode == MODE_BOOTSTRAP:
        summary = summarise_bootstrap(
            full_fit.params, member_params, n_failed,
            fit_config.fixed_params,
        )
        return FitEnsembleResult(
            mode=config.mode, full_fit=full_fit,
            analytic_uncertainty=analytic,
            uncertainty_source=SOURCE_BOOTSTRAP,
            seed=config.seed, n_requested=n, bootstrap=summary,
        )

    summary_ms = summarise_multistart(member_params, member_costs, n_failed)
    return FitEnsembleResult(
        mode=config.mode, full_fit=full_fit,
        analytic_uncertainty=analytic,
        uncertainty_source=SOURCE_JACOBIAN,
        seed=config.seed, n_requested=n, multistart=summary_ms,
    )
