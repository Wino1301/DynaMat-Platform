"""Nonlinear least-squares Johnson-Cook fit via scipy.

Role
----
Fits the five Johnson-Cook parameters ``(A, B, n, C, m)`` to a
:class:`CalibrationDataset` by minimising the per-point weighted
residual

::

    r_i = √(w_point_i · w_test_i) · (σ_JC(ε_i, ε̇_i, T*_i; θ) − σ_obs_i)

over the concatenation of every test's loading window.  The
parameter vector is constrained to the loader-resolved
``dataset.jc_bounds`` corridor via scipy's box-constrained ``trf``
(trust region reflective; default) method; ``dogbox`` (rectangular
trust region) is also accepted via :class:`JCFitConfig`.  scipy's
``lm`` algorithm is intentionally excluded — it does not accept
``bounds=`` and the JC parameter corridor is physically meaningful,
so dropping the bounds isn't a safe diagnostic option here.

Designed as the **baseline** calibration method for cross-checking
:class:`dynamat.models.calibration.pinn.core.training.PINNTrainer`: same
inputs (a :class:`CalibrationDataset`), same outputs (a card-shaped
parameter dict), same bounds + per-point weighting + reference
strain rate.  When the PINN and the simplified fit converge to
materially different JC vectors for the same material, **that's a
signal worth investigating** (loss-landscape multimodality, weight
schedule influence on the PINN, or a JC-form-adequacy issue).

Ontology Terms
--------------
None directly — :func:`fit_parameters` is pure numerical work.
Outputs (``FitResult.params``, ``FitResult.jacobian``) feed
:mod:`dynamat.models.calibration.fit.assessment.uncertainty` and
:mod:`dynamat.models.calibration.fit.io.writer` which carry the ontology
coupling.

Related Modules
---------------
- :mod:`dynamat.models.constitutive` — supplies the
  :class:`ConstitutiveModel` whose ``stress_np`` backend is the
  residual's inner predictor and whose ``param_names`` drive the box
  corridor (Johnson-Cook by default; Zerilli-Armstrong FCC/BCC when
  passed ``model=``).
- :mod:`dynamat.models.calibration.fit.assessment.uncertainty` — consumes
  :class:`FitResult.jacobian` for the covariance + SE calculation.
- :mod:`dynamat.models.calibration.fit.io.writer` — consumes the full
  :class:`FitResult` plus the dataset for TTL + JSON output.
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  upstream :class:`CalibrationDataset` source.
- :mod:`dynamat.models.calibration.pinn.core.training` — sibling calibration
  method; same `CalibrationDataset` input, different optimiser.

Public API
----------
- :class:`JCFitConfig`
- :class:`FitResult`
- :func:`fit_parameters`
"""

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import least_squares

from dynamat.models.constitutive import (
    JOHNSON_COOK,
    ConstitutiveModel,
    ModelContext,
)

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)


@dataclass
class JCFitConfig:
    """Configuration for the scipy least-squares optimiser.

    Attributes
    ----------
    method : str, default "trf"
        scipy ``least_squares`` algorithm.  Must be ``"trf"`` (trust
        region reflective; the default + recommended for
        box-constrained problems) or ``"dogbox"`` (rectangular trust
        region; also bound-supporting).  scipy's ``"lm"`` is
        unsupported here — it doesn't accept ``bounds=`` and the JC
        parameter bounds are physically meaningful; passing ``"lm"``
        raises ``ValueError`` from scipy.  Ontology counterpart:
        :class:`dyn:hasOptimizerMethod`.
    ftol : float, default 1e-8
        Tolerance for termination by the change of the cost function.
    xtol : float, default 1e-8
        Tolerance for termination by the change of the independent
        variables.
    gtol : float, default 1e-8
        Tolerance for termination by the norm of the gradient.
    max_nfev : int or None, default None
        Maximum number of residual evaluations.  ``None`` (or 0) lets
        scipy pick a method-specific default.
    verbose : int, default 0
        scipy verbosity level — 0 silent, 1 termination report, 2
        per-iteration trace.  Notebook usage typically sets ``1``.
        Not currently shadowed in the ontology (purely a console-output
        knob; CSV diagnostics expose the same information through
        :class:`FitResult`).
    fixed_params : dict[str, float] or None, default None
        Parameters held at an exact value instead of being optimised,
        keyed by ``model.param_names`` entry.  ``None`` (or an empty
        dict) fits every parameter.  Ontology counterpart:
        :class:`dyn:hasFixedParameters`, shared with the PINN branch —
        same ``"A=575.0;m=1.0"`` string form, same
        :func:`~dynamat.models.calibration.pinn.core.config.parse_fixed_params`
        parser, same semantics (excluded from the optimisation, SE 0,
        identifiability flag ``"fixed"``).

        Exists so a fit and a PINN run can be compared like for like:
        pinning the parameter the PINN fixed removes the main reason
        two calibrations of the same material disagree.

        Fixed parameters are dropped from the optimised vector rather
        than pinned by collapsing their bounds.  Pinning would leave a
        ~zero Jacobian column, which makes ``JᵀJ`` singular *and*
        leaves ``p`` too large in ``s² = Σr²/(N − p)`` — corrupting the
        standard error of every *other* parameter, not just the fixed
        one.
    ensemble_mode : str, default ``"none"``
        Uncertainty estimator: ``"none"`` (analytic Jacobian only),
        ``"bootstrap"``, or ``"multistart"``.  Ontology counterpart
        :class:`dyn:hasEnsembleMode`.  Read by
        :func:`~dynamat.models.calibration.fit.ensemble.run_fit_ensemble`,
        never by :func:`fit_parameters` — a single fit is the same fit
        regardless of what estimator wraps it.
    n_members : int, default 200
        Bootstrap replicates, or random starts in multi-start mode.
        Ontology counterpart :class:`dyn:hasResampleCount`.  Ignored
        when ``ensemble_mode`` is ``"none"``.
    seed : int, default 0
        RNG seed for the resample draw / start points, so a reported
        interval reproduces.  Ontology counterpart
        :class:`dyn:hasResampleSeed`.  Ignored when ``ensemble_mode``
        is ``"none"``.

    Notes
    -----
    The three ensemble fields live here rather than only on
    :class:`FitEnsembleConfig` because this dataclass is what
    :class:`dyn:SimplifiedFitHyperparameterConfig` shadows 1:1 — the
    TTL writer resolves every property through ``gui:hasFieldName``
    against *one* config object, so a field the form collects has to be
    reachable here or it never reaches the activity card.
    :meth:`FitEnsembleConfig.from_fit_config` unpacks them.
    """

    method: str = "trf"
    ftol: float = 1e-8
    xtol: float = 1e-8
    gtol: float = 1e-8
    max_nfev: int | None = None
    verbose: int = 0
    fixed_params: dict[str, float] | None = None
    ensemble_mode: str = "none"
    n_members: int = 200
    seed: int = 0


@dataclass
class FitResult:
    """Result of a single JC least-squares fit.

    Attributes
    ----------
    params : dict[str, float]
        Fitted parameter values keyed by name.
    params_array : np.ndarray
        Same values in ``model.param_names`` order, shape ``(p,)``
        (``p = 5`` for Johnson-Cook, ``6`` for ZA-FCC, ``7`` for ZA-BCC).
    jacobian : np.ndarray
        Final Jacobian at the solution, shape ``(N, p)``.  Consumed
        by :mod:`assessment.uncertainty` for the covariance estimate.
    residuals : np.ndarray
        Final per-point weighted residuals, shape ``(N,)``.
    cost : float
        Final objective value ``0.5 · Σ r²``.
    optimality : float
        scipy's first-order optimality measure at termination.
    nfev : int
        Number of residual evaluations consumed.
    njev : int
        Number of Jacobian evaluations consumed.
    success : bool
        scipy ``result.success`` flag.
    message : str
        scipy termination message.
    n_tests : int
        Number of tests in the source :class:`CalibrationDataset`.
    n_points : int
        Total point count across all tests (``= len(residuals)``).
    n_effective : int
        Points that actually enter the objective — those with a non-zero
        combined weight, i.e. inside their test's loading window.  The
        binary mask forces every other residual to exactly zero, so this,
        not ``n_points``, is the observation count the residual variance
        must be divided by.  See
        :func:`~dynamat.models.calibration.fit.assessment.uncertainty.compute_uncertainty`.
    fixed_params : dict[str, float]
        The subset of ``params`` that was held fixed rather than fitted
        (empty when everything was optimised).  ``params`` carries every
        parameter either way, so consumers that only want values need
        not care; :func:`compute_uncertainty` reads this to size the
        degrees of freedom and to map ``jacobian`` columns, since the
        Jacobian has one column per *free* parameter, not per parameter.
    """

    params: dict[str, float]
    params_array: np.ndarray
    jacobian: np.ndarray
    residuals: np.ndarray
    cost: float
    optimality: float
    nfev: int
    njev: int
    success: bool
    message: str
    n_tests: int
    n_points: int
    n_effective: int = 0
    fixed_params: dict[str, float] = field(default_factory=dict)


def fit_parameters(
    dataset: "CalibrationDataset",
    config: JCFitConfig | None = None,
    model: ConstitutiveModel = JOHNSON_COOK,
    x0: "np.ndarray | None" = None,
) -> FitResult:
    """Fit constitutive-model parameters to a calibration dataset via least squares.

    Concatenates every test's strain / strain-rate / T* / stress
    arrays into single flat vectors, applies the combined
    ``√(w_point · w_test)`` weighting, and minimises the squared
    residual under the dataset's parameter bounds.  Initial guess is the
    midpoint of each parameter's ``[lower, upper]`` corridor.

    Model-agnostic: ``model.param_names`` drives the box corridor and
    ``model.stress_np`` is the residual's inner predictor, so the same
    routine fits Johnson-Cook (default) or Zerilli-Armstrong FCC/BCC.
    The keeps-its-name ``fit_parameters`` is retained for back-compat.

    Parameters
    ----------
    dataset : CalibrationDataset
        Output of :class:`CalibrationExperimentLoader`.  Must carry
        ``.tests`` (each with ``strain`` / ``strain_rate`` / ``T_star``
        / ``stress`` / ``w_point`` / ``w_test``), ``.jc_bounds`` (a
        :class:`ParameterBounds` covering every ``model.param_names``),
        ``.edot_ref``, and — for Zerilli-Armstrong — ``.T_room`` /
        ``.melting_point`` (the absolute-temperature reconstruction).
    config : JCFitConfig, optional
        Optimiser configuration.  ``None`` (default) uses the
        :class:`JCFitConfig` factory defaults (``trf``, tol 1e-8).
    model : ConstitutiveModel, optional
        The model to fit.  Defaults to :data:`JOHNSON_COOK`.  Must match
        the family the dataset's bounds were resolved for (its
        ``param_names`` must all be present in ``dataset.jc_bounds``).
    x0 : numpy.ndarray or None, optional
        Starting point for the optimiser, covering the **free**
        parameters only in ``model.param_names`` order (anything in
        ``config.fixed_params`` is excluded, since it is not part of the
        optimised problem).  ``None`` (default) uses the bounds-corridor
        midpoint.  Supplied by the multi-start ensemble
        (:mod:`..ensemble.resample`), whose whole purpose is to vary
        this; a single fit should leave it alone so the run stays
        reproducible.

    Returns
    -------
    FitResult
        Fitted parameters + scipy diagnostics + Jacobian for the
        downstream uncertainty calculation.

    Notes
    -----
    The midpoint initial guess matches the PINN's default parameter
    init (sigmoid(0) = 0.5 → midpoint of the same corridor), so a
    side-by-side run of the two methods on the same dataset starts
    from the same parameter values.  ``mu_coeffs`` is left at the
    temperature-independent default ``(1, 0, 0)`` until the μ(T)
    handbook coefficients are plumbed through the ontology.
    """
    if config is None:
        config = JCFitConfig()

    param_names = model.param_names

    # Build the box corridor by iterating the model's param_names against
    # the dict-backed ParameterBounds, so a model with a different
    # parameter set needs no change here.
    bounds = dataset.jc_bounds
    lower_all = np.array([bounds[name][0] for name in param_names])
    upper_all = np.array([bounds[name][1] for name in param_names])
    x0_all = 0.5 * (lower_all + upper_all)

    # Fixed parameters leave the optimised vector entirely (see
    # JCFitConfig.fixed_params for why pinning the bounds instead would
    # corrupt every parameter's standard error, not just the fixed one).
    fixed = _validate_fixed_params(config.fixed_params, param_names, bounds)
    free_names = [name for name in param_names if name not in fixed]
    if not free_names:
        raise ValueError(
            "fixed_params fixes every parameter of "
            f"{model.key} ({', '.join(param_names)}) — nothing left to "
            "fit.  Leave at least one parameter free."
        )
    free_idx = [i for i, name in enumerate(param_names) if name not in fixed]
    lower = lower_all[free_idx]
    upper = upper_all[free_idx]
    if x0 is None:
        x0 = x0_all[free_idx]
    else:
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (len(free_names),):
            raise ValueError(
                f"x0 has shape {x0.shape}, expected ({len(free_names)},) "
                f"— one entry per FREE parameter ({', '.join(free_names)}), "
                "not per model parameter."
            )
        if np.any(x0 < lower) or np.any(x0 > upper):
            raise ValueError(
                "x0 lies outside the bounds corridor; scipy rejects a "
                "start point outside its own bounds."
            )
    if fixed:
        logger.info(
            "%s fit: holding %s fixed; fitting %s",
            model.key,
            " ".join(f"{k}={v:g}" for k, v in fixed.items()),
            " ".join(free_names),
        )

    edot_ref = getattr(dataset, "edot_ref", 1.0)

    # Scalar evaluation context: Johnson-Cook uses only edot_ref;
    # Zerilli-Armstrong also reconstructs absolute T from T_room/T_melt.
    ctx = ModelContext(
        edot_ref=edot_ref,
        T_room=getattr(dataset, "T_room", 293.0),
        T_melt=getattr(dataset, "melting_point", None),
    )

    # Build concatenated arrays for all tests
    eps_all, edot_all, Ts_all, stress_all, w_point_all, w_test_all = [], [], [], [], [], []
    for test in dataset.tests:
        n = len(test.stress)
        eps_all.append(test.strain)
        edot_all.append(test.strain_rate)
        Ts_all.append(test.T_star)
        stress_all.append(test.stress)
        w_point_all.append(test.w_point)
        w_test_all.append(np.full(n, test.w_test))

    eps_cat = np.concatenate(eps_all)
    edot_cat = np.concatenate(edot_all)
    Ts_cat = np.concatenate(Ts_all)
    stress_cat = np.concatenate(stress_all)
    w_point_cat = np.concatenate(w_point_all)
    w_test_cat = np.concatenate(w_test_all)

    # Combined weight: sqrt(w_point) * sqrt(w_test)
    w_combined = np.sqrt(w_point_cat) * np.sqrt(w_test_cat)

    def residual_fn(free_values):
        # ``free_values`` covers the optimised subset only; the fixed
        # entries are re-inserted at every evaluation so the forward
        # model always sees a complete parameter set.
        theta = dict(fixed)
        theta.update(zip(free_names, free_values))
        sigma = model.stress_np(theta, eps_cat, edot_cat, Ts_cat, ctx)
        return w_combined * (sigma - stress_cat)

    result = least_squares(
        residual_fn,
        x0,
        bounds=(lower, upper),
        method=config.method,
        ftol=config.ftol,
        xtol=config.xtol,
        gtol=config.gtol,
        max_nfev=config.max_nfev,
        verbose=config.verbose,
    )

    # Re-expand to the full parameter set: fitted values for the free
    # subset, the pinned value for anything fixed.  Ordered by
    # ``param_names`` so ``params_array`` stays model-canonical and
    # downstream consumers need not know a fix was in play.
    fitted = dict(zip(free_names, (float(v) for v in result.x)))
    params_dict = {
        name: fitted.get(name, fixed.get(name, 0.0)) for name in param_names
    }

    logger.info(
        "%s fit %s: %s | cost=%.4f nfev=%d",
        model.key,
        "converged" if result.success else "FAILED",
        " ".join(f"{name}={params_dict[name]:.4g}" for name in param_names),
        result.cost, result.nfev,
    )

    return FitResult(
        params=params_dict,
        # Full model-canonical vector, NOT scipy's ``result.x`` — that
        # covers the free subset only once anything is fixed, and
        # ``params_array`` is documented as one entry per
        # ``model.param_names``.
        params_array=np.array(
            [params_dict[name] for name in param_names], dtype=float,
        ),
        jacobian=result.jac.copy(),
        residuals=result.fun.copy(),
        cost=float(result.cost),
        optimality=float(result.optimality),
        nfev=result.nfev,
        njev=result.njev,
        success=result.success,
        message=result.message,
        n_tests=len(dataset.tests),
        n_points=len(stress_cat),
        n_effective=int(np.count_nonzero(w_combined)),
        fixed_params=dict(fixed),
    )


def _validate_fixed_params(
    fixed_params: dict[str, float] | None,
    param_names: tuple[str, ...],
    bounds,
) -> dict[str, float]:
    """Check a fixed-parameter request against the model and its bounds.

    Mirrors the PINN's validate-at-construction contract: a bad name or
    an out-of-corridor value raises here, before any optimisation runs,
    rather than silently producing a fit nobody asked for.

    Parameters
    ----------
    fixed_params : dict[str, float] or None
        Requested pins, keyed by parameter name.  ``None`` / empty
        yields an empty dict.
    param_names : tuple[str, ...]
        The active model's canonical parameter names.
    bounds : ParameterBounds
        Dict-backed corridor; ``bounds[name]`` is a ``(lower, upper)``
        pair.

    Returns
    -------
    dict[str, float]
        Validated pins, ordered by ``param_names``.

    Raises
    ------
    ValueError
        On a name outside ``param_names`` or a value outside that
        parameter's corridor.
    """
    if not fixed_params:
        return {}
    unknown = [name for name in fixed_params if name not in param_names]
    if unknown:
        raise ValueError(
            f"fixed_params names {sorted(unknown)} are not parameters of "
            f"this model; expected any of {list(param_names)}."
        )
    out: dict[str, float] = {}
    for name in param_names:
        if name not in fixed_params:
            continue
        value = float(fixed_params[name])
        low, high = bounds[name]
        if not (low <= value <= high):
            raise ValueError(
                f"fixed_params[{name!r}] = {value:g} lies outside the "
                f"bounds corridor [{low:g}, {high:g}]."
            )
        out[name] = value
    return out
