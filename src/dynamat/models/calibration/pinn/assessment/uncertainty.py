"""Hessian-based uncertainty estimation for JC parameters.

Role
----
Computes 1-σ standard errors + the 5×5 covariance / correlation
matrices for the trained Johnson-Cook parameters (A, B, n, C, m) via
the **Gauss-Newton Hessian** of the profile loss::

    L(δ) = (1/N) Σᵢ (σ_JC_i(δ) − σ_obs_i)²
    H_GN = (2/N) · J^T · J,    J[i, k] = ∂σ_JC_i / ∂δ_k

Two purposes downstream:

- Per-parameter SE → ``qudt:standardUncertainty`` literals on the JC
  parameter QV BNodes written to the parameter card TTL.
- The 5×5 correlation matrix → identifiability diagnostic: parameters
  whose row/column is dominated by off-diagonal entries are
  unconstrained by data.  In particular, ``m`` correlation > 0.95
  with any other parameter flags ``identifiability_flag_m =
  "unidentifiable"``.

Why the reported SE is **cluster-robust**, not ``s²(JᵀJ)⁻¹``
------------------------------------------------------------
The textbook covariance treats every residual as an independent draw
of noise, so information accumulates with every sample and SE shrinks
like ``1/√N``.  SHPB calibration data violates that twice:

1. *Sampling autocorrelation.*  A loading curve is a smooth trajectory
   sampled at MHz rates; adjacent points are near-identical.  Measured
   on the SS316 campaign the residual integrated autocorrelation time
   is ≈2000 samples, i.e. ~7 independent stretches per ~11 700-point
   test.
2. *Shared model-form error.*  Per-test residual means run −58…+17 MPa
   against per-test RMSE of 25–61 MPa: the model sits above or below a
   whole test's curve.  Median ``|mean| / RMSE`` is 0.63, where white
   noise within a test would give ~0.009 — the misfit is ~67× more
   "shared offset" than independent noise.

The decisive symptom is that the i.i.d. SE measures the *DAQ setting*
rather than the physics: decimating the campaign 64× (collecting
exactly zero less physical information) shrinks every i.i.d. SE by
8.00× = √64, while the cluster-robust SE moves 0.8 %.

So the test — not the sample — is the independent experimental unit,
and the covariance of record is the cluster-robust sandwich::

    Cov_rob = (JᵀJ)⁻¹ · (Σ_k g_k g_kᵀ) · (JᵀJ)⁻¹ · c_fs
    g_k = Σ_{i ∈ test k} rᵢ · Jᵢ          (summed score per test)
    c_fs = [G / (G − 1)] · [(N − 1) / (N − p)]

This is the same estimand the Fit method's cluster bootstrap targets
(:mod:`dynamat.models.calibration.fit.ensemble.resample`), so the two
methods' error bars are finally on the same footing — previously the
baseline resampled tests while the PINN counted points.

On SS316_001 the sandwich inflates SE by 50–80× over i.i.d.
(A: 0.54 → 26.8 MPa) and lands on the 9-seed ensemble IQR
(20.4 / 39.7 MPa across the two SS316 ensembles), which is the
independent between-minima estimate of the same quantity.

What is *not* cluster-robust: ``correlation_matrix`` stays the
Gauss-Newton curvature correlation.  It answers a different question
(which directions the loss surface fails to constrain — the B↔n
ridge), it is scale-free, and the identifiability flags key off it.
The sandwich's own correlation is reported alongside as
``robust_correlation_matrix``.

Why Gauss-Newton (not the *true* second derivative): training
minimises a *joint* loss (data + phys + jc_direct + phys_off + bound),
so δ* is **not** a stationary point of the profile loss alone.  The
true ∂²L/∂δ² at a non-stationary point can be indefinite, yielding
negative covariance diagonals that floor to zero — the opposite of
the desired diagnostic signal.  ``J^T J`` is PSD by construction;
truly unidentifiable directions surface as very large SE or large
correlation, not as zeros.

Why CPU float64: CUDA float32 autograd through ``torch.pow(x, n)``
with small ``x`` can produce NaN in the second backward pass — the
second derivative ``d²(x^n) / dn² = x^n · ln(x)²`` is undefined at
``x = 0`` because ``ln(0) = -inf``.  Computing on CPU in float64
with positive clamps keeps the Jacobian finite.

Ontology Terms
--------------
Outputs flow into:

- ``qudt:standardUncertainty`` on each JC parameter
  :class:`qudt:QuantityValue` BNode (5 literals: A/B/n/C/m).
- ``dyn:hasIdentifiabilityFlag_M`` literal on
  :class:`dyn:JCParameterCard`.
- (Future) ``dyn:Metric_HessianRank`` /
  ``dyn:Metric_HessianConditionNumber`` /
  ``dyn:Metric_HessianMinEigenvalue`` ``dqv:QualityMeasurement`` BNodes
  — see ``project_jcpinn_ontology_audit.md`` for the proposed wiring.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.parameter_layer` —
  :class:`ParameterLayer`; the Hessian is computed against its
  ``delta`` parameter via :func:`torch.autograd.functional.jacobian`.
- :mod:`dynamat.models.calibration.io.ttl_writer` — consumes
  ``standard_errors`` and ``identifiability_flag_m`` for the
  parameter-card TTL.
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — calls this once per
  seed; the median seed's SE becomes the ensemble-card consensus SE.

Public API
----------
- :class:`HessianUncertainty`
- :func:`build_cluster_inputs`
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

from ..core.parameter_layer import _EDOT_FLOOR, _RATE_FACTOR_FLOOR

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.core.parameter_layer import ParameterLayer
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)


class UncertaintyResult(TypedDict, total=False):
    """Shape of the dict returned by :meth:`HessianUncertainty.compute`.

    All keys are present in both the success path and the failure
    path (the latter via :meth:`HessianUncertainty._empty_result`),
    so consumers can index without ``KeyError`` guards.  ``failed``
    + ``failure_reason`` are only present on the failure path.
    """

    standard_errors: dict[str, float]
    covariance_matrix: np.ndarray
    correlation_matrix: np.ndarray
    robust_correlation_matrix: np.ndarray
    standard_errors_curvature: dict[str, float]
    covariance_matrix_curvature: np.ndarray
    uncertainty_basis: str
    n_clusters: int
    cluster_se_inflation: dict[str, float]
    hessian_rank: int
    hessian_eigvals: list[float]
    profile_loss: float
    identifiability_flags: dict[str, str]
    identifiability_flag_m: str
    failed: bool
    failure_reason: str


def build_cluster_inputs(
    dataset: CalibrationDataset,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenated loading-window tensors plus per-test cluster ids.

    Every caller of :meth:`HessianUncertainty.compute` needs the same
    five tensors, built the same way — the loading-window mask
    (``w_point > 0``) applied per test, concatenated, on the parameter
    layer's device.  The cluster ids are the reason this is shared
    rather than inlined: the sandwich is only correct if the id vector
    is built from exactly the same mask, in exactly the same order, as
    the data vectors.  Three copies of that invariant is three chances
    to drift, and the drift would be silent — a misaligned id vector
    still produces a plausible-looking SE.

    Parameters
    ----------
    dataset : CalibrationDataset
        Source of ``tests``; each :class:`TestData` supplies
        ``strain`` / ``strain_rate`` / ``T_star`` / ``stress`` and the
        ``w_point`` loading-window mask.
    device : str, default "cpu"
        Torch device for the returned tensors.  Must match the
        parameter layer's device — omitting it on a CUDA run raises
        "Expected all tensors to be on the same device" inside
        ``compute``.

    Returns
    -------
    tuple of torch.Tensor
        ``(eps, edot, Tstar, sigma, cluster_ids)``, each shape ``(M,)``
        where ``M`` is the total in-window point count.  ``cluster_ids``
        is int64, holding each point's index into ``dataset.tests``.
    """
    device_t = torch.device(device)
    eps, edot, tstar, sigma, clusters = [], [], [], [], []
    for index, test in enumerate(dataset.tests):
        mask = test.w_point > 0
        eps.append(torch.tensor(test.strain[mask], dtype=torch.float32, device=device_t))
        edot.append(torch.tensor(test.strain_rate[mask], dtype=torch.float32, device=device_t))
        tstar.append(torch.tensor(test.T_star[mask], dtype=torch.float32, device=device_t))
        sigma.append(torch.tensor(test.stress[mask], dtype=torch.float32, device=device_t))
        clusters.append(torch.full(
            (int(mask.sum()),), index, dtype=torch.int64, device=device_t,
        ))
    if not eps:
        empty = torch.empty(0, dtype=torch.float32, device=device_t)
        return empty, empty, empty, empty, torch.empty(0, dtype=torch.int64, device=device_t)
    return (
        torch.cat(eps), torch.cat(edot), torch.cat(tstar),
        torch.cat(sigma), torch.cat(clusters),
    )


def _per_param_flags(
    R: np.ndarray,
    sig_vals: np.ndarray,
    param_names: list[str],
    *,
    corr_threshold: float,
    corridor_low: float,
    corridor_high: float,
) -> dict[str, str]:
    """Per-parameter identifiability flag from the correlation + sigmoid state.

    Each parameter is flagged ``"unidentifiable"`` when its maximum absolute
    correlation with any other parameter exceeds ``corr_threshold`` (a
    collinear direction the data can't separate), ``"prior_dominated"`` when
    its ``sigmoid(δ)`` sits outside ``[corridor_low, corridor_high]`` (pinned
    to a bound — the prior, not the data, set it), else ``"identified"``.
    Generalises the old ``m``-only flag to every model parameter.
    """
    p = len(param_names)
    flags: dict[str, str] = {}
    for idx, name in enumerate(param_names):
        max_corr = max(
            (abs(float(R[idx, j])) for j in range(p) if j != idx),
            default=0.0,
        )
        if max_corr > corr_threshold:
            flags[name] = "unidentifiable"
        elif sig_vals[idx] < corridor_low or sig_vals[idx] > corridor_high:
            flags[name] = "prior_dominated"
        else:
            flags[name] = "identified"
    return flags


class HessianUncertainty:
    """Compute parameter standard errors via the Gauss-Newton Hessian.

    Math
    ----
    Profile residuals: ``rᵢ(δ) = σ_JC_i(δ) − σ_obs_i``.
    Profile loss:      ``L(δ) = (1/N) Σ rᵢ²``.

    Gauss-Newton Hessian (PSD by construction)::

        H_GN = (2/N) · J^T · J        where J[i, k] = ∂rᵢ/∂δ_k

    Variance / covariance / SE in δ-space::

        s² = 2 · L(δ*) / (N − p)        # p parameters: A B n C m for JC
        Cov_δ = s² · (H_GN + λI)⁻¹      # ridge-regularized
        SE_δ  = √diag(Cov_δ)

    The factor 2 reconciles the mean-loss normalization: the textbook
    estimator is ``Cov = SSR/(N − p) · (JᵀJ)⁻¹``, and since
    ``H_GN = (2/N)·JᵀJ`` and ``SSR = N·L(δ*)``, routing it through
    ``H_GN`` picks up that 2.  Omitting it understates every SE by √2.

    Chain rule to θ-space (the bounded parameter values reported to
    users) through the sigmoid bound transform::

        ∂θ/∂δ = (θ_max − θ_min) · σ(δ) · (1 − σ(δ))
        SE_θ  = SE_δ · |∂θ/∂δ|

    The ridge ``λ = 1e-10 · λ_max`` keeps unidentifiable directions
    visible as *large* SE rather than crushing them to zero (which is
    what naive pinv would do).

    ``Cov_δ`` above is the **curvature** covariance: it assumes i.i.d.
    residuals, which SHPB data violates (see module docstring).  When
    ``cluster_ids`` names each point's test, the reported covariance is
    instead the cluster-robust sandwich::

        Cov_rob = (JᵀJ)⁻¹ · (Σ_k g_k g_kᵀ) · (JᵀJ)⁻¹ · c_fs
        g_k = Jₖᵀ rₖ,   c_fs = [G/(G−1)] · [(N−1)/(N−p)]

    and the curvature pair is retained under
    ``standard_errors_curvature`` / ``covariance_matrix_curvature``.
    ``correlation_matrix`` always stays the curvature correlation —
    it is the identifiability diagnostic and is scale-free.

    **Forward-mode Jacobian.**  ``J`` is built with ``p`` ``jvp``
    passes (one per free parameter), not ``N`` reverse-mode passes.
    On SS316_001 that is 0.8 s over all 256 830 points versus 14 s
    over a 20 000-point subsample — 18× faster on 12.8× more data —
    so :attr:`MAX_HESSIAN_PTS` is now only a memory guard and the
    cluster sums are exact rather than subsample estimates.

    Parameters
    ----------
    parameter_layer : ParameterLayer
        Trained layer carrying the unbounded δ parameter and the
        ``theta_min`` / ``theta_max`` buffers.
    device : str, default "cpu"
        Torch device for the **profile-loss evaluation only** (the
        Hessian computation always runs on CPU in float64 — see the
        module docstring for the float32-NaN rationale).
    subsample_seed : int or None, default None
        Seed for the Jacobian subsample draw taken when the input
        exceeds :attr:`MAX_HESSIAN_PTS`.  ``None`` uses
        :attr:`SUBSAMPLE_SEED`, so repeated calls on the same input
        report identical standard errors.  Pass distinct seeds to
        measure how much of an SE is subsample noise.

    Notes
    -----
    Truly unidentifiable directions (e.g. ``m`` when T* is small
    across all tests) surface as very large SE or large correlation
    — exactly the desired diagnostic.  This is the opposite of what
    a naive pinv would do (it would crush SE to zero on near-null
    directions).
    """

    #: Memory guard on the Jacobian row count.  Since the Jacobian is
    #: built forward-mode (``p`` jvp passes, cost independent of ``N``),
    #: this is no longer a speed knob: a full 256 830-point SS316
    #: campaign costs 0.8 s and an 8 MB float64 ``J``.  The cap only
    #: bounds memory on campaigns an order of magnitude larger.
    #: Subsampling is unbiased for the sandwich (measured <1 % bias,
    #: 1–3 % draw-to-draw CV on SS316_001) because the bread scales
    #: 1/f and the meat f², but it adds noise for no speed gain — so
    #: the cap sits far above any real campaign.
    MAX_HESSIAN_PTS: int = 2_000_000

    #: Minimum distinct clusters (tests) for a cluster-robust sandwich.
    #: The meat matrix has rank ≤ G, so below this the estimate is not
    #: usable and the curvature SE is reported instead.
    MIN_CLUSTERS: int = 4

    #: Below this many clusters the sandwich is known to be
    #: downward-biased and should be paired with t(G−1) critical values
    #: rather than 1.96.  Logged, not enforced: at G = 22 (SS316) the
    #: delete-one-cluster jackknife (CR3) agrees with CR1 to within
    #: 20 %, so the bias is small in practice — but the reader deserves
    #: to know G.
    CLUSTER_WARN_THRESHOLD: int = 30

    #: Ridge regularization scale, relative to the largest eigenvalue
    #: of ``J^T J``.  Small enough not to perturb identifiable
    #: directions; large enough to keep unidentifiable directions
    #: visible as finite-but-large SE rather than zeros.
    RIDGE_RCOND: float = 1e-10

    #: Default sigmoid corridor for the ``prior_dominated`` flag.
    #: Matches :attr:`TrainingConfig.sigmoid_corridor` default; the
    #: trainer threads its actual corridor into :meth:`compute` so
    #: this diagnostic agrees with the convergence-healthy check.
    DEFAULT_SIGMOID_CORRIDOR: tuple[float, float] = (0.10, 0.90)

    #: Correlation threshold above which ``m`` is flagged as
    #: ``unidentifiable`` (dominated by off-diagonal coupling with
    #: another parameter).
    M_UNIDENTIFIABLE_CORR: float = 0.95

    #: Seed for the Jacobian subsample draw.  Fixed so a given input
    #: yields the same standard errors on every invocation: the draw used
    #: to come from NumPy's global RNG, which made reported SE depend on
    #: whatever else had consumed that stream first.
    SUBSAMPLE_SEED: int = 0

    def __init__(
        self,
        parameter_layer: ParameterLayer,
        device: str = "cpu",
        subsample_seed: int | None = None,
    ) -> None:
        self.parameter_layer = parameter_layer
        self.device = torch.device(device)
        self._rng = np.random.default_rng(
            self.SUBSAMPLE_SEED if subsample_seed is None else subsample_seed
        )

    def compute(
        self,
        eps: torch.Tensor,
        edot: torch.Tensor,
        Tstar: torch.Tensor,
        sigma_obs: torch.Tensor | None = None,
        sigmoid_corridor: tuple[float, float] | None = None,
        cluster_ids: torch.Tensor | None = None,
    ) -> UncertaintyResult:
        """Compute Hessian-based uncertainty estimates.

        Subsamples up to :attr:`MAX_HESSIAN_PTS` for the Jacobian
        computation (curvature converges well below the cap; further
        samples cost memory + time without changing the result).  The
        draw comes from this instance's seeded generator, so the same
        input yields the same standard errors on every call.
        Profile-loss evaluation uses the full input regardless.

        Parameters
        ----------
        eps : torch.Tensor
            Strain points, shape ``(M,)``.
        edot : torch.Tensor
            Strain rate points, shape ``(M,)``.
        Tstar : torch.Tensor
            Homologous-temperature points, shape ``(M,)``.
        sigma_obs : torch.Tensor or None, default None
            Observed stress, shape ``(M,)``.  When provided, profile
            loss is computed against the data; otherwise falls back
            to zeros (loss-floor estimate of curvature only).
        sigmoid_corridor : tuple[float, float] or None, default None
            Lower/upper sigmoid bounds for the ``prior_dominated``
            identifiability flag — a parameter whose
            ``sigmoid(δ)`` falls outside this band is considered
            pinned at a bound.  When ``None``, falls back to
            :attr:`DEFAULT_SIGMOID_CORRIDOR` ``= (0.10, 0.90)``
            matching :attr:`TrainingConfig.sigmoid_corridor`'s
            default.  The ensemble runner threads
            ``cfg.sigmoid_corridor`` here so the flag agrees with the
            convergence-healthy check.
        cluster_ids : torch.Tensor or None, default None
            Integer test index per point, shape ``(M,)`` — the
            independent experimental unit.  Callers build it alongside
            the concatenated inputs (one ``full_like`` per
            ``dataset.tests`` entry).  When given, the reported
            ``standard_errors`` / ``covariance_matrix`` are the
            cluster-robust sandwich; when ``None`` they fall back to
            the i.i.d. curvature estimate, which is known to be
            overconfident by ~50–80× on SHPB data (see module
            docstring) and is retained only for back-compatibility.

        Returns
        -------
        UncertaintyResult
            TypedDict with keys:

            - ``standard_errors`` — ``{A: SE, B: SE, n: SE, C: SE,
              m: SE}`` in θ-space.  Cluster-robust when
              ``cluster_ids`` was supplied, else curvature.
            - ``covariance_matrix`` — ``(5, 5)`` ndarray, same basis
              as ``standard_errors``.
            - ``correlation_matrix`` — ``(5, 5)`` ndarray.  **Always**
              the Gauss-Newton curvature correlation: the
              identifiability diagnostic, scale-free, and the source
              of ``identifiability_flags``.
            - ``robust_correlation_matrix`` — the sandwich's own
              correlation (equals ``correlation_matrix`` when no
              clusters were supplied).  On SS316_001 it exposes a
              C↔B coupling of 0.73 that the curvature matrix reports
              as 0.19.
            - ``standard_errors_curvature`` /
              ``covariance_matrix_curvature`` — the i.i.d. pair,
              retained for audit and for reporting the demotion.
            - ``uncertainty_basis`` — ``"cluster_robust"`` or
              ``"iid_curvature"``.
            - ``n_clusters`` — number of distinct tests behind the
              sandwich (0 when curvature).
            - ``cluster_se_inflation`` — per-parameter
              robust / curvature SE ratio; the headline diagnostic for
              how badly the i.i.d. formula understates the bar.
            - ``hessian_rank`` — numerical rank of ``J^T J`` with
              tolerance :attr:`RIDGE_RCOND` ``· λ_max``.
            - ``hessian_eigvals`` — list of floats, ascending.
            - ``profile_loss`` — ``L(δ*)`` on full data.
            - ``identifiability_flag_m`` — one of ``"identified"``,
              ``"prior_dominated"``, ``"unidentifiable"``.

        Raises
        ------
        Never — fail-soft contract.  Empty input, NaN / Inf in the
        Jacobian, autograd ``RuntimeError`` / ``ValueError``, and
        singular-after-ridge Hessians are all caught and routed to
        :meth:`_empty_result` with a descriptive
        ``failure_reason``.

        Notes
        -----
        Parameters held fixed by the layer
        (:attr:`ParameterLayer.fixed_params`) are excluded from the
        Jacobian — the Hessian / covariance / correlation are computed
        on the free subspace and expanded back to the full parameter
        set with ``SE = 0``, zero covariance rows, identity correlation
        entries, and identifiability flag ``"fixed"``.  ``dof`` uses
        the free parameter count.

        Notes
        -----
        On Jacobian computation failure (NaN / Inf or autograd
        runtime error) returns :meth:`_empty_result` — same key set
        with NaN values plus ``failed: True`` and ``failure_reason``.
        """
        n_pts = len(eps)
        if n_pts == 0:
            # Empty input — defensive guard against caller mistakes.
            # No data → no curvature → no SE.  Returning _empty_result
            # preserves the dict shape and lets the runner log the
            # condition via failure_reason.
            logger.warning(
                "HessianUncertainty.compute called with empty input; "
                "returning empty result."
            )
            return self._empty_result(reason="empty_input")

        if sigma_obs is None:
            sigma_obs = torch.zeros_like(eps)

        if sigmoid_corridor is None:
            sigmoid_corridor = self.DEFAULT_SIGMOID_CORRIDOR
        corridor_low, corridor_high = sigmoid_corridor

        target = sigma_obs.detach()

        # Memory guard only — the forward-mode Jacobian below costs p
        # passes regardless of N, so a real campaign never trips this.
        # Cluster ids ride the same draw so the sandwich's per-test sums
        # stay aligned with the Jacobian rows.
        cluster_np: np.ndarray | None = None
        if cluster_ids is not None:
            cluster_np = cluster_ids.detach().cpu().numpy().astype(np.int64)
            if cluster_np.shape[0] != n_pts:
                logger.warning(
                    "cluster_ids length %d != input length %d; ignoring "
                    "clusters and reporting the i.i.d. curvature SE.",
                    cluster_np.shape[0], n_pts,
                )
                cluster_np = None

        if n_pts > self.MAX_HESSIAN_PTS:
            idx = self._rng.choice(n_pts, self.MAX_HESSIAN_PTS, replace=False)
            idx.sort()
            eps_h = eps[idx]
            edot_h = edot[idx]
            Tstar_h = Tstar[idx]
            target_h = target[idx]
            if cluster_np is not None:
                cluster_np = cluster_np[idx]
        else:
            eps_h = eps
            edot_h = edot
            Tstar_h = Tstar
            target_h = target

        # Move to CPU float64 for Hessian numerical stability.
        # CUDA float32 autograd through torch.pow(x, n) with small x
        # can produce NaN in the second backward pass.
        # Clamp floors must be strictly positive for torch.pow(x, n) to
        # have finite second derivatives: d²(x^n)/dn² = x^n·ln(x)² which
        # is NaN at x=0 because ln(0)=-inf.
        eps_safe = torch.clamp(eps_h, min=1e-6).cpu().double()
        # Mirror ParameterLayer.forward: floor |edot| numerically
        # (NOT at edot_ref — sub-reference rates keep their lever arm
        # on C) and floor the rate factor below.
        edot_safe = torch.clamp(
            torch.abs(edot_h), min=_EDOT_FLOOR,
        ).cpu().double()
        Tstar_safe = torch.clamp(Tstar_h, min=1e-6, max=1.0 - 1e-7).cpu().double()
        target_cpu = target_h.cpu().double()

        # Buffers on CPU float64
        theta_min = self.parameter_layer.theta_min.cpu().double()
        theta_max = self.parameter_layer.theta_max.cpu().double()
        edot_ref = self.parameter_layer.edot_ref

        # Gauss-Newton Hessian: H ≈ (2/N) · J^T · J, where
        # J[i,k] = ∂σ_JC_i/∂δ_k is the Jacobian of the JC prediction w.r.t.
        # the unconstrained delta parameters.  Always PSD, numerically
        # stable, and independent of whether δ* is a stationary point of
        # the profile loss.
        #
        # Fixed parameters (ParameterLayer.fixed_params) are excluded from
        # the Jacobian: the layer's forward substitutes their exact value
        # with zero gradient to δ, so perturbing them here would fabricate
        # curvature the training never saw.  The Hessian / covariance /
        # correlation are computed on the FREE subspace and expanded back
        # to the full parameter set with SE = 0 and flag "fixed".
        model = self.parameter_layer.model
        ctx = self.parameter_layer.ctx
        param_names = list(self.parameter_layer.param_names)
        p = len(param_names)

        fixed_mask_t = getattr(self.parameter_layer, "fixed_mask", None)
        if fixed_mask_t is not None:
            fixed_np = fixed_mask_t.detach().cpu().numpy().astype(bool)
        else:
            fixed_np = np.zeros(p, dtype=bool)
        free_idx = np.flatnonzero(~fixed_np)

        # Exact θ values for the fixed entries (via the layer's own
        # where-override), in float64 for the Jacobian evaluation.
        with torch.no_grad():
            theta_full = self.parameter_layer._bounded_params().cpu().double()

        if len(free_idx) == 0:
            # Every parameter fixed — no free subspace, no curvature to
            # estimate.  SE = 0 by fiat; profile loss still reported.
            with torch.no_grad():
                sigma_model_star = self.parameter_layer(eps, edot, Tstar)
                L_star = torch.mean((target - sigma_model_star) ** 2).item()
            return {
                "standard_errors": {n_: 0.0 for n_ in param_names},
                "covariance_matrix": np.zeros((p, p)),
                "correlation_matrix": np.eye(p),
                "robust_correlation_matrix": np.eye(p),
                "standard_errors_curvature": {n_: 0.0 for n_ in param_names},
                "covariance_matrix_curvature": np.zeros((p, p)),
                "uncertainty_basis": "iid_curvature",
                "n_clusters": 0,
                "cluster_se_inflation": {n_: 1.0 for n_ in param_names},
                "hessian_rank": 0,
                "hessian_eigvals": [],
                "profile_loss": L_star,
                "identifiability_flags": {n_: "fixed" for n_ in param_names},
                "identifiability_flag_m": (
                    "fixed" if "m" in param_names else "unidentifiable"
                ),
            }

        delta_star = (
            self.parameter_layer.delta.data[free_idx.tolist()]
            .cpu().double().clone().requires_grad_(True)
        )
        theta_min_free = theta_min[free_idx.tolist()]
        theta_max_free = theta_max[free_idx.tolist()]

        # Model-aware Jacobian: theta keyed by the resolved model's parameter
        # names, evaluated through its differentiable backend (JC or ZA), so
        # the Hessian/SE/correlation are computed over the right parameter set.
        # Inputs are pre-clamped (eps_safe/edot_safe/Tstar_safe) for second-
        # derivative stability; the backend re-clamps but the tighter floors
        # here dominate.
        def predict_fn(d_free):
            theta_free = (
                theta_min_free
                + (theta_max_free - theta_min_free) * torch.sigmoid(d_free)
            )
            theta = {}
            j = 0
            for i, name in enumerate(param_names):
                if fixed_np[i]:
                    theta[name] = theta_full[i]
                else:
                    theta[name] = theta_free[j]
                    j += 1
            return model.stress_torch(theta, eps_safe, edot_safe, Tstar_safe, ctx)

        # Forward-mode: one jvp per free parameter yields one Jacobian
        # COLUMN, so cost scales with p (4-7) instead of the N reverse
        # passes torch.autograd.functional.jacobian would take.  On
        # SS316_001 this is 0.8 s over all 256 830 points against 14 s
        # over a 20 000-point subsample.  The primal comes back free,
        # giving the residuals the sandwich needs on exactly these rows.
        p_free_cols = delta_star.shape[0]
        try:
            cols = []
            pred_h: torch.Tensor | None = None
            for k in range(p_free_cols):
                basis = torch.zeros_like(delta_star)
                basis[k] = 1.0
                primal, tangent = torch.autograd.functional.jvp(
                    predict_fn, delta_star, basis,
                )
                if pred_h is None:
                    pred_h = primal.detach()
                cols.append(tangent.detach())
            J = torch.stack(cols, dim=1).numpy()
            resid_h = (pred_h - target_cpu).numpy()
        except (RuntimeError, ValueError) as e:
            logger.warning(f"Jacobian computation failed: {e}", exc_info=True)
            return self._empty_result(reason=f"jacobian_failed: {e}")

        if np.any(np.isnan(J)) or np.any(np.isinf(J)):
            logger.warning(
                "Jacobian contains NaN/Inf. Returning empty result."
            )
            return self._empty_result(reason="jacobian_nan_inf")

        N_h = J.shape[0]
        H = (2.0 / N_h) * (J.T @ J)

        # Profile loss at optimum (full data, on original device)
        with torch.no_grad():
            sigma_model_star = self.parameter_layer(eps, edot, Tstar)
            L_star = torch.mean((target - sigma_model_star) ** 2).item()

        # Variance estimate.  The textbook nonlinear-least-squares
        # covariance is Cov = s²·(JᵀJ)⁻¹ with s² = SSR/(N − p).  H here is
        # the Gauss-Newton Hessian of the MEAN loss, H = (2/N)·JᵀJ, and
        # L_star is likewise a mean, so expressing the same covariance
        # through H carries a factor 2:
        #     (JᵀJ)⁻¹ = (2/N)·H⁻¹   and   SSR = N·L_star
        #     => Cov = [2·L_star/(N − p)]·H⁻¹
        # Dropping that 2 understates every SE by √2.  Because H is a mean
        # Hessian it estimates the full-data curvature even when the
        # Jacobian was subsampled, so no N_h correction belongs here.
        p_free = len(free_idx)  # trainable parameters (model-driven, minus fixed)
        dof = max(n_pts - p_free, 1)
        s2 = 2.0 * L_star / dof

        # Covariance = s² · H⁻¹ on the free subspace.  For unidentifiable
        # directions (near-null eigenvalues of J^T J), naive pinv crushes SE
        # to zero — the opposite of the desired signal.  Apply ridge
        # regularization proportional to the largest eigenvalue so null
        # directions become large finite SEs that loudly flag the
        # unidentifiability.
        eigvals = np.linalg.eigvalsh(H)          # ascending, all ≥ 0 for PSD H
        lam_max = float(eigvals[-1])
        ridge = self.RIDGE_RCOND * lam_max
        rank = int(np.sum(eigvals > ridge))
        try:
            H_inv = np.linalg.inv(H + ridge * np.eye(p_free))
        except np.linalg.LinAlgError:
            logger.warning("Ridge-regularized Hessian still singular — using pinv")
            H_inv = np.linalg.pinv(H + ridge * np.eye(p_free))
        Cov_free = s2 * H_inv

        # Cluster-robust sandwich.  The curvature covariance above spends
        # one degree of freedom per SAMPLE; the independent experimental
        # unit is the TEST (see module docstring for the measured
        # autocorrelation + shared-misfit evidence).  Bread (JᵀJ)⁻¹,
        # meat Σ_k g_k g_kᵀ over per-test summed scores g_k = Jₖᵀ rₖ.
        #
        # Note this is scale-invariant under subsampling — the bread
        # picks up 1/f twice and the meat f² — so it stays valid if the
        # MAX_HESSIAN_PTS guard ever trips.
        Cov_rob_free: np.ndarray | None = None
        n_clusters = 0
        if cluster_np is not None:
            labels = np.unique(cluster_np)
            n_clusters = int(labels.size)
            if n_clusters < self.MIN_CLUSTERS:
                logger.warning(
                    "Only %d distinct test(s) in cluster_ids (need >= %d) — "
                    "reporting the i.i.d. curvature SE, which is "
                    "overconfident on autocorrelated SHPB data.",
                    n_clusters, self.MIN_CLUSTERS,
                )
                n_clusters = 0
            else:
                JtJ = J.T @ J
                ridge_J = self.RIDGE_RCOND * float(
                    np.linalg.eigvalsh(JtJ)[-1]
                )
                bread = np.linalg.inv(JtJ + ridge_J * np.eye(p_free))
                scores = np.empty((n_clusters, p_free))
                for row, label in enumerate(labels):
                    sel = cluster_np == label
                    scores[row] = J[sel].T @ resid_h[sel]
                meat = scores.T @ scores
                # Stata-style finite-sample correction: G/(G-1) for the
                # cluster count, (N-1)/(N-p) for the parameter count.
                n_rows = J.shape[0]
                c_fs = (n_clusters / (n_clusters - 1.0)) * (
                    (n_rows - 1.0) / max(n_rows - p_free, 1)
                )
                Cov_rob_free = c_fs * (bread @ meat @ bread)
                if n_clusters < self.CLUSTER_WARN_THRESHOLD:
                    logger.info(
                        "Cluster-robust SE from only G=%d tests: the "
                        "sandwich is downward-biased at small G — pair it "
                        "with t(%d) critical values, not 1.96.",
                        n_clusters, n_clusters - 1,
                    )

        if rank < p_free:
            logger.info(
                f"Gauss-Newton H rank-deficient: rank={rank}/{p_free}, "
                f"eigvals={eigvals}, λ_max={lam_max:.3e}. "
                f"Unidentifiable directions will show large SE."
            )

        # Map SE from δ-space to θ-space via chain rule:
        # ∂θ/∂δ = (θ_max - θ_min) · σ(δ) · (1 - σ(δ))
        sig_vals = torch.sigmoid(self.parameter_layer.delta).detach().cpu().numpy()
        theta_min_np = self.parameter_layer.theta_min.cpu().numpy()
        theta_max_np = self.parameter_layer.theta_max.cpu().numpy()
        jacobian = (theta_max_np - theta_min_np) * sig_vals * (1.0 - sig_vals)
        chain_free = np.abs(jacobian[free_idx])

        def _se_and_corr(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """θ-space SE + correlation from a free-subspace δ covariance."""
            diag = np.diag(cov)
            se = np.sqrt(np.maximum(diag, 0.0)) * chain_free
            scale = np.sqrt(np.maximum(diag, 1e-20))
            corr = cov / np.outer(scale, scale)
            np.fill_diagonal(corr, 1.0)
            return se, corr

        # Curvature basis — always computed: it carries the
        # identifiability signal and the demoted i.i.d. bar.
        se_curv_free, R_free = _se_and_corr(Cov_free)

        if Cov_rob_free is not None:
            se_theta_free, R_rob_free = _se_and_corr(Cov_rob_free)
            Cov_reported = Cov_rob_free
            basis = "cluster_robust"
        else:
            se_theta_free, R_rob_free = se_curv_free, R_free
            Cov_reported = Cov_free
            basis = "iid_curvature"

        # Expand back to the full parameter set: SE 0 / zero covariance
        # rows / identity correlation for fixed entries — held by fiat,
        # they carry no statistical uncertainty and no coupling.
        se_theta = np.zeros(p)
        se_theta[free_idx] = se_theta_free
        se_curv = np.zeros(p)
        se_curv[free_idx] = se_curv_free
        Cov = np.zeros((p, p))
        Cov[np.ix_(free_idx, free_idx)] = Cov_reported
        Cov_curv = np.zeros((p, p))
        Cov_curv[np.ix_(free_idx, free_idx)] = Cov_free
        R = np.eye(p)
        R[np.ix_(free_idx, free_idx)] = R_free
        R_rob = np.eye(p)
        R_rob[np.ix_(free_idx, free_idx)] = R_rob_free

        standard_errors = {name: float(se_theta[i]) for i, name in enumerate(param_names)}
        standard_errors_curvature = {
            name: float(se_curv[i]) for i, name in enumerate(param_names)
        }
        # Per-parameter robust/curvature ratio — how badly the i.i.d.
        # formula understates the bar.  1.0 for fixed params (both 0).
        cluster_se_inflation = {
            name: (
                float(se_theta[i] / se_curv[i]) if se_curv[i] > 0.0 else 1.0
            )
            for i, name in enumerate(param_names)
        }

        # Per-parameter identifiability flags (generalises the old m-only
        # flag).  A parameter is "unidentifiable" when highly correlated with
        # any other (collinear direction), "prior_dominated" when pinned
        # outside the sigmoid corridor (the bound, not the data, set it), else
        # "identified".  For Zerilli-Armstrong this surfaces the C3/C4
        # collinearity (and the μ=const C1/C5 degeneracy), not just m.
        # Computed on the free subspace; fixed parameters are flagged
        # "fixed" (user-authored, not a data-identifiability statement).
        free_names = [param_names[i] for i in free_idx]
        identifiability_flags = _per_param_flags(
            R_free, sig_vals[free_idx], free_names,
            corr_threshold=self.M_UNIDENTIFIABLE_CORR,
            corridor_low=corridor_low, corridor_high=corridor_high,
        )
        for i, name in enumerate(param_names):
            if fixed_np[i]:
                identifiability_flags[name] = "fixed"
        # Back-compat: the JC m-flag is the m entry (absent for ZA-BCC).
        flag_m = identifiability_flags.get("m", "unidentifiable")

        logger.info(
            f"Gauss-Newton H: rank={rank}/{p_free}, cond={np.linalg.cond(H):.2e}, "
            f"diag={np.diag(H)}, "
            f"fixed={[param_names[i] for i in np.flatnonzero(fixed_np)] or None}, "
            f"basis={basis}, G={n_clusters}, "
            f"SE(θ)={[f'{v:.4f}' for v in se_theta]}, "
            f"SE_curvature(θ)={[f'{v:.4f}' for v in se_curv]}"
        )

        return {
            "standard_errors": standard_errors,
            "covariance_matrix": Cov,
            "correlation_matrix": R,
            "robust_correlation_matrix": R_rob,
            "standard_errors_curvature": standard_errors_curvature,
            "covariance_matrix_curvature": Cov_curv,
            "uncertainty_basis": basis,
            "n_clusters": n_clusters,
            "cluster_se_inflation": cluster_se_inflation,
            "hessian_rank": rank,
            "hessian_eigvals": eigvals.tolist(),
            "profile_loss": L_star,
            "identifiability_flags": identifiability_flags,
            "identifiability_flag_m": flag_m,
        }

    def _empty_result(self, reason: str = "unknown") -> UncertaintyResult:
        """Return a NaN-filled result dict for failed Jacobian paths.

        Preserves the full :class:`UncertaintyResult` key set so
        consumers don't need ``KeyError`` guards; the ``failed`` +
        ``failure_reason`` keys signal the failure mode
        (``jacobian_failed: <exc>`` or ``jacobian_nan_inf``).  Sized to the
        active model's parameter set (5 for JC, 6/7 for ZA).
        """
        names = tuple(self.parameter_layer.param_names)
        p = len(names)
        return {
            "standard_errors": {n: float("nan") for n in names},
            "covariance_matrix": np.full((p, p), float("nan")),
            "correlation_matrix": np.full((p, p), float("nan")),
            "robust_correlation_matrix": np.full((p, p), float("nan")),
            "standard_errors_curvature": {n: float("nan") for n in names},
            "covariance_matrix_curvature": np.full((p, p), float("nan")),
            "uncertainty_basis": "failed",
            "n_clusters": 0,
            "cluster_se_inflation": {n: float("nan") for n in names},
            "hessian_rank": 0,
            "hessian_eigvals": [],
            "profile_loss": float("nan"),
            "identifiability_flags": {n: "unidentifiable" for n in names},
            "identifiability_flag_m": "unidentifiable",
            "failed": True,
            "failure_reason": reason,
        }
