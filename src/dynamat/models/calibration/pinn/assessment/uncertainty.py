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
"""

import logging
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

from ..core.parameter_layer import _EDOT_FLOOR, _RATE_FACTOR_FLOOR

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.core.parameter_layer import ParameterLayer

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
    hessian_rank: int
    hessian_eigvals: list[float]
    profile_loss: float
    identifiability_flags: dict[str, str]
    identifiability_flag_m: str
    failed: bool
    failure_reason: str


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

    #: Subsample cap for the Jacobian computation.  Curvature
    #: estimation converges with a few thousand samples; further
    #: points cost memory + time without changing the result.
    MAX_HESSIAN_PTS: int = 20000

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
        parameter_layer: "ParameterLayer",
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

        Returns
        -------
        UncertaintyResult
            TypedDict with keys:

            - ``standard_errors`` — ``{A: SE, B: SE, n: SE, C: SE,
              m: SE}`` in θ-space.
            - ``covariance_matrix`` — ``(5, 5)`` ndarray.
            - ``correlation_matrix`` — ``(5, 5)`` ndarray.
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

        # Subsample for Hessian efficiency (full data not needed for curvature)
        if n_pts > self.MAX_HESSIAN_PTS:
            idx = self._rng.choice(n_pts, self.MAX_HESSIAN_PTS, replace=False)
            idx.sort()
            eps_h = eps[idx]
            edot_h = edot[idx]
            Tstar_h = Tstar[idx]
            target_h = target[idx]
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

        try:
            J = torch.autograd.functional.jacobian(predict_fn, delta_star)
            J = J.detach().numpy()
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

        if rank < p_free:
            logger.info(
                f"Gauss-Newton H rank-deficient: rank={rank}/{p_free}, "
                f"eigvals={eigvals}, λ_max={lam_max:.3e}. "
                f"Unidentifiable directions will show large SE."
            )

        # Standard errors (all PSD → non-negative by construction; floor as safety)
        diag_cov = np.diag(Cov_free)
        se_raw = np.sqrt(np.maximum(diag_cov, 0.0))

        # Map SE from δ-space to θ-space via chain rule:
        # ∂θ/∂δ = (θ_max - θ_min) · σ(δ) · (1 - σ(δ))
        sig_vals = torch.sigmoid(self.parameter_layer.delta).detach().cpu().numpy()
        theta_min_np = self.parameter_layer.theta_min.cpu().numpy()
        theta_max_np = self.parameter_layer.theta_max.cpu().numpy()
        jacobian = (theta_max_np - theta_min_np) * sig_vals * (1.0 - sig_vals)

        se_theta_free = se_raw * np.abs(jacobian[free_idx])

        # Correlation matrix on the free subspace
        diag_se = np.sqrt(np.maximum(diag_cov, 1e-20))
        R_free = Cov_free / np.outer(diag_se, diag_se)
        np.fill_diagonal(R_free, 1.0)

        # Expand back to the full parameter set: SE 0 / zero covariance
        # rows / identity correlation for fixed entries — held by fiat,
        # they carry no statistical uncertainty and no coupling.
        se_theta = np.zeros(p)
        se_theta[free_idx] = se_theta_free
        Cov = np.zeros((p, p))
        Cov[np.ix_(free_idx, free_idx)] = Cov_free
        R = np.eye(p)
        R[np.ix_(free_idx, free_idx)] = R_free

        standard_errors = {name: float(se_theta[i]) for i, name in enumerate(param_names)}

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
            f"SE(θ)={[f'{v:.4f}' for v in se_theta]}"
        )

        return {
            "standard_errors": standard_errors,
            "covariance_matrix": Cov,
            "correlation_matrix": R,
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
            "hessian_rank": 0,
            "hessian_eigvals": [],
            "profile_loss": float("nan"),
            "identifiability_flags": {n: "unidentifiable" for n in names},
            "identifiability_flag_m": "unidentifiable",
            "failed": True,
            "failure_reason": reason,
        }
