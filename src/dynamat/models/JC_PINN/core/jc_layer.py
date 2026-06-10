"""Differentiable Johnson-Cook constitutive layer with sigmoid-bounded parameters.

Role
----
Wraps the standard Johnson-Cook (JC) flow-stress equation in a torch
module so its 5 parameters are *trainable* via backpropagation while
remaining bounded inside their physical ranges (set by the loader's
:class:`CalibrationDataset.jc_bounds`).  The trainer optimizes 5 raw
unconstrained parameters δ ∈ ℝ⁵; a logistic sigmoid maps them onto
the bounded θ corridor::

    θ = θ_min + (θ_max − θ_min) · σ(δ)

JC equation (standard rate term)::

    σ_JC = (A + B·ε^n) · (1 + C·ln(ε̇/ε̇₀)) · (1 − T*^m)

Outputs are positive flow stress in MPa.  Inputs are SI unitless or
in kept-from-data units (strain dimensionless, strain rate per
second, T* dimensionless homologous temperature).

Ontology Terms
--------------
None directly — the bounds-individual URI lives upstream on
:class:`CalibrationDataset.jc_bounds`; this layer only consumes the
already-resolved ``(min, max)`` floats.  Trained δ values are
serialized as :class:`qudt:QuantityValue` BNodes by
:mod:`dynamat.models.calibration_io.ttl_writer` after training.

Related Modules
---------------
- :mod:`dynamat.models.JC_PINN.core.training` — instantiates this layer
  with bounds from the calibration dataset.
- :mod:`dynamat.models.JC_PINN.core.losses` —
  :func:`compute_bound_penalty` consumes :attr:`delta` (passed in by
  the trainer) to enforce the soft-wall corridor.
- :mod:`dynamat.models.JC_PINN.assessment.uncertainty` — Hessian-based
  SE computation differentiates this layer's prediction w.r.t. δ.

Public API
----------
- :class:`JCParameterLayer`
"""

import math

import torch
import torch.nn as nn

# Numerical floor on |edot| before the log — prevents log(0) without
# flattening sub-reference rates (the old clamp-to-edot_ref behavior).
_EDOT_FLOOR = 1e-3

# Lower clamp on the JC rate factor (1 + C·ln(edot/edot_ref)) so it can
# never go <= 0 for rates far below the reference rate.
_RATE_FACTOR_FLOOR = 0.05


class JCParameterLayer(nn.Module):
    """Differentiable Johnson-Cook equation with sigmoid-bounded parameters.

    Parameters
    ----------
    bounds : dict[str, tuple[float, float]]
        Mapping parameter name to ``(min, max)`` tuple.  Keys must
        cover all 5 parameter names: ``A``, ``B``, ``n``, ``C``, ``m``.
    edot_ref : float, default 1.0
        Reference strain rate ε̇₀ (per second).  The rate term
        evaluates ``ln(|ε̇| / ε̇₀)``; rates below ε̇₀ are NOT
        flattened — they produce a genuine sub-unity rate factor,
        floored at :data:`_RATE_FACTOR_FLOOR` so the JC product never
        receives a non-positive factor.  Comes from the bounds card's
        ``dyn:hasReferenceStrainRate`` via
        ``CalibrationDataset.edot_ref`` (1.0 = quasi-static
        convention when the card has no annotation).
    init_params : dict[str, float] or None, default None
        Optional warm-start: maps parameter name → physical θ value.
        Each provided key is inverted through the sigmoid mapping to
        recover the corresponding δ.  Missing keys fall back to
        midpoint (``δ=0`` → ``sigmoid=0.5``), so partial dicts are
        accepted.  θ values outside the configured bounds raise
        ``ValueError``.  Mutually exclusive with ``random_init``.
    random_init : bool, default False
        If True, sample ``sigmoid(δ) ~ U(0, 1)`` (clamped to
        ``[1e-7, 1-1e-7]`` to avoid ``logit`` blow-up at the
        boundaries) and invert to produce a random δ vector.
        Respects the current torch RNG state, so an ensemble seeded
        via ``torch.manual_seed(...)`` upstream gets a different
        deterministic init per seed.  Mutually exclusive with
        ``init_params``.

    Attributes
    ----------
    PARAM_NAMES : tuple[str, ...]
        Class constant ``("A", "B", "n", "C", "m")`` — the canonical
        ordering used everywhere downstream (writers, assessors,
        Hessian SE).
    theta_min, theta_max : torch.Tensor
        Length-5 buffers (not trainable) holding the bounds.
    delta : torch.nn.Parameter
        Length-5 unconstrained tensor; ``sigmoid(delta)`` maps onto
        ``[0, 1]`` and then linearly into ``[theta_min, theta_max]``.
        Three init modes (see ``init_params`` / ``random_init``
        parameters above): midpoint (default), warm-start, or random
        within bounds.

    Raises
    ------
    ValueError
        If both ``init_params`` and ``random_init`` are provided,
        or if any ``init_params`` value is outside the corresponding
        ``bounds`` entry.

    Notes
    -----
    Three numerical safety clamps protect against degenerate inputs:

    - ``eps_safe = clamp(eps, min=1e-10)`` — prevents
      ``pow(0, fractional_n)`` undefined behavior.
    - ``edot_safe = clamp(|edot|, min=_EDOT_FLOOR)`` — numerical floor
      (``1e-3`` /s) on |ε̇| before the log, preventing ``log(0)``.
      Deliberately NOT clamped to ε̇₀: with a dynamic-convention
      reference rate (e.g. 2000 /s for SS316) a clamp-to-ε̇₀ would
      flatten every point below the reference and erase the low-rate
      group's lever arm on C.
    - ``rate = clamp(1 + C·ln(ε̇/ε̇₀), min=_RATE_FACTOR_FLOOR)`` —
      lower clamp (``0.05``) on the rate factor so the JC product
      never receives a zero or negative factor at extreme low rate /
      high C combinations.
    - ``Tstar_safe = clamp(Tstar, min=0, max=1-1e-7)`` — prevents
      ``pow(1, m) = 1`` exactly, which would zero out the thermal
      term and break the chain rule for the Hessian SE computation.

    These clamps make the layer robust to upstream sign-convention
    bugs (e.g. negative eps from a flipped reflected pulse).
    """

    PARAM_NAMES = ("A", "B", "n", "C", "m")

    def __init__(
        self,
        bounds: dict[str, tuple[float, float]],
        edot_ref: float = 1.0,
        init_params: dict[str, float] | None = None,
        random_init: bool = False,
    ) -> None:
        super().__init__()
        if init_params is not None and random_init:
            raise ValueError(
                "init_params and random_init are mutually exclusive — "
                "warm-start from known parameter values OR randomly sample "
                "within bounds, not both"
            )

        self.edot_ref = edot_ref

        # Store bounds as buffers (not trainable)
        mins = torch.tensor([bounds[p][0] for p in self.PARAM_NAMES], dtype=torch.float32)
        maxs = torch.tensor([bounds[p][1] for p in self.PARAM_NAMES], dtype=torch.float32)
        self.register_buffer("theta_min", mins)
        self.register_buffer("theta_max", maxs)

        # Initialize raw unconstrained parameters δ via one of three modes
        self.delta = nn.Parameter(
            self._init_delta(bounds, init_params, random_init)
        )

    @classmethod
    def _init_delta(
        cls,
        bounds: dict[str, tuple[float, float]],
        init_params: dict[str, float] | None,
        random_init: bool,
    ) -> torch.Tensor:
        """Compute the initial δ vector for one of three modes.

        Selection order: ``random_init`` → ``init_params`` → midpoint
        (the mutual-exclusion check in ``__init__`` guarantees at most
        one of the first two is active).

        Parameters
        ----------
        bounds : dict[str, tuple[float, float]]
            Per-parameter ``(min, max)`` from the caller; used both
            to validate ``init_params`` values and as the inversion
            target.
        init_params : dict[str, float] or None
            User-supplied θ values (partial dict allowed; missing
            keys fall back to midpoint).
        random_init : bool
            Sample ``sigmoid(δ) ~ U(0, 1)`` if True.

        Returns
        -------
        torch.Tensor
            Length-5 float32 tensor.
        """
        if random_init:
            # Sample sigmoid(δ) ~ U(0, 1) (clamped to avoid logit ±inf)
            u = torch.rand(5).clamp_(1e-7, 1.0 - 1e-7)
            return torch.logit(u)

        if init_params is not None:
            delta_vals: list[float] = []
            for name in cls.PARAM_NAMES:
                if name not in init_params:
                    # Partial dict — fall back to midpoint for this param
                    delta_vals.append(0.0)
                    continue
                theta = float(init_params[name])
                lo, hi = bounds[name]
                if not (lo <= theta <= hi):
                    raise ValueError(
                        f"init_params[{name!r}]={theta} outside bounds "
                        f"[{lo}, {hi}]"
                    )
                # θ = lo + (hi - lo) · sigmoid(δ)  →  δ = logit((θ-lo)/(hi-lo))
                sig = (theta - lo) / (hi - lo)
                sig = max(min(sig, 1.0 - 1e-7), 1e-7)
                delta_vals.append(math.log(sig / (1.0 - sig)))
            return torch.tensor(delta_vals, dtype=torch.float32)

        # Default: midpoint — sigmoid(0) = 0.5 → θ at midpoint of each bound
        return torch.zeros(5)

    def _bounded_params(self) -> torch.Tensor:
        """Map δ → θ via sigmoid."""
        return self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(self.delta)

    def forward(self, eps: torch.Tensor, edot: torch.Tensor,
                Tstar: torch.Tensor) -> torch.Tensor:
        """Evaluate the standard JC equation.

        Parameters
        ----------
        eps : torch.Tensor
            True strain, shape ``(N,)``.  Clamped to ``min=1e-10``
            internally for the ``ε^n`` term.
        edot : torch.Tensor
            True strain rate (per second), shape ``(N,)``.
            ``|edot|`` is taken before the log and floored at
            :data:`_EDOT_FLOOR`; rates below ``edot_ref`` reduce the
            rate factor (down to :data:`_RATE_FACTOR_FLOOR`) rather
            than being clamped up.
        Tstar : torch.Tensor
            Homologous temperature ``T* = (T - T_room) / (T_melt -
            T_room)``, shape ``(N,)``.  Clamped to ``[0, 1−1e-7]``.

        Returns
        -------
        torch.Tensor
            JC flow stress in MPa, shape ``(N,)``.  Always positive
            (the three product factors are constructed to be
            non-negative under the clamped inputs).
        """
        theta = self._bounded_params()
        A, B, n, C, m = theta[0], theta[1], theta[2], theta[3], theta[4]

        # Strain hardening: (A + B·ε^n)
        # Clamp eps to avoid numerical issues with fractional exponents
        eps_safe = torch.clamp(eps, min=1e-10)
        hardening = A + B * torch.pow(eps_safe, n)

        # Rate sensitivity: (1 + C·ln(ε̇/ε̇₀)), floored so the factor
        # stays positive for rates far below the reference rate.
        edot_safe = torch.clamp(torch.abs(edot), min=_EDOT_FLOOR)
        rate = torch.clamp(
            1.0 + C * torch.log(edot_safe / self.edot_ref),
            min=_RATE_FACTOR_FLOOR,
        )

        # Thermal softening: (1 − T*^m)
        Tstar_safe = torch.clamp(Tstar, min=0.0, max=1.0 - 1e-7)
        thermal = 1.0 - torch.pow(Tstar_safe, m)

        return hardening * rate * thermal

    def get_params(self) -> dict[str, float]:
        """Return current bounded parameter values keyed by name.

        Returns
        -------
        dict[str, float]
            ``{name: theta_value}`` for each of A, B, n, C, m.
        """
        theta = self._bounded_params().detach().cpu()
        return {name: float(theta[i]) for i, name in enumerate(self.PARAM_NAMES)}

    def get_raw(self) -> dict[str, float]:
        """Return raw (unbounded) δ values keyed by name.

        Useful for diagnostics — the trainer tracks ``δ`` evolution
        across epochs in the gradient/health CSVs.

        Returns
        -------
        dict[str, float]
            ``{name: delta_value}`` for each of A, B, n, C, m.
        """
        d = self.delta.detach().cpu()
        return {name: float(d[i]) for i, name in enumerate(self.PARAM_NAMES)}

    def get_sigmoid_values(self) -> dict[str, float]:
        """Return ``sigmoid(δ)`` values keyed by name.

        Healthy training keeps these in the configured
        :attr:`TrainingConfig.sigmoid_corridor` (default
        ``(0.10, 0.90)``) for all 5 parameters — values outside that
        band signal a parameter pinned at its bound (likely a
        bound-widening or identifiability concern).  Same band the
        soft-wall penalty in
        :func:`~dynamat.models.JC_PINN.core.losses.compute_bound_penalty`
        uses, so "penalty active" and "convergence refused" agree
        exactly.

        Returns
        -------
        dict[str, float]
            ``{name: sigmoid(delta)}`` for each of A, B, n, C, m.
        """
        s = torch.sigmoid(self.delta).detach().cpu()
        return {name: float(s[i]) for i, name in enumerate(self.PARAM_NAMES)}
