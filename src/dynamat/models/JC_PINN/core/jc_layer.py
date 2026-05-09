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
:mod:`dynamat.models.JC_PINN.io.ttl_writer` after training.

Related Modules
---------------
- :mod:`dynamat.models.JC_PINN.core.training` — instantiates this layer
  with bounds from the calibration dataset.
- :mod:`dynamat.models.JC_PINN.core.losses` —
  :func:`compute_bound_penalty` reads ``self.delta`` directly to
  enforce the soft-wall corridor.
- :mod:`dynamat.models.JC_PINN.assessment.uncertainty` — Hessian-based
  SE computation differentiates this layer's prediction w.r.t. δ.

Public API
----------
- :class:`JCParameterLayer`
"""

import torch
import torch.nn as nn


class JCParameterLayer(nn.Module):
    """Differentiable Johnson-Cook equation with sigmoid-bounded parameters.

    Parameters
    ----------
    bounds : dict[str, tuple[float, float]]
        Mapping parameter name to ``(min, max)`` tuple.  Keys must
        cover all 5 parameter names: ``A``, ``B``, ``n``, ``C``, ``m``.
    edot_ref : float, default 1.0
        Reference strain rate ε̇₀ (per second).  The rate term
        evaluates ``ln(|ε̇| / ε̇₀)``; values of |ε̇| below ε̇₀ are
        clamped to ε̇₀ before the log so the rate factor never
        contributes a negative or NaN value to the JC product.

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
        Initialized to zeros → sigmoid(0)=0.5 → midpoint of every
        parameter's range.

    Notes
    -----
    Three numerical safety clamps protect against degenerate inputs:

    - ``eps_safe = clamp(eps, min=1e-10)`` — prevents
      ``pow(0, fractional_n)`` undefined behavior.
    - ``edot_safe = clamp(|edot|, min=edot_ref)`` — keeps the rate
      term non-negative (and real-valued) when |ε̇| < ε̇₀.
    - ``Tstar_safe = clamp(Tstar, min=0, max=1-1e-7)`` — prevents
      ``pow(1, m) = 1`` exactly, which would zero out the thermal
      term and break the chain rule for the Hessian SE computation.

    These clamps make the layer robust to upstream sign-convention
    bugs (e.g. negative eps from a flipped reflected pulse).
    """

    PARAM_NAMES = ("A", "B", "n", "C", "m")

    def __init__(self, bounds: dict[str, tuple[float, float]],
                 edot_ref: float = 1.0):
        super().__init__()
        self.edot_ref = edot_ref

        # Store bounds as buffers (not trainable)
        mins = torch.tensor([bounds[p][0] for p in self.PARAM_NAMES], dtype=torch.float32)
        maxs = torch.tensor([bounds[p][1] for p in self.PARAM_NAMES], dtype=torch.float32)
        self.register_buffer("theta_min", mins)
        self.register_buffer("theta_max", maxs)

        # Raw unconstrained parameters δ — initialized at 0 → sigmoid(0)=0.5 → midpoint
        self.delta = nn.Parameter(torch.zeros(5))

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
            ``|edot|`` is taken before the log; values below
            ``edot_ref`` are clamped up.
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

        # Rate sensitivity: (1 + C·ln(ε̇/ε̇₀))
        edot_safe = torch.clamp(torch.abs(edot), min=self.edot_ref)
        rate = 1.0 + C * torch.log(edot_safe / self.edot_ref)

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

        Healthy training keeps these in ``[0.05, 0.95]`` for all 5
        parameters — values outside that band signal a parameter
        pinned at its bound (likely a bound-widening or
        identifiability concern).  The trainer's convergence check
        consults this and the soft-wall penalty in
        :func:`~dynamat.models.JC_PINN.core.losses.compute_bound_penalty`
        actively discourages drift outside ``[0.10, 0.90]``.

        Returns
        -------
        dict[str, float]
            ``{name: sigmoid(delta)}`` for each of A, B, n, C, m.
        """
        s = torch.sigmoid(self.delta).detach().cpu()
        return {name: float(s[i]) for i, name in enumerate(self.PARAM_NAMES)}
