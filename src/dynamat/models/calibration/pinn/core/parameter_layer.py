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

The equation and its numerical guards live once in
:func:`dynamat.models.constitutive.johnson_cook.jc_stress_torch`;
:meth:`ParameterLayer.forward` only maps δ → bounded θ and delegates
there, so this layer and the Fit numpy path stay in lock-step.

Outputs are positive flow stress in MPa.  Inputs are SI unitless or
in kept-from-data units (strain dimensionless, strain rate per
second, T* dimensionless homologous temperature).

Ontology Terms
--------------
None directly — the bounds-individual URI lives upstream on
:class:`CalibrationDataset.jc_bounds`; this layer only consumes the
already-resolved ``(min, max)`` floats.  Trained δ values are
serialized as :class:`qudt:QuantityValue` BNodes by
:mod:`dynamat.models.calibration.io.ttl_writer` after training.

Related Modules
---------------
- :mod:`dynamat.models.constitutive.johnson_cook` — single-source JC
  equation; :meth:`forward` delegates to its torch backend.
- :mod:`dynamat.models.calibration.pinn.core.training` — instantiates this layer
  with bounds from the calibration dataset.
- :mod:`dynamat.models.calibration.pinn.core.losses` —
  :func:`compute_bound_penalty` consumes :attr:`delta` (passed in by
  the trainer) to enforce the soft-wall corridor.
- :mod:`dynamat.models.calibration.pinn.assessment.uncertainty` — Hessian-based
  SE computation differentiates this layer's prediction w.r.t. δ.

Public API
----------
- :class:`ParameterLayer`
"""

import math

import torch
import torch.nn as nn

# Single-source JC equation + numerical-guard constants.  The constants
# are re-exported here (assessment.uncertainty and the layer tests import
# _EDOT_FLOOR / _RATE_FACTOR_FLOOR from this module).
from dynamat.models.constitutive import (
    JOHNSON_COOK,
    ConstitutiveModel,
    ModelContext,
)
from dynamat.models.constitutive.johnson_cook import (
    _EDOT_FLOOR,  # noqa: F401  (re-exported for back-compat)
    _RATE_FACTOR_FLOOR,  # noqa: F401  (re-exported for back-compat)
)


class ParameterLayer(nn.Module):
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
    model : ConstitutiveModel, default JOHNSON_COOK
        The model whose ``param_names`` drive the δ length/ordering and
        whose ``stress_torch`` :meth:`forward` delegates to.  Defaults to
        Johnson-Cook (``param_names == PARAM_NAMES``); pass a
        Zerilli-Armstrong FCC/BCC descriptor for the ZA branches.
    ctx : ModelContext or None, default None
        Scalar evaluation context handed to ``model.stress_torch``.  When
        ``None`` a ``ModelContext(edot_ref=edot_ref)`` is built (the
        Johnson-Cook path).  Zerilli-Armstrong callers pass a ``ctx``
        carrying ``T_room`` / ``T_melt`` / ``mu_coeffs``.
    fixed_params : dict[str, float] or None, default None
        Parameters held **fixed** at the given physical θ value for the
        lifetime of the layer — model-agnostic (keys validated against
        ``model.param_names``).  Fixed entries are exact at the layer's
        float32 storage precision: the forward pass substitutes the
        stored value via ``torch.where`` (bypassing the sigmoid
        mapping's rounding, so the value is bit-stable across every
        epoch) and a gradient hook zeroes their δ components, so no
        consumer — stress losses, bound penalty, or anything else
        differentiating ``delta`` — can move them.  Values must lie inside the corresponding ``bounds``
        entry.  Takes precedence over ``init_params`` / ``random_init``
        for the fixed subset.  See :meth:`set_fixed_params`.

    Attributes
    ----------
    PARAM_NAMES : tuple[str, ...]
        Class constant ``("A", "B", "n", "C", "m")`` — the Johnson-Cook
        parameter ordering (back-compat).  The *active* parameter set is
        the instance attribute :attr:`param_names` (``== PARAM_NAMES`` for
        Johnson-Cook; the ZA names for a ZA model).
    param_names : tuple[str, ...]
        The active model's parameter names (from ``model.param_names``).
    model : ConstitutiveModel
        The resolved model whose stress backend :meth:`forward` calls.
    ctx : ModelContext
        The evaluation context passed to every stress call.
    theta_min, theta_max : torch.Tensor
        Length-``len(param_names)`` buffers (not trainable) holding the bounds.
    delta : torch.nn.Parameter
        Length-5 unconstrained tensor; ``sigmoid(delta)`` maps onto
        ``[0, 1]`` and then linearly into ``[theta_min, theta_max]``.
        Three init modes (see ``init_params`` / ``random_init``
        parameters above): midpoint (default), warm-start, or random
        within bounds.
    fixed_mask : torch.Tensor
        Length-``len(param_names)`` boolean buffer (non-persistent —
        NOT part of ``state_dict``); True where the parameter is fixed.
        Checkpoint round-trips carry the fixed set as the plain-dict
        :attr:`fixed_params` payload attribute instead (mirrors the
        ``edot_ref`` attribute convention), reapplied via
        :meth:`set_fixed_params` after ``load_state_dict``.
    fixed_theta : torch.Tensor
        Length-``len(param_names)`` float buffer (non-persistent)
        holding the exact fixed θ values (0 where free).
    fixed_params : dict[str, float]
        The fixed-parameter mapping as provided (empty dict = all
        trainable).  Serialized into the checkpoint payload by the
        trainer.

    Raises
    ------
    ValueError
        If both ``init_params`` and ``random_init`` are provided,
        if any ``init_params`` value is outside the corresponding
        ``bounds`` entry, or if ``fixed_params`` carries an unknown
        name / non-finite value / out-of-bounds value (see
        :meth:`set_fixed_params`).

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
        model: ConstitutiveModel = JOHNSON_COOK,
        ctx: ModelContext | None = None,
        fixed_params: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        if init_params is not None and random_init:
            raise ValueError(
                "init_params and random_init are mutually exclusive — "
                "warm-start from known parameter values OR randomly sample "
                "within bounds, not both"
            )

        # Model-driven parameter set + stress backend.  Johnson-Cook is the
        # default (param_names == PARAM_NAMES); Zerilli-Armstrong FCC/BCC
        # pass model= + a ctx carrying T_room/T_melt/mu_coeffs.
        self.model = model
        self.param_names = tuple(model.param_names)
        self.ctx = ctx if ctx is not None else ModelContext(edot_ref=edot_ref)
        # Back-compat scalar attribute (checkpoint + diagnostics read it).
        self.edot_ref = self.ctx.edot_ref

        # Store bounds as buffers (not trainable)
        mins = torch.tensor([bounds[p][0] for p in self.param_names], dtype=torch.float32)
        maxs = torch.tensor([bounds[p][1] for p in self.param_names], dtype=torch.float32)
        self.register_buffer("theta_min", mins)
        self.register_buffer("theta_max", maxs)

        # Initialize raw unconstrained parameters δ via one of three modes
        self.delta = nn.Parameter(
            self._init_delta(self.param_names, bounds, init_params, random_init)
        )

        # Fixed-parameter machinery.  The buffers are non-persistent —
        # checkpoints carry the fixed set as the plain ``fixed_params``
        # dict in the trainer payload (edot_ref convention) so old
        # checkpoints reload unchanged and load_state_dict never sees
        # the buffers.  The gradient hook is registered once and reads
        # the current mask at call time; load_state_dict / .to(device)
        # both preserve the Parameter object, so the hook survives.
        n = len(self.param_names)
        self.register_buffer(
            "fixed_mask", torch.zeros(n, dtype=torch.bool), persistent=False,
        )
        self.register_buffer(
            "fixed_theta", torch.zeros(n, dtype=torch.float32), persistent=False,
        )
        self.fixed_params: dict[str, float] = {}
        self._has_fixed = False
        self.delta.register_hook(self._mask_fixed_grad)
        if fixed_params:
            self.set_fixed_params(fixed_params)

    def set_fixed_params(self, fixed_params: dict[str, float] | None) -> None:
        """Fix (or re-fix) a subset of parameters at exact θ values.

        Rewrites the fixed mask/value buffers from ``fixed_params`` and
        pins each fixed entry's δ at the matching sigmoid position, so
        :meth:`get_raw` / :meth:`get_sigmoid_values` report where the
        fixed value sits in its corridor.  Passing ``None`` or an empty
        dict clears every fixed entry (the δ values keep their last
        state and resume training).

        Called by the constructor when ``fixed_params`` is provided,
        and by :func:`~dynamat.models.calibration.pinn.forward.checkpoint.load_constitutive_model`
        *after* ``load_state_dict`` — construction there uses dummy
        bounds, so validation must run against the restored ones.

        Parameters
        ----------
        fixed_params : dict[str, float] or None
            Mapping parameter name → fixed physical θ value.  Names
            must belong to ``model.param_names``; values must be finite
            and inside the layer's ``[theta_min, theta_max]`` corridor.

        Raises
        ------
        ValueError
            On an unknown parameter name, a non-finite value, or a
            value outside the layer's bounds.
        """
        fixed = {k: float(v) for k, v in (fixed_params or {}).items()}
        n = len(self.param_names)
        mask = torch.zeros(n, dtype=torch.bool)
        vals = torch.zeros(n, dtype=torch.float32)
        for name, value in fixed.items():
            if name not in self.param_names:
                raise ValueError(
                    f"fixed_params key {name!r} is not a parameter of the "
                    f"active model; expected one of {self.param_names}"
                )
            if not math.isfinite(value):
                raise ValueError(
                    f"fixed_params[{name!r}]={value} must be finite"
                )
            i = self.param_names.index(name)
            lo, hi = float(self.theta_min[i]), float(self.theta_max[i])
            if not (lo <= value <= hi):
                raise ValueError(
                    f"fixed_params[{name!r}]={value} outside bounds "
                    f"[{lo}, {hi}]"
                )
            mask[i] = True
            vals[i] = value
            # Pin δ at the fixed value's sigmoid position — diagnostics
            # (corridor plots, health CSVs) then show the true location
            # even though the forward pass reads fixed_theta exactly.
            sig = (value - lo) / (hi - lo) if hi > lo else 0.5
            sig = max(min(sig, 1.0 - 1e-7), 1e-7)
            with torch.no_grad():
                self.delta[i] = math.log(sig / (1.0 - sig))
        self.fixed_mask.copy_(mask.to(self.fixed_mask.device))
        self.fixed_theta.copy_(vals.to(self.fixed_theta.device))
        self.fixed_params = fixed
        self._has_fixed = bool(fixed)

    def _mask_fixed_grad(self, grad: torch.Tensor) -> torch.Tensor:
        """Gradient hook on ``delta``: zero the fixed components.

        Guarantees fixed parameters never move regardless of which loss
        differentiates ``delta`` (stress path, bound penalty, or any
        future consumer).  No-op while nothing is fixed.
        """
        if self._has_fixed:
            return grad.masked_fill(self.fixed_mask, 0.0)
        return grad

    @property
    def free_delta(self) -> torch.Tensor:
        """View of ``delta`` restricted to trainable (non-fixed) entries.

        Gradient flows back to the free components only.  Consumers
        that penalize δ directly (the trainer's bound penalty) use this
        so a parameter fixed near a bound does not contribute a
        constant penalty offset.
        """
        if self._has_fixed:
            return self.delta[~self.fixed_mask]
        return self.delta

    @staticmethod
    def _init_delta(
        param_names: tuple[str, ...],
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
        param_names : tuple[str, ...]
            The model's parameter names (drives the δ length + ordering).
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
            Length-``len(param_names)`` float32 tensor.
        """
        n = len(param_names)
        if random_init:
            # Sample sigmoid(δ) ~ U(0, 1) (clamped to avoid logit ±inf)
            u = torch.rand(n).clamp_(1e-7, 1.0 - 1e-7)
            return torch.logit(u)

        if init_params is not None:
            delta_vals: list[float] = []
            for name in param_names:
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
        return torch.zeros(n)

    def _bounded_params(self) -> torch.Tensor:
        """Map δ → θ via sigmoid; substitute exact values for fixed entries."""
        theta = self.theta_min + (self.theta_max - self.theta_min) * torch.sigmoid(self.delta)
        if self._has_fixed:
            # torch.where blocks the gradient to δ on fixed entries and
            # returns the stored value exactly (no sigmoid rounding).
            theta = torch.where(self.fixed_mask, self.fixed_theta, theta)
        return theta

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
        theta_by_name = {
            name: theta[i] for i, name in enumerate(self.param_names)
        }
        return self.model.stress_torch(theta_by_name, eps, edot, Tstar, self.ctx)

    def get_params(self) -> dict[str, float]:
        """Return current bounded parameter values keyed by name.

        Returns
        -------
        dict[str, float]
            ``{name: theta_value}`` for each of A, B, n, C, m.
        """
        theta = self._bounded_params().detach().cpu()
        return {name: float(theta[i]) for i, name in enumerate(self.param_names)}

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
        return {name: float(d[i]) for i, name in enumerate(self.param_names)}

    def get_sigmoid_values(self) -> dict[str, float]:
        """Return ``sigmoid(δ)`` values keyed by name.

        Healthy training keeps these in the configured
        :attr:`TrainingConfig.sigmoid_corridor` (default
        ``(0.10, 0.90)``) for all 5 parameters — values outside that
        band signal a parameter pinned at its bound (likely a
        bound-widening or identifiability concern).  Same band the
        soft-wall penalty in
        :func:`~dynamat.models.calibration.pinn.core.losses.compute_bound_penalty`
        uses, so "penalty active" and "convergence refused" agree
        exactly.

        Returns
        -------
        dict[str, float]
            ``{name: sigmoid(delta)}`` for each of A, B, n, C, m.
        """
        s = torch.sigmoid(self.delta).detach().cpu()
        return {name: float(s[i]) for i, name in enumerate(self.param_names)}
