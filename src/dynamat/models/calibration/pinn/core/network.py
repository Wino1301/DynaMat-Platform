"""PINN neural network: maps (ε, ε̇, T*) → σ̂ (always positive).

Role
----
Provides the data-driven half of the PINN — a separable-backbone neural
network that approximates flow stress as a function of strain, strain
rate, and homologous temperature.  Architecture::

    σ̂ = output_act( f_ε(ε) × f_rate(ε̇) × f_temp(T*) + δ(ε, ε̇, T*) )

Each 1D branch (``f_ε``, ``f_rate``, ``f_temp``) consumes a single
normalized scalar and outputs a positive factor via softplus.  Because
each branch sees its variable's full range across all tests, the
network can generalize to unseen (ε, ε̇, T*) combinations far better
than a monolithic 3-input MLP — the key advantage when training data
is on-trajectory only.

The optional coupling network δ captures non-separable deviations
(e.g. strain-rate–temperature interaction) where data supports them.
Its output is unconstrained (signed); the final ``output_activation``
(typically ``softplus``) ensures the sum is non-negative regardless.

Ontology Terms
--------------
None directly — the network's architecture parameters are serialized
on the :class:`dyn:PINNHyperparameterConfig` blank node by
:mod:`dynamat.models.calibration.io.ttl_writer` after training, and
predictions feed assessment / surface CSVs via downstream consumers.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — instantiates with
  ``cfg.branch_dims`` / ``cfg.coupling_dims`` / ``cfg.activation`` /
  ``cfg.output_activation`` from :class:`TrainingConfig`.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`load_constitutive_model` reconstructs this network from a
  ``.pt`` checkpoint.
- :mod:`dynamat.models.calibration.pinn.forward.solver` — uses the network
  inside scipy ODE RHS for forward predictions (perf hotspot — see
  ``forward/README.md``).
- :mod:`dynamat.models.calibration.pinn.assessment.surfaces` — uses the
  activation-stat hooks for diagnostic CSVs.

Public API
----------
- :class:`SeparableNetwork`
"""

import math

import torch
import torch.nn as nn


# ======================================================================
# Shared helpers
# ======================================================================

_ACT_MAP = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU}
_OUT_ACT_MAP = {"softplus": nn.Softplus, "relu": nn.ReLU}


def _compute_norm_buffers(eps_range, edot_range, Tstar_range, device):
    """Return ``(mins, ranges)`` tensors for input normalization.

    Strain rate is log-transformed before normalization so the network
    sees a near-uniform distribution across orders-of-magnitude rate
    variation (typical SHPB datasets span 500-3000 /s).
    """
    log_edot_min = math.log(max(edot_range[0], 1.0))
    log_edot_max = math.log(max(edot_range[1], 1.0 + 1e-8))
    mins = torch.tensor(
        [eps_range[0], log_edot_min, Tstar_range[0]],
        dtype=torch.float32, device=device,
    )
    ranges = torch.tensor([
        max(eps_range[1] - eps_range[0], 1e-8),
        max(log_edot_max - log_edot_min, 1e-8),
        max(Tstar_range[1] - Tstar_range[0], 1e-8),
    ], dtype=torch.float32, device=device)
    return mins, ranges


def _normalize_inputs(eps, edot, Tstar, input_min, input_range):
    """Log-scale ε̇, stack inputs, and normalize to ~[0,1]."""
    log_edot = torch.log(torch.clamp(torch.abs(edot), min=1.0))
    x = torch.stack([eps, log_edot, Tstar], dim=-1)  # (N, 3)
    if input_min is not None:
        x = (x - input_min) / input_range
    return x


def _build_sequential(in_dim, hidden_dims, act_cls, out_dim=1,
                       out_act_cls=None):
    """Build a Sequential stack: ``Linear-Act-...-Linear[-OutAct]``."""
    layers: list = []
    d = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(d, h))
        layers.append(act_cls())
        d = h
    layers.append(nn.Linear(d, out_dim))
    if out_act_cls is not None:
        layers.append(out_act_cls())
    return nn.Sequential(*layers)


def _register_act_hooks(sequential, stats_list, hooks_list, tag_offset=0,
                        enabled=None):
    """Register activation-stat hooks on every activation layer in a Sequential.

    Each forward pass appends a per-layer dict to ``stats_list`` with
    keys ``layer_idx``, ``act_mean``, ``act_std``, ``frac_saturated``.
    Hook handles are accumulated in ``hooks_list`` so the trainer can
    remove them later.  Used by the trainer's network-health logging.

    ``enabled`` is an optional predicate consulted at the top of every
    hook invocation.  Each captured stat costs a ``.item()`` — a blocking
    GPU sync *mid-forward*, which drains the pipeline once per activation
    layer.  The trainer only reads these stats on log epochs, so it
    passes a predicate that is false the rest of the time; skipping the
    capture then costs one predicate call instead of three syncs.  When
    ``None``, every forward captures (the standalone / test default).
    """
    layer_idx = tag_offset
    for module in sequential:
        if isinstance(module, (nn.Tanh, nn.ReLU, nn.SiLU, nn.Softplus)):
            tag = layer_idx
            layer_idx += 1

            def hook_fn(mod, inp, out, _tag=tag):
                if enabled is not None and not enabled():
                    return
                with torch.no_grad():
                    vals = out.detach()
                    # correction=0 (population std, divisor N instead
                    # of N-1) avoids torch's "degrees of freedom <= 0"
                    # warning when the hook fires on a singleton — the
                    # final-output softplus on each branch produces a
                    # (batch, 1) tensor, so any forward call with
                    # batch=1 lands here.  Activation stats are a
                    # monitoring number, so unbiased vs biased makes
                    # no difference for the downstream consumers.
                    stats_list.append({
                        "layer_idx": _tag,
                        "act_mean": vals.mean().item(),
                        "act_std": vals.std(correction=0).item(),
                        "frac_saturated": (vals.abs() > 0.95).float().mean().item(),
                    })

            hooks_list.append(module.register_forward_hook(hook_fn))
    return layer_idx


# ======================================================================
# SeparableNetwork — multiplicative backbone + coupling correction
# ======================================================================

class SeparableNetwork(nn.Module):
    """Separable-backbone network for constitutive-space stress prediction.

    Architecture::

        σ̂ = output_act( f_ε(ε) × f_rate(ε̇) × f_temp(T*) + δ(ε, ε̇, T*) )

    Each 1D branch (``f_ε``, ``f_rate``, ``f_temp``) is a small
    MLP that takes a single normalized scalar and outputs a positive
    factor via softplus.  The coupling network δ is a 3→1 MLP whose
    output is unconstrained.  The final ``output_activation``
    (typically softplus) enforces non-negativity on the combined
    sum.

    Parameters
    ----------
    branch_dims : tuple[int, ...], default (16, 16)
        Hidden-layer widths for each 1D branch.  Same shape applied
        to all three branches.  Default matches
        :attr:`TrainingConfig.branch_dims`.
    coupling_dims : tuple[int, ...] or None, default (16, 16)
        Hidden-layer widths for the 3→1 coupling network.  ``None``
        disables coupling — pure-separable mode.  Useful when data
        coverage doesn't support fitting cross-variable interactions.
    activation : str, default "silu"
        Hidden-layer activation; one of ``"tanh"``, ``"relu"``,
        ``"silu"``.  Matches :attr:`TrainingConfig.activation`.
    output_activation : str, default "softplus"
        Final positivity-enforcing activation; one of
        ``"softplus"``, ``"relu"``.
    anchor_branches : bool, default False
        Gauge-fix the backbone: :meth:`forward` divides ``f_rate`` by
        its value at ``anchor_edot_ref`` and ``f_temp`` by its value
        at ``T* = 0``, so both factors are exactly 1.0 at their
        reference points and the stress scale lives in ``f_eps``.
        Without it the three-way scale gauge parks every branch near
        the cube root of the stress level (~10 for ~1000 MPa).
    anchor_edot_ref : float or None, default None
        Rate (/s) the ``f_rate`` branch is anchored at.  Required when
        ``anchor_branches`` is ``True``; typically the dataset's
        ``edot_ref``.  A plain attribute (not a buffer) — persisted
        via the trainer's checkpoint payload, not ``state_dict``.

    Attributes
    ----------
    branch_eps, branch_edot, branch_Tstar : torch.nn.Sequential
        The three 1D branches.
    coupling : torch.nn.Sequential or None
        The 3→1 coupling network, or ``None`` when ``coupling_dims``
        was passed as ``None``.
    out_act : torch.nn.Module
        Instantiated final activation (e.g. :class:`nn.Softplus`).
    _input_min, _input_range : torch.Tensor or None
        Normalization buffers; set by :meth:`set_normalization` from
        the data bounding box.  Forward passes raise if these are
        not set.  Read them back through :meth:`get_normalization`
        rather than touching the buffers — the rate axis is stored
        in ``ln`` space, so the raw values are not the box that was
        passed in.

    Notes
    -----
    Strain rate input is log-transformed before normalization (see
    :func:`_normalize_inputs`) so multi-decade rate variation maps to
    a near-uniform input distribution.

    The activation-stat hook system is opt-in — call
    :meth:`register_activation_hooks` before training to enable
    ``frac_saturated`` tracking, then :meth:`remove_activation_hooks`
    when you're done (the trainer does both automatically).
    """

    def __init__(
        self,
        branch_dims: tuple[int, ...] = (16, 16),
        coupling_dims: tuple[int, ...] | None = (16, 16),
        activation: str = "silu",
        output_activation: str = "softplus",
        anchor_branches: bool = False,
        anchor_edot_ref: float | None = None,
    ):
        super().__init__()
        self.register_buffer("_input_min", None)
        self.register_buffer("_input_range", None)

        # Branch anchoring (gauge fixing).  When enabled, forward()
        # divides f_rate by its value at `anchor_edot_ref` and f_temp
        # by its value at T* = 0, so both are 1.0 at their reference
        # points and the stress scale lives entirely in f_eps.  Plain
        # attributes, not buffers — persisted through the checkpoint
        # payload like ParameterLayer.edot_ref, so old checkpoints
        # (which lack the keys) reload with anchoring off.
        self.anchor_branches = bool(anchor_branches)
        self.anchor_edot_ref = (
            float(anchor_edot_ref) if anchor_edot_ref is not None else None
        )
        if self.anchor_branches and self.anchor_edot_ref is None:
            raise ValueError(
                "anchor_branches=True requires anchor_edot_ref (the rate "
                "the f_rate branch is anchored at, typically the dataset's "
                "edot_ref)."
            )

        act = _ACT_MAP[activation]
        out_act = _OUT_ACT_MAP[output_activation]

        # 1D branches: scalar → softplus-positive factor
        self.branch_eps = _build_sequential(
            1, branch_dims, act, out_dim=1, out_act_cls=nn.Softplus,
        )
        self.branch_edot = _build_sequential(
            1, branch_dims, act, out_dim=1, out_act_cls=nn.Softplus,
        )
        self.branch_Tstar = _build_sequential(
            1, branch_dims, act, out_dim=1, out_act_cls=nn.Softplus,
        )

        # Coupling network: (ε, ε̇, T*) → raw correction scalar
        # When coupling_dims is None, pure separable model (no coupling)
        self.coupling = None
        if coupling_dims is not None:
            self.coupling = _build_sequential(
                3, coupling_dims, act, out_dim=1, out_act_cls=None,
            )

        # Final output activation
        self.out_act = out_act()

        self._activation_stats: list[dict[str, float]] = []
        self._hooks: list = []
        # Gate read by the forward hooks; see set_activation_capture.
        # Defaults on so a network used without the trainer's per-epoch
        # gating behaves exactly as it did before the gate existed.
        self._capture_activations: bool = True

    def set_normalization(self, eps_range, edot_range, Tstar_range) -> None:
        """Store input ranges as buffers for forward-pass normalization.

        Must be called before :meth:`forward`.  The trainer derives
        the three ranges from the data bounding box during
        ``_set_normalization``.

        Parameters
        ----------
        eps_range : tuple[float, float]
            ``(min, max)`` strain across the dataset.
        edot_range : tuple[float, float]
            ``(min, max)`` strain rate (per second).  Log-transformed
            internally; values below 1.0 are clamped up.
        Tstar_range : tuple[float, float]
            ``(min, max)`` homologous temperature.
        """
        device = next(self.parameters()).device
        mins, ranges = _compute_norm_buffers(eps_range, edot_range,
                                             Tstar_range, device)
        self.register_buffer("_input_min", mins)
        self.register_buffer("_input_range", ranges)

    def get_normalization(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Return the ``(ε, ε̇, T*)`` box this network normalizes over.

        Inverse of :meth:`set_normalization`, in the same units it
        accepts — the rate axis is stored in ``ln`` space internally
        and is exponentiated back to per-second here.

        What comes back is the *effective* box after
        :func:`_compute_norm_buffers` applied its clamps, not
        necessarily the tuple originally passed in: a rate lower
        bound below ``1.0`` reads back as ``1.0``, and a degenerate
        (zero-width) axis reads back with its ``1e-8`` floor.  For a
        network restored by
        :func:`~dynamat.models.calibration.pinn.forward.checkpoint.load_constitutive_model`
        this is the training domain recovered from the checkpoint —
        evaluating outside it extrapolates the branches beyond the
        range their inputs were scaled against.

        Returns
        -------
        tuple of tuple of float
            ``(eps_range, edot_range, Tstar_range)``, each a
            ``(min, max)`` pair.

        Raises
        ------
        RuntimeError
            If :meth:`set_normalization` has not been called.

        See Also
        --------
        set_normalization : Stores the box.
        """
        if self._input_min is None:
            raise RuntimeError(
                "SeparableNetwork.set_normalization() must be called before "
                "get_normalization(). Input ranges are not set."
            )
        lo = self._input_min.detach().cpu()
        hi = lo + self._input_range.detach().cpu()
        return (
            (float(lo[0]), float(hi[0])),
            (math.exp(float(lo[1])), math.exp(float(hi[1]))),
            (float(lo[2]), float(hi[2])),
        )

    def forward(self, eps, edot, Tstar) -> torch.Tensor:
        """Forward pass: ``(ε, ε̇, T*) → σ̂``.

        Computes the multiplicative backbone and additive coupling
        correction, then applies the output activation to ensure
        positivity.

        Parameters
        ----------
        eps, edot, Tstar : torch.Tensor
            Each shape ``(N,)``.  ``edot`` may carry either sign;
            normalization takes ``|edot|`` before the log.

        Returns
        -------
        torch.Tensor
            Predicted stress, shape ``(N,)``, always non-negative.

        Raises
        ------
        RuntimeError
            If :meth:`set_normalization` has not been called.
        """
        if self._input_min is None:
            raise RuntimeError(
                "SeparableNetwork.set_normalization() must be called before "
                "forward(). Input ranges are not set."
            )
        x = _normalize_inputs(eps, edot, Tstar,
                              self._input_min, self._input_range)

        # 1D branches — each receives a single normalized feature
        f_eps = self.branch_eps(x[..., 0:1]).squeeze(-1)       # (N,)
        f_edot = self.branch_edot(x[..., 1:2]).squeeze(-1)     # (N,)
        f_Tstar = self.branch_Tstar(x[..., 2:3]).squeeze(-1)   # (N,)

        # Gauge fixing: divide the rate / temperature factors by their
        # reference-point values so f_rate(edot_ref) = f_temp(0) = 1.
        # Gradients flow through numerator AND denominator, which is
        # exactly what kills the scale gauge direction — a uniform
        # rescaling of either branch leaves the anchored factor (and
        # hence the loss) unchanged.
        if self.anchor_branches:
            rate_anchor, temp_anchor = self._anchor_outputs()
            f_edot = f_edot / rate_anchor
            f_Tstar = f_Tstar / temp_anchor

        backbone = f_eps * f_edot * f_Tstar

        # Coupling correction (when enabled)
        if self.coupling is not None:
            delta = self.coupling(x).squeeze(-1)               # (N,)
            backbone = backbone + delta

        return self.out_act(backbone)

    # ------------------------------------------------------------------
    # Branch anchoring (gauge fixing)
    # ------------------------------------------------------------------

    def _anchor_outputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Branch outputs at the anchor points, differentiably.

        Evaluates ``branch_edot`` at the normalized coordinate of
        ``anchor_edot_ref`` and ``branch_Tstar`` at ``T* = 0``.  Runs
        inside the autograd graph — the division in :meth:`forward`
        must backpropagate through the anchors for the gauge direction
        to carry zero gradient.  Outputs are clamped to ``1e-6`` so a
        pathological near-zero softplus head cannot blow up the ratio.

        Note the singleton evaluations also fire any registered
        activation hooks; the hook system already tolerates
        ``batch=1`` calls (see :func:`_register_act_hooks`).
        """
        device = self._input_min.device
        ln_ref = math.log(max(self.anchor_edot_ref, 1.0))
        x_rate = (
            torch.tensor([[ln_ref]], dtype=torch.float32, device=device)
            - self._input_min[1]
        ) / self._input_range[1]
        x_temp = (
            torch.tensor([[0.0]], dtype=torch.float32, device=device)
            - self._input_min[2]
        ) / self._input_range[2]
        rate_anchor = self.branch_edot(x_rate).squeeze().clamp_min(1e-6)
        temp_anchor = self.branch_Tstar(x_temp).squeeze().clamp_min(1e-6)
        return rate_anchor, temp_anchor

    def branch_anchor_values(self) -> tuple[float, float] | None:
        """Current anchor divisors as floats, or ``None`` when unanchored.

        For diagnostic consumers (the assessment battery) that read the
        branch Sequentials directly and must divide raw ``f_rate`` /
        ``f_temp`` outputs by these values to reproduce the anchored
        factors :meth:`forward` uses.

        Returns
        -------
        tuple[float, float] or None
            ``(rate_anchor, temp_anchor)`` when ``anchor_branches`` is
            enabled; ``None`` otherwise.

        Raises
        ------
        RuntimeError
            If anchoring is enabled but :meth:`set_normalization` has
            not been called.
        """
        if not self.anchor_branches:
            return None
        if self._input_min is None:
            raise RuntimeError(
                "SeparableNetwork.set_normalization() must be called before "
                "branch_anchor_values()."
            )
        with torch.no_grad():
            rate_anchor, temp_anchor = self._anchor_outputs()
        return float(rate_anchor), float(temp_anchor)

    def temperature_branch_ratio(self) -> float:
        """``f_T`` at the top of the T* axis over ``f_T`` at its bottom.

        Read across the box the network normalizes over (normalized T*
        1 against 0), so it needs no strain or rate: ``f_T`` is a 1D
        branch.  Anchoring divides both ends by the same value, so the
        raw branch outputs give the same ratio.

        Thermal softening reads below 1 (Johnson-Cook with m = 1 over
        T* 0-0.15: 0.85).  At the end of Phase 1, which fits the data
        alone, every Al7075-T6 run read above 1.  The adiabatic T* of
        an SHPB test rises with its strain, so the data cannot say which
        branch carries hardening.  Above
        :data:`~dynamat.models.calibration.pinn.core.training.PHASE1_THERMAL_RATIO_LIMIT`
        the run almost always ends with delta carrying the stress.

        Returns
        -------
        float
            The ratio; NaN when ``f_T`` at the bottom of the axis is not
            positive, or either value is not finite.

        Raises
        ------
        RuntimeError
            If :meth:`set_normalization` has not been called.
        """
        if self._input_min is None:
            raise RuntimeError(
                "SeparableNetwork.set_normalization() must be called before "
                "temperature_branch_ratio()."
            )
        x = torch.tensor(
            [[0.0], [1.0]], dtype=self._input_min.dtype,
            device=self._input_min.device,
        )
        with torch.no_grad():
            lo, hi = (float(v) for v in self.branch_Tstar(x).squeeze(-1))
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0.0:
            return float("nan")
        return hi / lo

    # ------------------------------------------------------------------
    # Activation hooks
    # ------------------------------------------------------------------

    def _sub_networks(self):
        """Yield all active sub-networks (skips ``None`` coupling)."""
        yield self.branch_eps
        yield self.branch_edot
        yield self.branch_Tstar
        if self.coupling is not None:
            yield self.coupling

    def register_activation_hooks(self) -> None:
        """Register forward hooks on every activation layer.

        Stats are accumulated into ``self._activation_stats`` on each
        forward pass *while capture is enabled*; clear with
        :meth:`clear_activation_stats` and retrieve with
        :meth:`get_activation_stats`.  Removes any existing hooks first
        so the call is idempotent.

        Capture starts enabled — see :meth:`set_activation_capture` for
        the per-epoch gate the trainer drives.
        """
        self.remove_activation_hooks()
        offset = 0
        for seq in self._sub_networks():
            offset = _register_act_hooks(
                seq, self._activation_stats, self._hooks, tag_offset=offset,
                enabled=lambda: self._capture_activations,
            )

    def set_activation_capture(self, enabled: bool) -> None:
        """Enable or disable activation-stat capture in the forward hooks.

        Each captured layer costs three ``.item()`` calls, and every one
        is a blocking GPU sync in the middle of the forward pass.  On a
        network with ~30 activation layers that is ~90 pipeline drains
        per epoch, for numbers the trainer only reads on log epochs.
        Gating capture to those epochs removes the stalls without
        changing a single logged value.

        Disabling does not clear already-captured stats; pair with
        :meth:`clear_activation_stats` as the trainer does.
        """
        self._capture_activations = bool(enabled)

    def get_activation_stats(self) -> list[dict[str, float]]:
        """Return a snapshot copy of the accumulated activation stats."""
        return list(self._activation_stats)

    def clear_activation_stats(self) -> None:
        """Reset accumulated activation stats."""
        self._activation_stats.clear()

    def remove_activation_hooks(self) -> None:
        """Remove all registered hooks and clear accumulated stats."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._activation_stats.clear()

    def get_linear_layers(self) -> list[nn.Linear]:
        """Return all :class:`nn.Linear` layers across every sub-network.

        Used by the trainer's ``_snapshot_weight_norms`` for per-layer
        weight-norm tracking.  Callers that need to label each layer
        with its sub-network of origin should use
        :meth:`get_linear_layers_named` instead.
        """
        linears = []
        for seq in self._sub_networks():
            linears.extend(m for m in seq if isinstance(m, nn.Linear))
        return linears

    def get_linear_layers_named(self) -> list[tuple[str, str, nn.Linear]]:
        """Return ``(sub_network_tag, layer_local_name, Linear)`` triples.

        Yields the same Linears as :meth:`get_linear_layers`, but with
        unambiguous labels:

        - ``sub_network_tag`` ∈ ``{"branch_eps", "branch_edot",
          "branch_Tstar", "coupling"}`` — identifies which of the
          (up to four) sub-networks the Linear belongs to.  The
          coupling tag is omitted when ``coupling_dims=None``.
        - ``layer_local_name`` ∈ ``{"W1", "W2", ..., "Wout"}`` —
          1-indexed position within the sub-network's
          ``Linear-Act-...-Linear[-OutAct]`` stack, with the final
          Linear always named ``"Wout"``.

        Used by the trainer's per-layer gradient diagnostics
        (``logs/per_layer_gradient_norms.csv``) so each row carries
        an explicit sub-network label.

        Returns
        -------
        list[tuple[str, str, torch.nn.Linear]]
            One triple per Linear, in sub-network iteration order
            (``branch_eps``, ``branch_edot``, ``branch_Tstar``,
            optional ``coupling``).
        """
        result: list[tuple[str, str, nn.Linear]] = []
        named_seqs: list[tuple[str, nn.Sequential]] = [
            ("branch_eps", self.branch_eps),
            ("branch_edot", self.branch_edot),
            ("branch_Tstar", self.branch_Tstar),
        ]
        if self.coupling is not None:
            named_seqs.append(("coupling", self.coupling))

        for tag, seq in named_seqs:
            linears = [m for m in seq if isinstance(m, nn.Linear)]
            local_names = (
                [f"W{i+1}" for i in range(len(linears) - 1)] + ["Wout"]
            )
            for name, layer in zip(local_names, linears):
                result.append((tag, name, layer))
        return result
