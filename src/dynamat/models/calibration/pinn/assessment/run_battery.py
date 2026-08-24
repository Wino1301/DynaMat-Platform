"""Per-run diagnostic battery for a trained separable network.

Role
----
Headless numeric core behind the calibration wizard's per-run
diagnostics.  Every function here takes a trained
:class:`~dynamat.models.calibration.pinn.core.network.SeparableNetwork`
(plus caller-supplied evaluation grids) and returns plain
dictionaries — no Qt, no file writing, no plotting.  The wizard pages
(Branch Decomposition, Trajectory Probes, Forward Predictions) are thin
presenters over these results.

The battery answers six questions that the SS316 campaign
(``docs/SS316_PINN_CAMPAIGN.md`` §3) established as the minimum
description of a run's surface, given the architecture::

    sigma = out_act( f_eps(eps) * f_rate(edot) * f_temp(T*) + delta )

1. **Branch ratios** (:func:`branch_profiles`) — ``max/min`` of each
   1D branch swept over its own axis.  Ratios are computed over
   *caller-supplied* grids and the caller is expected to pass the
   **data** range, never the network's normalization box.  The box is
   built by the trainer from the full trace on all three axes, so its
   rate axis reaches down to 1 /s where no test lives; sweeping it
   reports pure extrapolation (campaign §3 measured ``f_rate`` at
   ×21838 over the box against ×1.134 over ``[220, 4736]`` for the
   same checkpoint).
2. **Coupling swing** (:func:`delta_swings`) — the three ratios
   describe only the separable part; ``delta`` carries real structure
   whenever coupling is enabled (±130 MPa on run 013).  A run summary
   without it is incomplete.
3. **Per-band rate monotonicity** (:func:`band_monotonicity`) —
   inverted level counts *with max depth in MPa* per strain band,
   because counts alone conflate 100 MPa defects with rounding-level
   ones.
4. **Counterfactual attribution** (:func:`counterfactual_attribution`)
   — freeze one component at its reference-rate value and re-test
   monotonicity; whichever freeze restores it names the carrier.
5. **Hardening attribution** (:func:`hardening_attribution`) —
   cumulative ln-gain of ``f_eps`` against ``f_temp`` along a
   trajectory, which surfaces the T\\*-leakage failure mode where the
   temperature branch carries the strain hardening.
6. **Saturation / dead capacity** (:func:`saturation_profile`) —
   per-layer fraction of hidden activations operating in the flat
   ``|out| > 0.95`` regime over the data range, plus constant-unit
   counts.  Separates "the branch could not express the feature"
   from "the loss landscape never asked it to": a branch running
   mostly saturated or carrying dead units says width / activation
   is binding; healthy occupancy rules capacity out as the
   constraint (added for the run-022 activation question).

Ontology Terms
--------------
None read or written.  The diagnostics are computed from ``.pt``
checkpoints and in-memory arrays; any RDF emission happens upstream in
:mod:`dynamat.models.calibration.io.ttl_writer`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.network` — the
  :class:`SeparableNetwork` every function here decomposes, and the
  source of the ``_normalize_inputs`` helper used to reach the
  individual branches (each branch consumes one normalized scalar).
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`load_constitutive_model` reconstructs the network + analytic
  parameter layer these functions accept.
- :mod:`dynamat.models.calibration.pinn.assessment.latch` — the
  log-side companion (``logs/epoch_metrics.csv`` parsing +
  ``best_data`` latch report); pairs with :func:`checkpoint_epochs`
  here to name which epoch each stage snapshot came from.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.branch_decomposition_page`
  and :mod:`....pages.manifold_probes_page` — the presenting wizard
  pages.

Public API
----------
- :func:`resolve_run_file`
- :func:`checkpoint_epochs`
- :func:`evaluate_components`
- :func:`branch_profiles`
- :func:`delta_swings`
- :func:`band_monotonicity`
- :func:`rate_spread`
- :func:`counterfactual_attribution`
- :func:`hardening_attribution`
- :func:`saturation_profile`
- :func:`model_comparison`
- :func:`corner_probes`
- :data:`DEFAULT_STRAIN_BANDS`
- :data:`DEFAULT_REFERENCE_RATE`
- :data:`CHECKPOINT_FILENAMES`
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

# Private by name, intra-package by scope: each 1D branch consumes a
# single *normalized* scalar, so reaching a branch in isolation means
# reproducing the exact normalization the forward pass applies (the
# rate axis is log-transformed before scaling).  Re-implementing it
# here would be a second source of truth for the one transform that
# must agree with training.
from ..core.network import _normalize_inputs

if TYPE_CHECKING:
    from ..core.network import SeparableNetwork

logger = logging.getLogger(__name__)


#: Strain bands used for per-band monotonicity + attribution reporting.
#: The campaign's inversions cluster at low strain, so the bands are
#: fine below 0.10 and coarse above it; the open upper band absorbs
#: whatever maximum strain the caller's curves reach.
DEFAULT_STRAIN_BANDS: tuple[tuple[float, float], ...] = (
    (0.0, 0.05),
    (0.05, 0.10),
    (0.10, 0.20),
    (0.20, math.inf),
)

#: Rate (/s) whose component values are frozen in the counterfactual
#: tests.  2000 /s sits mid-envelope for SHPB campaigns and is the
#: rate the campaign's decomposition used.
DEFAULT_REFERENCE_RATE = 2000.0

#: Stress difference (MPa) below which a decrease across rates is
#: numerical noise rather than an inversion.  float32 network output
#: at ~1000 MPa carries ~1e-4 MPa of representation error.
_MONOTONE_TOL_MPA = 1e-3

#: Strain below which a ``f_temp`` ln-gain exceeding the ``f_eps``
#: ln-gain is reported as T*-leakage.  Hardening below 5% strain is
#: the strain branch's job; T* varies by <1% of its range there.
_LEAKAGE_STRAIN_CUTOFF = 0.05

#: |activation output| above which a hidden unit counts as saturated.
#: Matches the trainer's ``frac_saturated`` hook convention
#: (``core.network._register_act_hooks``) so battery and training-log
#: numbers are comparable.  Meaningful for tanh (output in [-1, 1]);
#: for relu/silu the magnitude test is not a saturation measure — the
#: constant-unit count is the activation-agnostic readout.
_SATURATION_TOL = 0.95

#: Output range (max - min over the sweep) below which a hidden unit
#: is constant — dead capacity, since a constant contributes nothing
#: the next layer's bias couldn't.  Catches both all-points-saturated
#: same-sign units (range ~0 at +/-1) and zero-weight units (range ~0
#: near tanh(bias)); a sign-flipping saturated unit (range ~2) is a
#: step feature, not dead, and is deliberately not counted.
_CONSTANT_UNIT_RANGE = 0.05

#: Per-axis point cap for the coupling saturation mesh.  The coupling
#: network needs a 3D sweep; 24^3 = 13824 points bounds memory while
#: sampling the box densely enough for occupancy statistics.
_SATURATION_MESH_AXIS_POINTS = 24

#: Hidden activation classes probed by :func:`saturation_profile` —
#: the classes ``core.network._ACT_MAP`` can instantiate.  Each
#: branch's softplus *output* head is deliberately excluded: it is a
#: single unit whose job is positivity, not capacity.
_HIDDEN_ACT_TYPES = (nn.Tanh, nn.ReLU, nn.SiLU)

#: Checkpoint stage tag -> unprefixed filename, in training order with
#: the "best" selection snapshots last.  Callers resolve each through
#: :func:`resolve_run_file` because finalized runs carry a
#: ``<run_name>_`` prefix while freshly trained temp trees do not.
#: ``best_clean`` (phase-3 rate-monotone latch) exists only on runs
#: trained after its introduction AND whose phase 3 ever probed clean —
#: consumers already tolerate absent files.
CHECKPOINT_FILENAMES: tuple[tuple[str, str], ...] = (
    ("phase1_end", "checkpoint_phase1_end.pt"),
    ("phase2_mid", "checkpoint_phase2_mid.pt"),
    ("phase3_start", "checkpoint_phase3_start.pt"),
    ("final", "checkpoint_final.pt"),
    ("best_data", "checkpoint_best_data.pt"),
    ("best_phys", "checkpoint_best_phys.pt"),
    ("best_clean", "checkpoint_best_clean.pt"),
)


# ======================================================================
# Result payloads
# ======================================================================

class ComponentFields(TypedDict):
    """Per-point decomposition of the network's forward pass."""

    f_eps: np.ndarray
    f_rate: np.ndarray
    f_temp: np.ndarray
    delta: np.ndarray
    backbone: np.ndarray
    sigma: np.ndarray


class BranchProfile(TypedDict):
    """One branch swept over its own axis."""

    grid: np.ndarray
    values: np.ndarray
    minimum: float
    maximum: float
    ratio: float
    monotone: bool


class BranchProfiles(TypedDict):
    """The three 1D branches, each over a caller-supplied data range."""

    eps: BranchProfile
    rate: BranchProfile
    temp: BranchProfile


class DeltaSwingRow(TypedDict):
    """Coupling output across rates at one fixed strain."""

    strain: float
    deltas: tuple[float, ...]
    swing_mpa: float


class DeltaSwings(TypedDict):
    """Coupling swing table, or the pure-separable no-op."""

    coupling_enabled: bool
    rates: tuple[float, ...]
    rows: list[DeltaSwingRow]
    max_swing_mpa: float


class BandMonotonicity(TypedDict):
    """Rate-monotonicity verdict over one strain band."""

    band: tuple[float, float]
    levels: int
    inverted: int
    max_depth_mpa: float
    max_depth_strain: float | None


class RateSpread(TypedDict):
    """Stress ordering across the rate sweep at one strain."""

    strain: float
    rate_lo: float
    rate_hi: float
    sigma_lo: float
    sigma_hi: float
    pct_change: float
    ordered: bool
    first_inversion_rate: float | None


class BandAttribution(TypedDict):
    """Counterfactual attribution of inversions over one strain band."""

    band: tuple[float, float]
    levels: int
    inverted: int
    restored_by_tstar: int
    restored_by_delta: int
    restored_by_rate: int
    carrier: str | None


class HardeningRow(TypedDict):
    """One point on the hardening-attribution trajectory."""

    strain: float
    sigma_mpa: float
    f_eps: float
    f_temp: float
    ln_gain_eps: float
    ln_gain_temp: float


class HardeningAttribution(TypedDict):
    """Cumulative branch ln-gains along a fixed-rate trajectory."""

    rate: float
    rows: list[HardeningRow]
    leakage: bool
    leakage_strain: float | None


class LayerSaturation(TypedDict):
    """Occupancy stats for one hidden activation layer."""

    layer: int
    units: int
    frac_saturated: float
    constant_units: int


class SubNetworkSaturation(TypedDict):
    """Per-layer + aggregated occupancy for one sub-network."""

    layers: list[LayerSaturation]
    units: int
    frac_saturated: float
    constant_units: int


class SaturationProfile(TypedDict):
    """Hidden-unit occupancy for the three branches + optional coupling."""

    saturation_tol: float
    constant_range: float
    eps: SubNetworkSaturation
    rate: SubNetworkSaturation
    temp: SubNetworkSaturation
    coupling: SubNetworkSaturation | None


class ComparisonRow(TypedDict):
    """Network vs analytic model at one ``(eps, rate, T*)`` point."""

    strain: float
    rate: float
    tstar: float
    sigma_nn: float
    sigma_model: float
    abs_diff_mpa: float


# ======================================================================
# Run-folder helpers
# ======================================================================

def resolve_run_file(run_dir: Path | str, basename: str) -> Path | None:
    """Locate a top-level run artefact that may carry the run-name prefix.

    Finalized runs are prefix-renamed to ``<run_name>_<basename>``;
    freshly trained temp trees still carry the bare ``<basename>``.
    Both forms resolve, prefixed first.

    Parameters
    ----------
    run_dir : pathlib.Path or str
        Run folder to search (not recursive).
    basename : str
        Unprefixed file name, e.g. ``"checkpoint_final.pt"``.

    Returns
    -------
    pathlib.Path or None
        First match, or ``None`` when neither form exists.

    Notes
    -----
    Mirrors
    :func:`dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader.resolve_run_artefact`
    without importing the GUI package — the assessment layer must stay
    importable headless.
    """
    root = Path(run_dir)
    prefixed = root / f"{root.name}_{basename}"
    if prefixed.is_file():
        return prefixed
    bare = root / basename
    if bare.is_file():
        return bare
    return None


def checkpoint_epochs(
    run_dir: Path | str,
    stages: Sequence[tuple[str, str]] = CHECKPOINT_FILENAMES,
    *,
    device: str = "cpu",
) -> dict[str, int | None]:
    """Read the stored ``epoch`` of each stage checkpoint in a run folder.

    A run is many networks: ``best_data`` latches wherever the raw data
    loss bottoms, which under the gated window is mid-Phase-2, before
    the physics weights are ramped (campaign §3, §4.6).  Naming the
    epoch beside each stage is what makes a mid-curriculum latch
    visible without opening the logs.

    Parameters
    ----------
    run_dir : pathlib.Path or str
        Run folder holding the ``.pt`` files.
    stages : sequence of (str, str), default :data:`CHECKPOINT_FILENAMES`
        ``(stage_tag, filename)`` pairs to probe.
    device : str, default "cpu"
        ``map_location`` handed to :func:`torch.load`.

    Returns
    -------
    dict[str, int | None]
        Stage tag -> stored epoch.  ``None`` when the file is absent,
        unreadable, or carries no ``epoch`` key.
    """
    epochs: dict[str, int | None] = {}
    for tag, filename in stages:
        path = resolve_run_file(run_dir, filename)
        if path is None:
            epochs[tag] = None
            continue
        try:
            payload = torch.load(path, map_location=device, weights_only=False)
            value = payload.get("epoch")
            epochs[tag] = int(value) if value is not None else None
        except Exception as exc:
            logger.debug("Could not read epoch from %s: %s", path, exc)
            epochs[tag] = None
    return epochs


# ======================================================================
# Component decomposition
# ======================================================================

def _device(network) -> torch.device:
    """Device the network's parameters live on (``cpu`` when empty)."""
    try:
        return next(network.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _tensor(values: np.ndarray, device: torch.device) -> torch.Tensor:
    """1D float32 tensor on ``device`` from a numpy array."""
    return torch.as_tensor(
        np.ascontiguousarray(values, dtype=np.float32), device=device,
    )


def _numpy(tensor: torch.Tensor, shape: tuple[int, ...]) -> np.ndarray:
    """Detach a tensor to a float64 numpy array of ``shape``."""
    return tensor.detach().cpu().numpy().astype(np.float64).reshape(shape)


def evaluate_components(
    network: "SeparableNetwork",
    eps: npt.ArrayLike,
    rate: npt.ArrayLike,
    tstar: npt.ArrayLike,
) -> ComponentFields:
    """Decompose the forward pass into its four components.

    The three inputs are broadcast against each other, so a scalar
    rate against a strain grid works without the caller tiling.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network with normalization already set (i.e. loaded
        from a checkpoint, or trained in-process).
    eps, rate, tstar : array_like
        Strain, strain rate (/s), homologous temperature.  Mutually
        broadcastable.

    Returns
    -------
    ComponentFields
        ``f_eps`` / ``f_rate`` / ``f_temp`` / ``delta`` / ``backbone``
        (the product of the three branches) / ``sigma`` (the output
        activation applied to ``backbone + delta``), each with the
        broadcast shape.  ``delta`` is all-zero when the network is
        pure separable.

    Raises
    ------
    RuntimeError
        If the network has no normalization buffers.
    """
    if getattr(network, "_input_min", None) is None:
        raise RuntimeError(
            "SeparableNetwork.set_normalization() must be called before "
            "evaluate_components(); load the network from a checkpoint."
        )
    eps_a, rate_a, tstar_a = np.broadcast_arrays(
        np.asarray(eps, dtype=np.float64),
        np.asarray(rate, dtype=np.float64),
        np.asarray(tstar, dtype=np.float64),
    )
    shape = eps_a.shape
    device = _device(network)
    e = _tensor(eps_a.ravel(), device)
    r = _tensor(rate_a.ravel(), device)
    t = _tensor(tstar_a.ravel(), device)

    with torch.no_grad():
        x = _normalize_inputs(e, r, t, network._input_min, network._input_range)
        f_eps = network.branch_eps(x[..., 0:1]).squeeze(-1)
        f_rate = network.branch_edot(x[..., 1:2]).squeeze(-1)
        f_temp = network.branch_Tstar(x[..., 2:3]).squeeze(-1)
        # Anchored (gauge-fixed) networks divide the rate / temperature
        # factors by their reference-point values in forward(); mirror
        # that here or the reconstructed sigma disagrees with the
        # network's own output.
        if getattr(network, "anchor_branches", False):
            rate_anchor, temp_anchor = network._anchor_outputs()
            f_rate = f_rate / rate_anchor
            f_temp = f_temp / temp_anchor
        if network.coupling is not None:
            delta = network.coupling(x).squeeze(-1)
        else:
            delta = torch.zeros_like(f_eps)
        backbone = f_eps * f_rate * f_temp
        sigma = network.out_act(backbone + delta)

    return {
        "f_eps": _numpy(f_eps, shape),
        "f_rate": _numpy(f_rate, shape),
        "f_temp": _numpy(f_temp, shape),
        "delta": _numpy(delta, shape),
        "backbone": _numpy(backbone, shape),
        "sigma": _numpy(sigma, shape),
    }


def _apply_out_act(network, values: np.ndarray) -> np.ndarray:
    """Run the network's output activation over a numpy array."""
    device = _device(network)
    with torch.no_grad():
        out = network.out_act(_tensor(values.ravel(), device))
    return _numpy(out, values.shape)


# ======================================================================
# 1. Branch profiles
# ======================================================================

def _branch_input(network, axis: int, grid: np.ndarray) -> torch.Tensor:
    """Normalized single-column input for one branch over ``grid``.

    Each branch sees only its own normalized column, so the values
    substituted on the other two axes cannot influence the result;
    ``1.0`` is used on the rate axis because
    :func:`_normalize_inputs` clamps rates below 1.0 anyway.
    """
    n = grid.size
    device = _device(network)
    columns = [
        np.zeros(n, dtype=np.float64),
        np.ones(n, dtype=np.float64),
        np.zeros(n, dtype=np.float64),
    ]
    columns[axis] = np.asarray(grid, dtype=np.float64)
    with torch.no_grad():
        x = _normalize_inputs(
            _tensor(columns[0], device),
            _tensor(columns[1], device),
            _tensor(columns[2], device),
            network._input_min,
            network._input_range,
        )
    return x[..., axis:axis + 1]


def _branch_values(network, axis: int, grid: np.ndarray) -> np.ndarray:
    """Evaluate one 1D branch over ``grid``, holding the others inert.

    Anchored networks report the *anchored* factor (raw output divided
    by the reference-point value) so profile values match what
    ``forward`` multiplies.  ``max/min`` ratios are invariant either
    way; the absolute levels are not.
    """
    branch = (network.branch_eps, network.branch_edot, network.branch_Tstar)[axis]
    with torch.no_grad():
        values = branch(_branch_input(network, axis, grid)).squeeze(-1)
        if axis in (1, 2) and getattr(network, "anchor_branches", False):
            anchors = network._anchor_outputs()
            values = values / anchors[axis - 1]
    return _numpy(values, (grid.size,))


def _profile(grid: np.ndarray, values: np.ndarray) -> BranchProfile:
    """Package a swept branch into a :class:`BranchProfile`."""
    lo = float(np.min(values))
    hi = float(np.max(values))
    ratio = float(hi / lo) if lo > 0.0 else float("inf")
    monotone = bool(np.all(np.diff(values) >= -1e-9))
    return {
        "grid": np.asarray(grid, dtype=np.float64),
        "values": values,
        "minimum": lo,
        "maximum": hi,
        "ratio": ratio,
        "monotone": monotone,
    }


def branch_profiles(
    network: "SeparableNetwork",
    eps_grid: npt.ArrayLike,
    rate_grid: npt.ArrayLike,
    tstar_grid: npt.ArrayLike,
) -> BranchProfiles:
    """Sweep each 1D branch over a caller-supplied range.

    **Pass the data range, not the normalization box.**  The trainer
    builds the box from the full trace on all three axes, so its rate
    axis reaches down to 1 /s where no test lives.  Sweeping the box
    reports extrapolation: campaign §3 measured the same run 013
    checkpoint at ×21838 over the box and ×1.134 over the data range
    ``[220, 4736]``.  This function has no opinion about which grid it
    is given — the convention lives with the caller, which is why the
    wizard page labels its fallback "box (no dataset loaded)".

    Parameters
    ----------
    network : SeparableNetwork
        Trained network with normalization set.
    eps_grid, rate_grid, tstar_grid : array_like
        Monotone-increasing sweep points for the strain, rate, and
        homologous-temperature branches respectively.

    Returns
    -------
    BranchProfiles
        Three :class:`BranchProfile` entries keyed ``eps`` / ``rate``
        / ``temp``, each carrying the grid, the branch output, its
        min / max, the ``max/min`` ratio, and whether the sweep is
        monotone increasing.  ``ratio`` is ``inf`` when a branch
        touches zero (softplus makes that unreachable in practice).
    """
    grids = (
        np.asarray(eps_grid, dtype=np.float64).ravel(),
        np.asarray(rate_grid, dtype=np.float64).ravel(),
        np.asarray(tstar_grid, dtype=np.float64).ravel(),
    )
    for name, grid in zip(("eps_grid", "rate_grid", "tstar_grid"), grids):
        if grid.size == 0:
            raise ValueError(f"{name} is empty; branch sweep needs >= 1 point.")
    return {
        "eps": _profile(grids[0], _branch_values(network, 0, grids[0])),
        "rate": _profile(grids[1], _branch_values(network, 1, grids[1])),
        "temp": _profile(grids[2], _branch_values(network, 2, grids[2])),
    }


# ======================================================================
# 2. Coupling swing
# ======================================================================

def delta_swings(
    network: "SeparableNetwork",
    strains: npt.ArrayLike,
    rates: npt.ArrayLike,
    tstar_fn: Callable[[float, float], float],
) -> DeltaSwings:
    """Coupling output across rates at each fixed strain.

    The three branch ratios describe only the separable part of the
    architecture.  Whenever coupling is enabled, ``delta`` carries
    real structure — ±130 MPa on run 013, 15-20% of the stress level
    — and that is where the campaign's low-strain rate inversions
    hid.  Report this table alongside the ratios or the run summary
    is incomplete (campaign §3).

    Parameters
    ----------
    network : SeparableNetwork
        Trained network.  A pure-separable network (``coupling is
        None``) short-circuits to an all-zero table with
        ``coupling_enabled=False`` — never an exception.
    strains, rates : array_like
        Strain levels (rows) and strain rates (columns) of the table.
    tstar_fn : callable
        ``tstar_fn(strain, rate) -> float`` supplying the homologous
        temperature at each cell.  The coupling network is a function
        of all three inputs, so evaluating it at a fixed T* would
        report a different quantity than the trajectory the export
        actually walks.

    Returns
    -------
    DeltaSwings
        ``rows`` holds one :class:`DeltaSwingRow` per strain with the
        per-rate ``delta`` values and their ``max - min`` swing;
        ``max_swing_mpa`` is the worst row.  ``delta`` is a
        pre-activation additive term, so its units are the output
        activation's input scale — MPa for the softplus head used
        throughout the campaign.
    """
    strain_a = np.asarray(strains, dtype=np.float64).ravel()
    rate_a = np.asarray(rates, dtype=np.float64).ravel()
    enabled = network.coupling is not None

    rows: list[DeltaSwingRow] = []
    max_swing = 0.0
    for strain in strain_a:
        if not enabled:
            values = np.zeros(rate_a.size, dtype=np.float64)
        else:
            tstar = np.array(
                [float(tstar_fn(float(strain), float(r))) for r in rate_a],
                dtype=np.float64,
            )
            values = evaluate_components(
                network, np.full(rate_a.size, strain), rate_a, tstar,
            )["delta"]
        swing = float(np.max(values) - np.min(values)) if values.size else 0.0
        max_swing = max(max_swing, swing)
        rows.append({
            "strain": float(strain),
            "deltas": tuple(float(v) for v in values),
            "swing_mpa": swing,
        })

    return {
        "coupling_enabled": enabled,
        "rates": tuple(float(r) for r in rate_a),
        "rows": rows,
        "max_swing_mpa": max_swing,
    }


# ======================================================================
# 3. Per-band rate monotonicity
# ======================================================================

def _reference_grid(
    curves: Mapping[float, tuple[Any, Any]],
) -> tuple[list[float], np.ndarray]:
    """Sorted rate keys + the strain grid of the lowest rate."""
    rates = sorted(float(r) for r in curves)
    if not rates:
        raise ValueError("curves is empty; need at least one rate curve.")
    grid = np.asarray(curves[_key(curves, rates[0])][0], dtype=np.float64).ravel()
    if grid.size == 0:
        raise ValueError("Reference curve has an empty strain grid.")
    return rates, grid


def _key(curves: Mapping[float, tuple[Any, Any]], rate: float):
    """Original mapping key for a float rate (keys may be int)."""
    for k in curves:
        if float(k) == rate:
            return k
    raise KeyError(rate)


def _stack_on_grid(
    curves: Mapping[float, tuple[Any, Any]],
    rates: Sequence[float],
    grid: np.ndarray,
    column: int,
) -> np.ndarray:
    """Interpolate one column of every curve onto the reference grid.

    Curves solved per rate need not share a strain grid (the ODE
    sweep integrates to a target strain per rate), so comparing them
    at fixed strain requires interpolation rather than index
    alignment.
    """
    out = np.empty((len(rates), grid.size), dtype=np.float64)
    for i, rate in enumerate(rates):
        curve = curves[_key(curves, rate)]
        eps_a = np.asarray(curve[0], dtype=np.float64).ravel()
        val_a = np.asarray(curve[column], dtype=np.float64).ravel()
        out[i] = np.interp(grid, eps_a, val_a)
    return out


def _inversion_depth(values: np.ndarray) -> float:
    """Largest drop below the running maximum, in the values' units."""
    if values.size < 2:
        return 0.0
    return float(np.max(np.maximum.accumulate(values) - values))


def band_monotonicity(
    curves: Mapping[float, tuple[Any, Any]],
    bands: Sequence[tuple[float, float]] = DEFAULT_STRAIN_BANDS,
) -> list[BandMonotonicity]:
    """Count rate inversions per strain band, with max depth in MPa.

    A "level" is one strain on the reference grid; it is inverted when
    stress fails to increase monotonically with rate across the curve
    family.  Depth is the largest drop below the running maximum at
    that level — reported because counts alone conflate a 100 MPa
    defect with a rounding-level one (campaign §3).

    Parameters
    ----------
    curves : mapping
        ``rate -> (strain_array, stress_array)``.  Curves are
        interpolated onto the lowest rate's strain grid, so per-rate
        grids need not align.
    bands : sequence of (float, float), default :data:`DEFAULT_STRAIN_BANDS`
        Half-open ``[lo, hi)`` strain bands.  The last band may use
        ``math.inf`` to absorb the curve's maximum strain.

    Returns
    -------
    list[BandMonotonicity]
        One entry per band, in the order given.  Bands containing no
        levels report ``levels=0`` and zero depth.
    """
    rates, grid = _reference_grid(curves)
    stress = _stack_on_grid(curves, rates, grid, column=1)

    results: list[BandMonotonicity] = []
    for lo, hi in bands:
        mask = (grid >= lo) & (grid < hi)
        indices = np.flatnonzero(mask)
        inverted = 0
        max_depth = 0.0
        depth_strain: float | None = None
        for idx in indices:
            depth = _inversion_depth(stress[:, idx])
            if depth > _MONOTONE_TOL_MPA:
                inverted += 1
                if depth > max_depth:
                    max_depth = depth
                    depth_strain = float(grid[idx])
        results.append({
            "band": (float(lo), float(hi)),
            "levels": int(indices.size),
            "inverted": inverted,
            "max_depth_mpa": max_depth,
            "max_depth_strain": depth_strain,
        })
    return results


def rate_spread(
    curves: Mapping[float, tuple[Any, Any]],
    strain: float,
) -> RateSpread:
    """Stress ordering across the rate sweep at one strain.

    Parameters
    ----------
    curves : mapping
        ``rate -> (strain_array, stress_array)``, as for
        :func:`band_monotonicity`.
    strain : float
        Strain at which to read every curve.  Values are interpolated
        onto each curve's own grid.

    Returns
    -------
    RateSpread
        Low / high rate stresses, the percentage change between them,
        whether the sweep is monotone increasing, and the first rate
        at which stress drops (``None`` when ordered).
    """
    rates = sorted(float(r) for r in curves)
    if not rates:
        raise ValueError("curves is empty; need at least one rate curve.")
    values = np.array([
        float(np.interp(
            strain,
            np.asarray(curves[_key(curves, r)][0], dtype=np.float64).ravel(),
            np.asarray(curves[_key(curves, r)][1], dtype=np.float64).ravel(),
        ))
        for r in rates
    ])

    first_inversion: float | None = None
    for i in range(1, values.size):
        if values[i] < values[i - 1] - _MONOTONE_TOL_MPA:
            first_inversion = rates[i]
            break

    sigma_lo = float(values[0])
    sigma_hi = float(values[-1])
    pct = ((sigma_hi / sigma_lo) - 1.0) * 100.0 if sigma_lo > 0.0 else float("nan")
    return {
        "strain": float(strain),
        "rate_lo": rates[0],
        "rate_hi": rates[-1],
        "sigma_lo": sigma_lo,
        "sigma_hi": sigma_hi,
        "pct_change": pct,
        "ordered": first_inversion is None,
        "first_inversion_rate": first_inversion,
    }


# ======================================================================
# 4. Counterfactual attribution
# ======================================================================

def _is_monotone(values: np.ndarray) -> bool:
    """True when ``values`` never drops by more than the MPa tolerance."""
    return bool(np.all(np.diff(values) >= -_MONOTONE_TOL_MPA))


def counterfactual_attribution(
    network: "SeparableNetwork",
    curves: Mapping[float, tuple[Any, Any]],
    bands: Sequence[tuple[float, float]] = DEFAULT_STRAIN_BANDS,
    reference_rate: float = DEFAULT_REFERENCE_RATE,
) -> list[BandAttribution]:
    """Name the component carrying each band's rate inversions.

    At a fixed strain, ``f_eps`` is common to every rate curve, so an
    inversion can only come from ``f_rate``, from ``f_temp`` (through
    the per-curve T*), or from ``delta``.  Re-evaluating each level
    three counterfactual ways — freeze T* at the reference curve's
    value, freeze ``delta`` at its reference-rate value, freeze
    ``f_rate`` at its reference-rate value — and asking which freeze
    *restores* monotonicity names the carrier.  On run 013 this
    attributed the deep low-strain inversions to ``delta`` and the
    shallow high-strain ones to T*-mediated ``f_temp``, neither to
    the rate branch (campaign §3).

    Parameters
    ----------
    network : SeparableNetwork
        The network the curves came from.
    curves : mapping
        ``rate -> (strain_array, tstar_array)``.  Note the second
        element is **T\\***, not stress: the counterfactuals need the
        temperature each rate curve actually walked.  Arrays are
        interpolated onto the lowest rate's strain grid.
    bands : sequence of (float, float), default :data:`DEFAULT_STRAIN_BANDS`
        Half-open ``[lo, hi)`` strain bands.
    reference_rate : float, default :data:`DEFAULT_REFERENCE_RATE`
        Rate whose component values are frozen.  Snapped to the
        nearest available curve rate.

    Returns
    -------
    list[BandAttribution]
        One entry per band with the inverted-level count, how many of
        those each freeze restores, and ``carrier`` — ``"delta"``,
        ``"T*"``, ``"f_rate"``, ``"unattributed"`` when no single
        freeze restores any level, or ``None`` when the band has no
        inversions.
    """
    rates, grid = _reference_grid(curves)
    tstar = _stack_on_grid(curves, rates, grid, column=1)
    rate_col = np.asarray(rates, dtype=np.float64)[:, None]
    eps_row = grid[None, :]

    ref_index = int(np.argmin(np.abs(np.asarray(rates) - reference_rate)))
    base = evaluate_components(
        network,
        np.broadcast_to(eps_row, tstar.shape),
        np.broadcast_to(rate_col, tstar.shape),
        tstar,
    )
    tstar_ref = np.broadcast_to(tstar[ref_index][None, :], tstar.shape)
    fixed_t = evaluate_components(
        network,
        np.broadcast_to(eps_row, tstar.shape),
        np.broadcast_to(rate_col, tstar.shape),
        tstar_ref,
    )

    delta_ref = base["delta"][ref_index][None, :]
    rate_ref = base["f_rate"][ref_index][None, :]
    sigma_fix_delta = _apply_out_act(network, base["backbone"] + delta_ref)
    sigma_fix_rate = _apply_out_act(
        network,
        base["f_eps"] * rate_ref * base["f_temp"] + base["delta"],
    )

    results: list[BandAttribution] = []
    for lo, hi in bands:
        indices = np.flatnonzero((grid >= lo) & (grid < hi))
        inverted = 0
        restored = {"T*": 0, "delta": 0, "f_rate": 0}
        for idx in indices:
            if _is_monotone(base["sigma"][:, idx]):
                continue
            inverted += 1
            if _is_monotone(fixed_t["sigma"][:, idx]):
                restored["T*"] += 1
            if _is_monotone(sigma_fix_delta[:, idx]):
                restored["delta"] += 1
            if _is_monotone(sigma_fix_rate[:, idx]):
                restored["f_rate"] += 1

        carrier: str | None
        if inverted == 0:
            carrier = None
        elif max(restored.values()) == 0:
            carrier = "unattributed"
        else:
            carrier = max(restored, key=lambda k: restored[k])

        results.append({
            "band": (float(lo), float(hi)),
            "levels": int(indices.size),
            "inverted": inverted,
            "restored_by_tstar": restored["T*"],
            "restored_by_delta": restored["delta"],
            "restored_by_rate": restored["f_rate"],
            "carrier": carrier,
        })
    return results


# ======================================================================
# 5. Hardening attribution
# ======================================================================

def hardening_attribution(
    network: "SeparableNetwork",
    strains: npt.ArrayLike,
    tstars: npt.ArrayLike,
    rate: float,
) -> HardeningAttribution:
    """Split cumulative hardening between the strain and temperature branches.

    Along a fixed-rate trajectory ``f_rate`` is constant, so
    ``ln sigma`` gain decomposes into the ``f_eps`` and ``f_temp``
    ln-gains (plus whatever ``delta`` contributes).  T* is over 99%
    explained by strain alone on this dataset (campaign §4.5), which
    lets the temperature branch absorb strain hardening — a
    degenerate state that looks fine on a stress-strain plot.
    Comparing the two cumulative gains below 5% strain surfaces it.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network.
    strains, tstars : array_like
        Trajectory points, same length, ascending in strain.  Gains
        are cumulative from the first point.
    rate : float
        Fixed strain rate (/s) for the whole trajectory.

    Returns
    -------
    HardeningAttribution
        ``rows`` carries per-point ``sigma``, both branch values, and
        both cumulative ln-gains.  ``leakage`` is ``True`` when the
        temperature branch's cumulative gain exceeds the strain
        branch's at any point below strain 0.05, with
        ``leakage_strain`` naming the first such point.
    """
    eps_a = np.asarray(strains, dtype=np.float64).ravel()
    t_a = np.asarray(tstars, dtype=np.float64).ravel()
    if eps_a.size != t_a.size:
        raise ValueError(
            f"strains ({eps_a.size}) and tstars ({t_a.size}) must be the "
            "same length."
        )
    if eps_a.size == 0:
        return {"rate": float(rate), "rows": [], "leakage": False,
                "leakage_strain": None}

    comp = evaluate_components(
        network, eps_a, np.full(eps_a.size, float(rate)), t_a,
    )
    f_eps0 = float(comp["f_eps"][0])
    f_temp0 = float(comp["f_temp"][0])

    rows: list[HardeningRow] = []
    leakage = False
    leakage_strain: float | None = None
    for i in range(eps_a.size):
        gain_eps = (
            math.log(comp["f_eps"][i] / f_eps0) if f_eps0 > 0.0 else float("nan")
        )
        gain_temp = (
            math.log(comp["f_temp"][i] / f_temp0) if f_temp0 > 0.0 else float("nan")
        )
        rows.append({
            "strain": float(eps_a[i]),
            "sigma_mpa": float(comp["sigma"][i]),
            "f_eps": float(comp["f_eps"][i]),
            "f_temp": float(comp["f_temp"][i]),
            "ln_gain_eps": gain_eps,
            "ln_gain_temp": gain_temp,
        })
        if (
            not leakage
            and i > 0
            and eps_a[i] < _LEAKAGE_STRAIN_CUTOFF
            and gain_temp > gain_eps
        ):
            leakage = True
            leakage_strain = float(eps_a[i])

    return {
        "rate": float(rate),
        "rows": rows,
        "leakage": leakage,
        "leakage_strain": leakage_strain,
    }


# ======================================================================
# 6. Network vs analytic model
# ======================================================================

def _analytic_values(analytic, eps: np.ndarray, rate: np.ndarray,
                     tstar: np.ndarray, device: torch.device) -> np.ndarray:
    """Evaluate the analytic parameter layer on numpy inputs."""
    with torch.no_grad():
        out = analytic(
            _tensor(eps, device), _tensor(rate, device), _tensor(tstar, device),
        )
    return _numpy(out, eps.shape)


def model_comparison(
    network: "SeparableNetwork",
    analytic: Callable[..., torch.Tensor],
    strains: npt.ArrayLike,
    rate: float,
    tstars: npt.ArrayLike,
) -> list[ComparisonRow]:
    """Compare the network against the analytic head along a trajectory.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network.
    analytic : callable
        ``analytic(eps, edot, tstar) -> torch.Tensor`` — typically the
        :class:`ParameterLayer` returned alongside the network by
        :func:`~dynamat.models.calibration.pinn.forward.checkpoint.load_constitutive_model`.
    strains, tstars : array_like
        Trajectory points, same length.
    rate : float
        Fixed strain rate (/s).

    Returns
    -------
    list[ComparisonRow]
        One row per point with both stresses and their absolute
        difference in MPa.
    """
    eps_a = np.asarray(strains, dtype=np.float64).ravel()
    t_a = np.asarray(tstars, dtype=np.float64).ravel()
    if eps_a.size != t_a.size:
        raise ValueError(
            f"strains ({eps_a.size}) and tstars ({t_a.size}) must be the "
            "same length."
        )
    rate_a = np.full(eps_a.size, float(rate), dtype=np.float64)
    sigma_nn = evaluate_components(network, eps_a, rate_a, t_a)["sigma"]
    sigma_model = _analytic_values(analytic, eps_a, rate_a, t_a, _device(network))
    return [
        {
            "strain": float(eps_a[i]),
            "rate": float(rate),
            "tstar": float(t_a[i]),
            "sigma_nn": float(sigma_nn[i]),
            "sigma_model": float(sigma_model[i]),
            "abs_diff_mpa": float(abs(sigma_nn[i] - sigma_model[i])),
        }
        for i in range(eps_a.size)
    ]


def corner_probes(
    network: "SeparableNetwork",
    analytic: Callable[..., torch.Tensor],
    eps_range: tuple[float, float],
    tstar_range: tuple[float, float],
    rate: float,
) -> list[ComparisonRow]:
    """Network vs analytic head at three off-manifold corners.

    On this dataset T* is a near-deterministic function of strain, so
    every training point lies on a thin ribbon through the
    ``(eps, T*)`` plane.  The corners deliberately step off it —
    high strain at low temperature, low strain at high temperature —
    where nothing constrains the network and the two surfaces are
    free to disagree.  The mid-mid probe is the on-ribbon control.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network.
    analytic : callable
        ``analytic(eps, edot, tstar) -> torch.Tensor``.
    eps_range, tstar_range : tuple of float
        ``(min, max)`` of the data (or box) envelope.
    rate : float
        Strain rate (/s) held fixed across the three probes.

    Returns
    -------
    list[ComparisonRow]
        Three rows in order: ``(eps_max, T*_min)``, ``(eps_min,
        T*_max)``, ``(eps_mid, T*_mid)``.
    """
    eps_lo, eps_hi = float(eps_range[0]), float(eps_range[1])
    t_lo, t_hi = float(tstar_range[0]), float(tstar_range[1])
    eps_a = np.array([eps_hi, eps_lo, 0.5 * (eps_lo + eps_hi)])
    t_a = np.array([t_lo, t_hi, 0.5 * (t_lo + t_hi)])
    rate_a = np.full(3, float(rate), dtype=np.float64)

    sigma_nn = evaluate_components(network, eps_a, rate_a, t_a)["sigma"]
    sigma_model = _analytic_values(analytic, eps_a, rate_a, t_a, _device(network))
    return [
        {
            "strain": float(eps_a[i]),
            "rate": float(rate),
            "tstar": float(t_a[i]),
            "sigma_nn": float(sigma_nn[i]),
            "sigma_model": float(sigma_model[i]),
            "abs_diff_mpa": float(abs(sigma_nn[i] - sigma_model[i])),
        }
        for i in range(3)
    ]


# ======================================================================
# 7. Saturation / dead-capacity probe
# ======================================================================

def _subsample_grid(grid: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly thin ``grid`` to at most ``max_points`` entries."""
    if grid.size <= max_points:
        return grid
    indices = np.unique(
        np.linspace(0, grid.size - 1, max_points).round().astype(int),
    )
    return grid[indices]


def _hidden_activation_outputs(
    sequential, x: torch.Tensor,
) -> list[torch.Tensor]:
    """Forward ``x`` through ``sequential``, capturing hidden-activation outputs.

    Walks the module stack layer by layer instead of registering hooks
    — the battery needs per-unit values, not the aggregate stats the
    trainer's hook system accumulates.  Only classes in
    :data:`_HIDDEN_ACT_TYPES` are captured, so each branch's softplus
    output head is skipped.
    """
    outputs: list[torch.Tensor] = []
    h = x
    for module in sequential:
        h = module(h)
        if isinstance(module, _HIDDEN_ACT_TYPES):
            outputs.append(h)
    return outputs


def _sub_network_saturation(
    sequential,
    x: torch.Tensor,
    saturation_tol: float,
    constant_range: float,
) -> SubNetworkSaturation:
    """Occupancy stats for one sub-network over the input sweep ``x``."""
    with torch.no_grad():
        captured = _hidden_activation_outputs(sequential, x)

    layers: list[LayerSaturation] = []
    total_units = 0
    saturated_samples = 0
    total_samples = 0
    constant_units = 0
    for idx, out in enumerate(captured):
        values = out.detach().cpu().numpy().astype(np.float64)
        values = values.reshape(-1, values.shape[-1])
        units = int(values.shape[1])
        saturated = np.abs(values) > saturation_tol
        spans = np.max(values, axis=0) - np.min(values, axis=0)
        constant = int(np.sum(spans < constant_range))
        layers.append({
            "layer": idx,
            "units": units,
            "frac_saturated": float(np.mean(saturated)) if values.size else 0.0,
            "constant_units": constant,
        })
        total_units += units
        saturated_samples += int(np.sum(saturated))
        total_samples += int(values.size)
        constant_units += constant

    return {
        "layers": layers,
        "units": total_units,
        "frac_saturated": (
            saturated_samples / total_samples if total_samples else 0.0
        ),
        "constant_units": constant_units,
    }


def saturation_profile(
    network: "SeparableNetwork",
    eps_grid: npt.ArrayLike,
    rate_grid: npt.ArrayLike,
    tstar_grid: npt.ArrayLike,
    *,
    saturation_tol: float = _SATURATION_TOL,
    constant_range: float = _CONSTANT_UNIT_RANGE,
) -> SaturationProfile:
    """Hidden-unit occupancy of every sub-network over a data sweep.

    Answers "is capacity binding?" for the run-022 activation
    question: the campaign's pathologies all moved with data and
    curriculum while the architecture stayed fixed, and this probe is
    the measurement that separates the two failure classes.  A branch
    running mostly saturated — or carrying units that are constant
    over the whole data range — has width / activation as a live
    constraint; healthy occupancy means the observed failures are
    loss-landscape failures, not expressiveness limits.

    Two complementary readouts per layer:

    - ``frac_saturated`` — fraction of (unit, point) samples with
      ``|out| > saturation_tol``.  Same convention as the trainer's
      activation-stat hooks, so battery numbers line up with
      ``logs``-side health tracking.  Tanh-oriented; see
      :data:`_SATURATION_TOL`.
    - ``constant_units`` — units whose output range over the sweep is
      below ``constant_range``: dead capacity regardless of
      activation choice.  A sign-flipping saturated unit is a step
      feature, not dead, and is not counted.

    **Pass the data range, not the normalization box** — the same
    caller convention as :func:`branch_profiles`.  Saturation over
    the data range means the network runs in the flat regime where
    the data lives; over the box it merely describes extrapolation.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network with normalization set.  Sub-networks must be
        real ``nn.Sequential`` stacks (checkpoint-loaded networks
        are); the probe walks their layers directly.
    eps_grid, rate_grid, tstar_grid : array_like
        Sweep points per axis.  Each 1D branch is swept over its own
        grid; the coupling network (when present) is swept over the
        3D mesh of all three, thinned to
        :data:`_SATURATION_MESH_AXIS_POINTS` points per axis.
    saturation_tol : float, default :data:`_SATURATION_TOL`
        ``|out|`` threshold for the saturated count.
    constant_range : float, default :data:`_CONSTANT_UNIT_RANGE`
        Output-range threshold for the dead-unit count.

    Returns
    -------
    SaturationProfile
        Per-sub-network :class:`SubNetworkSaturation` keyed ``eps`` /
        ``rate`` / ``temp`` / ``coupling`` (``None`` when the network
        is pure separable), plus the thresholds used.

    Raises
    ------
    RuntimeError
        If the network has no normalization buffers.
    ValueError
        If any grid is empty.
    """
    if getattr(network, "_input_min", None) is None:
        raise RuntimeError(
            "SeparableNetwork.set_normalization() must be called before "
            "saturation_profile(); load the network from a checkpoint."
        )
    grids = (
        np.asarray(eps_grid, dtype=np.float64).ravel(),
        np.asarray(rate_grid, dtype=np.float64).ravel(),
        np.asarray(tstar_grid, dtype=np.float64).ravel(),
    )
    for name, grid in zip(("eps_grid", "rate_grid", "tstar_grid"), grids):
        if grid.size == 0:
            raise ValueError(f"{name} is empty; saturation sweep needs >= 1 point.")

    branches = (network.branch_eps, network.branch_edot, network.branch_Tstar)
    per_branch = [
        _sub_network_saturation(
            branches[axis],
            _branch_input(network, axis, grids[axis]),
            saturation_tol,
            constant_range,
        )
        for axis in range(3)
    ]

    coupling_stats: SubNetworkSaturation | None = None
    if network.coupling is not None:
        thin = [_subsample_grid(g, _SATURATION_MESH_AXIS_POINTS) for g in grids]
        mesh = np.meshgrid(*thin, indexing="ij")
        device = _device(network)
        with torch.no_grad():
            x = _normalize_inputs(
                _tensor(mesh[0].ravel(), device),
                _tensor(mesh[1].ravel(), device),
                _tensor(mesh[2].ravel(), device),
                network._input_min,
                network._input_range,
            )
        coupling_stats = _sub_network_saturation(
            network.coupling, x, saturation_tol, constant_range,
        )

    return {
        "saturation_tol": float(saturation_tol),
        "constant_range": float(constant_range),
        "eps": per_branch[0],
        "rate": per_branch[1],
        "temp": per_branch[2],
        "coupling": coupling_stats,
    }
