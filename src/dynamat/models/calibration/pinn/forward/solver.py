"""Forward solver: predict material response at untested conditions.

Role
----
Two-level forward predictor.  The material enters through one question,
the flow stress at ``(true strain, true strain rate, T*)``, answered by a
trained PINN :class:`SeparableNetwork` or by any
:class:`~dynamat.models.constitutive.StressSource` (a calibrated
Johnson-Cook / Zerilli-Armstrong card, a later registry model):

- **Level 1** (:func:`constitutive_predict`) — ODE integration of the
  constitutive response at a prescribed strain-rate profile.  No wave
  mechanics.  Use cases: planning sweeps over rate / temperature,
  MAT_224 export tables, surface visualization.
- **Level 2** (:func:`shpb_predict`) — equilibrium-based ODE that
  simulates an SHPB experiment with incident / reflected /
  transmitted pulses.  Uses the stress-equilibrium assumption (front
  ≈ back face force; valid for short specimens with many wave
  transits) rather than impedance matching.  Use cases: planning a
  test before running it, post-test comparison against actual
  recorded pulses.

Pulse source modes (Level 2 only, exactly one required):

- **Planning** — :class:`StrikerPulse` synthesized from striker
  velocity / length / bar wave speed.
- **Measured** — :class:`MeasuredPulse` with the actual incident
  strain time series; the solver builds an interpolator and queries
  it at every ODE evaluation time.

The ODE uses a positive-compressive convention internally; measured
data is auto-normalized via ``np.abs`` so callers don't have to think
about sign convention.

**Strain measure.**  Both levels integrate and report **true** strain and
**true** strain rate, the basis every calibration is trained on.  Level 2
gets there from the bar relations through the current specimen length and
area (:func:`_equilibrium_decompose`).

Ontology Terms
--------------
None directly — the solver consumes plain dataclasses + a stress source
and produces plain numpy arrays in its result dataclasses.
Downstream consumers (notebooks, MAT_224 exporters,
:class:`EnsemblePredictor`) write CSV artifacts that may be
referenced as :class:`dyn:AnalysisFile` instances elsewhere.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.network` — :class:`SeparableNetwork`
  is the trained network passed in; ``forward(eps, edot, Tstar)``
  invoked at every ODE RHS evaluation.
- :mod:`dynamat.models.constitutive.stress_source` — the
  :class:`StressSource` interface and :class:`FlowLaw`, the closed-form
  alternative to a network.
- :mod:`dynamat.models.calibration.pinn.forward.inputs` — every input
  dataclass.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` — produces the
  trained network via :func:`load_constitutive_model`.
- :mod:`dynamat.models.calibration.pinn.ensemble.predictor` — primary
  consumer; calls :func:`constitutive_predict` once per checkpoint
  per rate for Mode 2 forward predictions.
- :mod:`dynamat.ontology.qudt` —
  :class:`QUDTConverter` is the canonical MPa↔Pa unit conversion
  source; passed in optionally.  When ``None``,
  :func:`_resolve_mpa_to_pa` lazy-initialises a module-cached
  QUDT-backed factor (no hardcoded conversion constants).

Public API
----------
- :class:`ConstitutivePredictionResult`
- :class:`SHPBPredictionResult`
- :class:`NetworkStress`
- :func:`constitutive_predict`
- :func:`constitutive_predict_multi`
- :func:`shpb_predict`

Notes
-----
**Perf hotspot (Tier-C E, deferred)**: :func:`_query_nn_no_grad` is
called inside scipy's adaptive-step ODE RHS at every internal
evaluation point.  Each call builds three single-element CPU tensors
and dispatches a ``no_grad`` forward pass through the network — for a
full :func:`shpb_predict` integration this is potentially ~10k+ NN
queries per call.  For the realistic SHPB workloads we run today
this is acceptable (<10s per integration on CPU); flagged as a
known optimisation opportunity, not a bug.

:func:`constitutive_predict`'s dense-output reconstruction is **no
longer** one of those call sites: its query points all come out of
``sol.sol(t_eval)`` before any of them are needed, so it batches into
a single forward pass with no loss of precision at all (the earlier
note here filed batching under "loses adaptive stepping precision",
which conflated this loop with the RHS).  See :func:`_query_nn_batch`.

Within a *single* solve the right-hand sides remain single-point and
genuinely sequential — adaptive stepping needs each result to choose
the next step — as does :func:`shpb_predict`'s reconstruction loop,
whose ``edot_recon`` feeds the following iteration.

Across solves, though, the Level-1 RHS batches:
:func:`constitutive_predict_multi` integrates a whole rate sweep as
one stacked ODE system over a normalised time, so each RHS evaluation
is a single batched query covering every rate rather than one query
per rate.  That is the sweep's dominant cost — measured at 72–79% of
an 8-rate sweep — and it is what Page 10 now calls.

Still open for a lone solve: pre-tabulating the network on an
``(ε, ε̇, T*)`` grid and interpolating at RHS evaluation time (trades
NN-query cost for grid-resolution error), which would also apply to
:func:`shpb_predict`.

**Device**: this workload is single-point-query dominated, so it runs
markedly faster on CPU than on CUDA — the per-call kernel-launch
overhead swamps the arithmetic at this network size.  Measured on the
(16, 16) network: 71 us per query on CPU against 217 us on CUDA, and
a full 8-rate sweep 4.0x faster on CPU.  Callers should pass
``device="cpu"`` regardless of where the network trained.

**Change of kinematics (after v0.1.0).**  Up to v0.1.0 Level 2 integrated
the engineering rate ``2c/L0 (eps_i - eps_t)`` and passed the result to
the surface as if it were true strain.  Peak true strain came out low: by
15 % (median, 24 SS316 tests, measured pulse) against 7 % now.  The tag
``v0.1.0`` keeps the earlier solver for reproducing results made with it.
"""

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

from dynamat.models.constitutive import StressSource

from .._elastic import elastic_cap, elastic_cap_array
from .inputs import (
    BarConfig, MaterialProperties, MeasuredPulse, StrikerPulse,
    SpecimenGeometry,
)

if TYPE_CHECKING:
    from dynamat.ontology.qudt import QUDTConverter

logger = logging.getLogger(__name__)

# Module-cached MPa→Pa factor, lazy-initialised via the platform's QUDT
# pipeline on first call to ``_resolve_mpa_to_pa`` when no converter is
# explicitly threaded in.  Replaces a hardcoded ``1e6`` that bypassed
# the QUDT unit registry — keeping a single source of truth across the
# platform's MPa↔Pa boundary.
_CACHED_MPA_TO_PA: float | None = None


def _resolve_mpa_to_pa(converter: "QUDTConverter | None" = None) -> float:
    """Resolve the MPa→Pa conversion factor via the platform QUDT registry.

    Any successful resolution populates :data:`_CACHED_MPA_TO_PA` so
    later calls — including ones that don't thread a converter
    through — never construct a second :class:`QUDTManager`.  The
    pre-warming idiom in the calibration wizard relies on this:
    pass the wizard's shared QUDTConverter once, and every later
    ``constitutive_predict(converter=None)`` hits the warm cache.

    Parameters
    ----------
    converter : QUDTConverter or None, default None
        Caller-supplied converter (typically from
        ``OntologyManager.qudt_manager``).  When provided, queries it
        directly.  When ``None``, falls back to the module-cached
        factor; on the very first call with no cache and no supplied
        converter, lazy-constructs a private QUDTManager (and emits
        the "QUDT Manager initialized" log line — visible cost the
        wizard pre-warm avoids).

    Returns
    -------
    float
        Conversion factor ``f`` such that ``value_pa = value_mpa · f``.
        Numerically ``1e6`` but resolved through the QUDT pipeline so
        the platform's unit registry remains the single source of
        truth (no hardcoded conversion constants).
    """
    global _CACHED_MPA_TO_PA

    if converter is not None:
        factor = converter.get_conversion_factor('unit:MegaPA', 'unit:PA')
        # Populate the module cache so every later call — including
        # converter=None paths from other call sites — reuses this
        # factor and never lazy-constructs a second QUDTManager.
        if _CACHED_MPA_TO_PA is None:
            _CACHED_MPA_TO_PA = factor
        return factor

    if _CACHED_MPA_TO_PA is None:
        # Lazy import to keep the solver torch-free at module level
        # (QUDTConverter parses the curated QUDT unit dictionary, ~90 units).
        from dynamat.ontology.qudt import QUDTConverter, QUDTManager
        _CACHED_MPA_TO_PA = QUDTConverter(QUDTManager()).get_conversion_factor(
            'unit:MegaPA', 'unit:PA',
        )
    return _CACHED_MPA_TO_PA


# ------------------------------------------------------------------
# Result dataclasses
# ------------------------------------------------------------------

@dataclass
class ConstitutivePredictionResult:
    """Result of a Level 1 constitutive prediction.

    Attributes
    ----------
    time : np.ndarray
        Evaluation times, seconds, shape ``(n_eval,)``.
    strain : np.ndarray
        True strain trajectory, shape ``(n_eval,)``.
    strain_rate : np.ndarray
        True strain rate per second, shape ``(n_eval,)``.
    stress : np.ndarray
        True stress in MPa, shape ``(n_eval,)``.
    T_star : np.ndarray
        Homologous temperature ``T*``, shape ``(n_eval,)``.
    t_end : float
        Final integration time (seconds).
    solve_status : int
        scipy ``solve_ivp`` status code (``0`` = success).
    n_evaluations : int
        Number of RHS evaluations during integration (cost
        diagnostic).
    stress_iqr : np.ndarray or None
        Pointwise across-seed IQR of the stress, MPa, shape
        ``(n_eval,)`` — populated only when the result is an
        ensemble-aggregated prediction (the pointwise median over N
        seed networks, see
        :class:`~...gui...workers.forward_predictions_worker.ForwardPredictionsWorker`).
        ``None`` for a single-network solve.
    """

    time: np.ndarray         # (M,) seconds
    strain: np.ndarray       # (M,)
    strain_rate: np.ndarray  # (M,) /s
    stress: np.ndarray       # (M,) MPa
    T_star: np.ndarray       # (M,)
    t_end: float
    solve_status: int        # scipy status (0 = success)
    n_evaluations: int
    stress_iqr: np.ndarray | None = None  # (M,) MPa — ensemble aggregate only


@dataclass
class SHPBPredictionResult:
    """Result of a Level 2 SHPB prediction.

    Attributes
    ----------
    time, strain, strain_rate, stress, T_star : np.ndarray
        Same as :class:`ConstitutivePredictionResult` — specimen
        state through the SHPB integration.
    incident, reflected, transmitted : np.ndarray
        Strain pulses on the bars (incident + reflected on the
        input bar, transmitted on the output bar), shape
        ``(n_eval,)``.  Sign convention: positive-compressive.
    impedance_ratio : np.ndarray
        ``eps_t / eps_i`` (transmission ratio), shape ``(n_eval,)``.
        ``0.0`` where the incident pulse is too small to divide.
    t_end : float
        Final integration time (seconds).
    pulse_duration : float
        Total incident pulse duration ``2 L / c``, seconds.
    solve_status : int
        scipy ``solve_ivp`` status code.
    n_evaluations : int
        Number of RHS evaluations during integration.

    Notes
    -----
    ``strain`` / ``strain_rate`` / ``stress`` are true measures;
    :attr:`engineering_strain` and :attr:`engineering_stress` derive the
    engineering ones at constant volume.
    """

    time: np.ndarray
    strain: np.ndarray
    strain_rate: np.ndarray
    stress: np.ndarray
    T_star: np.ndarray
    incident: np.ndarray       # incident strain pulse
    reflected: np.ndarray      # reflected strain pulse
    transmitted: np.ndarray    # transmitted strain pulse
    impedance_ratio: np.ndarray  # eps_t / eps_i (transmission ratio)
    t_end: float
    pulse_duration: float      # seconds
    solve_status: int
    n_evaluations: int

    @property
    def engineering_strain(self) -> np.ndarray:
        """Engineering compressive strain ``1 - exp(-strain)``."""
        return -np.expm1(-self.strain)

    @property
    def engineering_stress(self) -> np.ndarray:
        """Engineering stress ``stress * exp(strain)`` in MPa.

        Force over the original area: a compressed specimen carries it on
        a larger one, so this is above the true stress.
        """
        return self.stress * np.exp(self.strain)


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def _query_nn_no_grad(
    network, eps: float, edot: float, Tstar: float, device,
) -> float:
    """Single-point NN query without gradient tracking. Returns stress in MPa.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network (must be in eval mode upstream).
    eps, edot, Tstar : float
        Single-point strain / strain rate / homologous temperature.
    device : torch.device or str
        Target device for the tiny single-element tensors.

    Returns
    -------
    float
        Stress at the query point in MPa.
    """
    import torch
    with torch.no_grad():
        eps_t = torch.tensor([eps], dtype=torch.float32, device=device)
        edot_t = torch.tensor([edot], dtype=torch.float32, device=device)
        Ts_t = torch.tensor([Tstar], dtype=torch.float32, device=device)
        return network(eps_t, edot_t, Ts_t).item()


def _query_nn_batch(
    network, eps, edot, Tstar, device,
) -> np.ndarray:
    """Vectorised NN query. Returns stress in MPa, shape ``(n,)``.

    The batched counterpart to :func:`_query_nn_no_grad`, for call sites
    whose query points are all known up front.  One forward pass over
    ``n`` points costs approximately what a *single* point costs — the
    per-call overhead (tensor construction, dispatch, and on CUDA the
    kernel launch) dominates completely at this network size.  Measured
    on the (16, 16) network: 71 us for one point versus 3.1 us/point
    batched on CPU, and 217 us versus 0.21 us/point on CUDA.

    This is only usable where the points do not depend on each other.
    :func:`constitutive_predict`'s dense-output reconstruction qualifies —
    its inputs come from ``sol.sol(t_eval)``, already integrated.  The ODE
    right-hand sides do not (adaptive stepping needs each result to choose
    the next step), nor does :func:`shpb_predict`'s reconstruction (its
    ``edot_recon`` feeds the following iteration).

    Parameters
    ----------
    network : SeparableNetwork
        Trained network (must be in eval mode upstream).
    eps, edot, Tstar : array_like
        Query points, broadcast to a common 1-D shape.
    device : torch.device or str
        Target device for the batched tensors.

    Returns
    -------
    numpy.ndarray
        Stress at each query point in MPa.
    """
    import torch
    with torch.no_grad():
        eps_t = torch.as_tensor(np.ascontiguousarray(eps),
                                dtype=torch.float32, device=device)
        edot_t = torch.as_tensor(np.ascontiguousarray(edot),
                                 dtype=torch.float32, device=device)
        Ts_t = torch.as_tensor(np.ascontiguousarray(Tstar),
                               dtype=torch.float32, device=device)
        return network(eps_t, edot_t, Ts_t).detach().cpu().numpy()


class NetworkStress:
    """
    A trained network as a :class:`StressSource`.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network in eval mode.
    device : torch.device or str, default "cpu"
        Where the network's parameters live.
    """

    def __init__(self, network, device="cpu") -> None:
        self.network = network
        self.device = device

    def at_point(self, eps: float, edot: float, Tstar: float) -> float:
        """See :meth:`StressSource.at_point`."""
        return _query_nn_no_grad(self.network, eps, edot, Tstar, self.device)

    def at_points(self, eps, edot, Tstar) -> np.ndarray:
        """See :meth:`StressSource.at_points`."""
        return _query_nn_batch(self.network, eps, edot, Tstar, self.device)


def _as_stress_source(network, device) -> StressSource:
    """Return *network* as a stress source, wrapping a bare torch module.

    Only the wrapping needs torch, so a closed-form source solves on an
    install without it.
    """
    if isinstance(network, StressSource):
        return network
    import torch
    return NetworkStress(network, torch.device(device))


def _equilibrium_decompose(
    sigma_MPa: float,
    eps: float,
    eps_i: float,
    MPa_to_Pa: float,
    bar: BarConfig,
    specimen: SpecimenGeometry,
) -> tuple[float, float, float]:
    """Decompose specimen stress + incident strain into ``(eps_t, eps_r, edot)``.

    Uses the stress-equilibrium assumption (front-face force ≈
    back-face force; valid for short specimens with many wave
    transits — the standard SHPB compression regime):

    .. math::

        \\varepsilon_t  &= \\sigma_{Pa} \\cdot A_s' / (E_{bar} \\cdot A_{bar}) \\\\
        \\varepsilon_r  &= \\varepsilon_t - \\varepsilon_i             \\\\
        \\dot\\varepsilon &= (2 c_{bar} / L_s') (\\varepsilon_i - \\varepsilon_t)

    The bars close on the specimen at ``2 c (ε_i − ε_t)``.  Over the
    **current** length ``L_s' = L_s exp(-ε)`` that is the true strain
    rate; over the original length it would be the engineering one.  The
    area follows at constant volume, ``A_s' = A_s exp(ε)``.

    Pure-math; no NN query.  Used by both the ODE RHS and the
    dense-output reconstruction in :func:`shpb_predict`, ensuring
    the two code paths apply identical equilibrium math.

    Parameters
    ----------
    sigma_MPa : float
        Specimen stress in MPa.
    eps : float
        Current true strain of the specimen, positive in compression.
    eps_i : float
        Incident strain at this time step.
    MPa_to_Pa : float
        Pre-resolved conversion factor (typically from
        :func:`_resolve_mpa_to_pa`).
    bar : BarConfig
        SHPB bar configuration (provides ``wave_speed``,
        ``elastic_modulus`` in Pa, ``area``).
    specimen : SpecimenGeometry
        Original specimen geometry (provides ``height``, ``area``).

    Returns
    -------
    tuple[float, float, float]
        ``(eps_t, eps_r, edot_val)`` — transmitted strain, reflected
        strain, true strain rate of the specimen.
    """
    sigma_Pa = sigma_MPa * MPa_to_Pa
    stretch = math.exp(eps)  # A_s'/A_s, and L_s/L_s' at constant volume
    A_current = specimen.area * stretch
    eps_t = sigma_Pa * A_current / (bar.elastic_modulus * bar.area)
    eps_r = eps_t - eps_i
    edot_val = (
        2.0 * bar.wave_speed * stretch / specimen.height * (eps_i - eps_t)
    )
    return eps_t, eps_r, edot_val


def _build_pulse_interpolator(measured: MeasuredPulse) -> Callable[[float], float]:
    """Build a fast interpolator from a measured incident pulse.

    Returns a callable t → ε_i(t) that returns 0.0 outside the data range.
    The strain is forced to positive values (compressive magnitude) so that
    the solver's positive-compressive convention is honoured regardless of
    the sign convention used in the experimental data.
    """
    strain_pos = np.abs(measured.strain)
    interp_fn = interp1d(
        measured.time, strain_pos,
        kind="linear", bounds_error=False, fill_value=0.0,
    )
    return lambda t: float(interp_fn(t))


# ------------------------------------------------------------------
# Level 1: Constitutive predict
# ------------------------------------------------------------------

def constitutive_predict(
    network,
    strain_rate_profile: float | Callable[[float], float],
    material: MaterialProperties,
    t_span: tuple[float, float],
    T0: float = 293.0,
    n_eval: int = 1000,
    device: str = "cpu",
    converter: "QUDTConverter | None" = None,
) -> ConstitutivePredictionResult:
    """Predict constitutive response at a prescribed strain-rate history.

    Integrates the coupled ODE::

        dε/dt  = edot(t)
        dT*/dt = β · σ̂ · |edot| / (ρ · C_p · ΔT_melt)

    where σ̂ is the network prediction at ``(ε, |edot|, T*)`` (with
    optional elastic cap when ``material.elastic_modulus`` is set)
    and ``ΔT_melt = T_melt − T_room``.

    Parameters
    ----------
    network : SeparableNetwork or StressSource
        Trained network in eval mode, or any other stress source.
    strain_rate_profile : float or Callable[[float], float]
        True strain rate per second.  Accepts a constant scalar (constant
        rate prescribed) or a callable ``t → edot(t)``.
    material : MaterialProperties
        Specimen thermal/physical properties.
    t_span : tuple[float, float]
        ``(t_start, t_end)`` in seconds.
    T0 : float, default 293.0
        Initial absolute temperature in K.
    n_eval : int, default 1000
        Number of dense-output evaluation points.
    device : str, default "cpu"
        Torch device identifier; read only for a bare network.
    converter : QUDTConverter or None, default None
        QUDT unit converter for the MPa→Pa factor.  When ``None``,
        :func:`_resolve_mpa_to_pa` lazy-initialises a module-cached
        QUDT-backed factor (no hardcoded conversion constants).

    Returns
    -------
    ConstitutivePredictionResult
        Trajectory + scipy diagnostics; see the dataclass docstring
        for attribute breakdown.
    """
    source = _as_stress_source(network, device)

    MPa_to_Pa = _resolve_mpa_to_pa(converter)

    # Wrap constant strain rate as callable
    if isinstance(strain_rate_profile, (int, float)):
        _rate_const = float(strain_rate_profile)
        edot_fn = lambda t: _rate_const  # noqa: E731
    else:
        edot_fn = strain_rate_profile

    DT_melt = material.melting_point - material.T_room
    Tstar_0 = max(min((T0 - material.T_room) / DT_melt, 1.0 - 1e-7), 0.0)

    # State: y = [eps, T*]
    y0 = [0.0, Tstar_0]
    n_evals_counter = [0]

    E_mpa = material.elastic_modulus  # MPa or None

    def rhs(t, y):
        eps, Tstar = y[0], y[1]
        Tstar = max(min(Tstar, 1.0 - 1e-7), 0.0)  # clamp
        edot_val = edot_fn(t)

        # Single stress query per step, then scalar elastic cap via the
        # shared helper (matches the shpb_predict pattern).
        sigma_model = source.at_point(max(eps, 1e-10), abs(edot_val), Tstar)
        sigma_MPa = elastic_cap(sigma_model, eps, E_mpa)

        sigma_Pa = sigma_MPa * MPa_to_Pa
        dTstar_dt = (
            material.beta * sigma_Pa * abs(edot_val)
            / (material.density * material.specific_heat * DT_melt)
        )

        n_evals_counter[0] += 1
        return [edot_val, dTstar_dt]

    dt_max = (t_span[1] - t_span[0]) / 1000.0
    sol = solve_ivp(
        rhs, t_span, y0,
        method="RK45",
        rtol=1e-6, atol=1e-8,
        dense_output=True,
        max_step=dt_max,
    )

    # Evaluate dense output at uniform points
    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    y_eval = sol.sol(t_eval)  # (2, n_eval)
    eps_eval = y_eval[0]
    Tstar_eval = np.clip(y_eval[1], 0.0, 1.0 - 1e-7)
    edot_eval = np.array([edot_fn(t) for t in t_eval])

    # Reconstruct stress by querying the NN at the dense points.  Every
    # query point is already known here — the trajectory came out of
    # ``sol.sol(t_eval)`` above — so this is one batched forward pass
    # rather than ``n_eval`` single-point ones.  Numerically identical
    # (same inputs, same network); it was ~12% of the solve as a loop.
    sigma_model = source.at_points(
        np.maximum(eps_eval, 1e-10), np.abs(edot_eval), Tstar_eval,
    )
    stress_eval = elastic_cap_array(sigma_model, eps_eval, E_mpa)

    return ConstitutivePredictionResult(
        time=t_eval,
        strain=eps_eval,
        strain_rate=edot_eval,
        stress=stress_eval,
        T_star=Tstar_eval,
        t_end=t_span[1],
        solve_status=sol.status,
        n_evaluations=n_evals_counter[0],
    )


def constitutive_predict_multi(
    network,
    strain_rate_profiles: Sequence[float | Callable[[float], float]],
    material: MaterialProperties,
    t_spans: Sequence[tuple[float, float]],
    T0: float = 293.0,
    n_eval: int = 1000,
    device: str = "cpu",
    converter: "QUDTConverter | None" = None,
    progress_cb: Callable[[float], None] | None = None,
) -> list[ConstitutivePredictionResult]:
    """Integrate several strain rates as **one** ODE system.

    Semantically identical to calling :func:`constitutive_predict` once
    per rate, but every right-hand-side evaluation issues a *single*
    batched NN query covering all rates instead of one query per rate.
    Since a batched query costs about what one point costs at this
    network size (79.8 us for 8 points against 74.3 us for 1), the NN
    cost of the sweep collapses to roughly that of a single rate.

    Why a normalised time is needed
    -------------------------------
    Each rate has its own span — the caller's ``t_end`` is typically
    ``target_strain / rate``, so 100/s runs 80x longer than 8000/s and
    the rates cannot share a ``t``.  The system is therefore integrated
    over :math:`\\tau \\in [0, 1]` with the per-rate affine map
    :math:`t_i = t_{0,i} + \\tau \\, \\Delta_i`, and the derivatives
    chain-ruled by :math:`\\Delta_i`::

        dε_i/dτ  = Δ_i · edot_i(t_i(τ))
        dT*_i/dτ = Δ_i · β · σ̂_i · |edot_i| / (ρ · C_p · ΔT_melt)

    The map is affine, so a uniform ``tau`` grid is a uniform ``t_i``
    grid for every rate — each result keeps its own uniform ``n_eval``
    sampling, exactly as the per-rate solver produces.

    On shared error control
    -----------------------
    RK45 now picks one step size for the stacked state, driven by an
    error norm over all rates rather than each rate's own.  In practice
    this does not move the step sequence: at the tolerances used here
    every rate is pinned at the ``max_step`` floor (6002 = 1000 steps x
    6 RK45 stages + 2 RHS evaluations, measured identically from 100/s
    to 8000/s), so error control is not what selects the step and has
    no opportunity to couple the rates.  ``max_step`` is set to 1e-3 in
    :math:`\\tau`, which is ``Δ_i / 1000`` in each rate's own time — the
    same floor the per-rate solver applies.  If a future workload does
    become error-limited, the stiffest rate would set the step for all
    of them; that is a slowdown, never a correctness problem.

    Failure coupling is the real trade: a single divergent rate aborts
    the whole solve where the per-rate loop would drop just that one.
    A non-zero solver status therefore falls back to per-rate solves
    so partial results survive.

    Parameters
    ----------
    network : SeparableNetwork or StressSource
        Trained network in eval mode, or any other stress source.
    strain_rate_profiles : Sequence[float or Callable[[float], float]]
        One profile per rate, each a constant scalar or ``t -> edot(t)``
        in that rate's **own** time (the normalisation is internal;
        callables never see ``tau``).
    material : MaterialProperties
        Specimen thermal/physical properties, shared by all rates.
    t_spans : Sequence[tuple[float, float]]
        One ``(t_start, t_end)`` per rate, same order and length as
        ``strain_rate_profiles``.  Every span must be positive.
    T0 : float, default 293.0
        Initial absolute temperature in K, shared by all rates.
    n_eval : int, default 1000
        Dense-output samples per rate.
    device : str, default "cpu"
        Torch device identifier.  CPU is materially faster here; see
        the module note.
    converter : QUDTConverter or None, default None
        QUDT unit converter for the MPa->Pa factor.
    progress_cb : Callable[[float], None] or None, default None
        Called with the integration fraction :math:`\\tau \\in [0, 1]`
        as the solve advances, throttled to whole-percent increases and
        monotonic (RK45 probes ``tau`` non-monotonically within a step;
        only the high-water mark is reported).  Raising from inside the
        callback aborts the solve — the exception propagates out of
        ``solve_ivp`` untouched, which is how a caller cancels a fused
        sweep mid-flight.  The per-rate loop has no equivalent: it can
        only stop *between* rates.

    Returns
    -------
    list[ConstitutivePredictionResult]
        One result per input rate, in input order.  ``n_evaluations``
        is the *shared* fused RHS count — the cost of the whole sweep,
        not of that rate alone — and ``solve_status`` is likewise
        shared, unless the fallback ran.

    Raises
    ------
    ValueError
        If the two sequences differ in length, or any span is
        non-positive.
    """
    source = _as_stress_source(network, device)

    n = len(strain_rate_profiles)
    if n != len(t_spans):
        raise ValueError(
            f"strain_rate_profiles and t_spans must be the same length "
            f"(got {n} and {len(t_spans)})"
        )
    if n == 0:
        return []

    def _serial() -> list[ConstitutivePredictionResult]:
        return [
            constitutive_predict(
                source, profile, material, tuple(span), T0=T0,
                n_eval=n_eval, converter=converter,
            )
            for profile, span in zip(strain_rate_profiles, t_spans)
        ]

    # One rate has nothing to fuse — delegate so the single-rate path
    # stays bit-identical to the well-trodden solver.
    if n == 1:
        return _serial()

    MPa_to_Pa = _resolve_mpa_to_pa(converter)

    t_starts = np.array([float(s[0]) for s in t_spans], dtype=np.float64)
    t_ends = np.array([float(s[1]) for s in t_spans], dtype=np.float64)
    spans = t_ends - t_starts
    if np.any(spans <= 0.0):
        bad = [tuple(s) for s, d in zip(t_spans, spans) if d <= 0.0]
        raise ValueError(f"every t_span must have t_end > t_start; got {bad}")

    # Constant rates (the sweep's normal case) skip per-step Python
    # callables entirely; a mixed list falls back to calling each.
    const_rates: np.ndarray | None = None
    if all(isinstance(p, (int, float)) for p in strain_rate_profiles):
        const_rates = np.array([float(p) for p in strain_rate_profiles],
                               dtype=np.float64)
        edot_fns: list[Callable[[float], float]] = []
    else:
        edot_fns = [
            (lambda t, _c=float(p): _c) if isinstance(p, (int, float)) else p
            for p in strain_rate_profiles
        ]

    def _edot_at(tau: float) -> np.ndarray:
        if const_rates is not None:
            return const_rates
        t = t_starts + tau * spans
        return np.array([f(ti) for f, ti in zip(edot_fns, t)], dtype=np.float64)

    DT_melt = material.melting_point - material.T_room
    Tstar_0 = max(min((T0 - material.T_room) / DT_melt, 1.0 - 1e-7), 0.0)
    E_mpa = material.elastic_modulus  # MPa or None

    # Pre-folded thermal coefficient — identical algebra to the
    # per-rate RHS, just hoisted out of the step loop.
    therm = (material.beta * MPa_to_Pa
             / (material.density * material.specific_heat * DT_melt))

    y0 = np.concatenate([np.zeros(n), np.full(n, Tstar_0)])
    n_evals_counter = [0]
    last_pct = [-1]

    def rhs(tau, y):
        eps = y[:n]
        Tstar = np.clip(y[n:], 0.0, 1.0 - 1e-7)
        edot = _edot_at(tau)

        if progress_cb is not None:
            # Monotonic + throttled: RK45 probes tau backwards inside a
            # step, and 6000 callbacks would cost more than the solve.
            pct = int(tau * 100.0)
            if pct > last_pct[0]:
                last_pct[0] = pct
                progress_cb(tau)

        # The one batched query this whole function exists for.
        sigma_MPa = source.at_points(
            np.maximum(eps, 1e-10), np.abs(edot), Tstar,
        ).astype(np.float64, copy=False)
        sigma_MPa = elastic_cap_array(sigma_MPa, eps, E_mpa)

        dTstar_dt = therm * sigma_MPa * np.abs(edot)

        n_evals_counter[0] += 1
        # Chain rule: dy/dtau = span * dy/dt, per rate.
        return np.concatenate([spans * edot, spans * dTstar_dt])

    # 1e-3 in tau is span_i/1000 in each rate's own time — the same
    # ``dt_max`` the per-rate solver uses.
    sol = solve_ivp(
        rhs, (0.0, 1.0), y0,
        method="RK45",
        rtol=1e-6, atol=1e-8,
        dense_output=True,
        max_step=1e-3,
    )

    if sol.status != 0:
        # Fused failure is all-or-nothing; drop back to per-rate solves
        # so the rates that do integrate still reach the caller.
        logger.warning(
            "Fused %d-rate solve failed (status=%s: %s); falling back to "
            "per-rate solves.", n, sol.status, sol.message,
        )
        return _serial()

    tau_eval = np.linspace(0.0, 1.0, n_eval)
    y_eval = sol.sol(tau_eval)  # (2n, n_eval)
    eps_eval = y_eval[:n]
    Tstar_eval = np.clip(y_eval[n:], 0.0, 1.0 - 1e-7)

    if const_rates is not None:
        edot_eval = np.repeat(const_rates[:, None], n_eval, axis=1)
    else:
        edot_eval = np.array([
            [f(ti) for ti in t_starts[i] + tau_eval * spans[i]]
            for i, f in enumerate(edot_fns)
        ])

    # Reconstruction batches across rates *and* samples in one pass —
    # every point is already known, so this is n * n_eval points for
    # the price of about one query.
    sigma_flat = source.at_points(
        np.maximum(eps_eval, 1e-10).ravel(),
        np.abs(edot_eval).ravel(),
        Tstar_eval.ravel(),
    ).reshape(n, n_eval)
    stress_eval = elastic_cap_array(sigma_flat, eps_eval, E_mpa)

    return [
        ConstitutivePredictionResult(
            time=t_starts[i] + tau_eval * spans[i],
            strain=eps_eval[i],
            strain_rate=edot_eval[i],
            stress=stress_eval[i],
            T_star=Tstar_eval[i],
            t_end=float(t_ends[i]),
            solve_status=sol.status,
            n_evaluations=n_evals_counter[0],
        )
        for i in range(n)
    ]


# ------------------------------------------------------------------
# Level 2: SHPB predict
# ------------------------------------------------------------------

def shpb_predict(
    network,
    bar: BarConfig,
    specimen: SpecimenGeometry,
    material: MaterialProperties,
    striker_pulse: StrikerPulse | None = None,
    measured_pulse: MeasuredPulse | None = None,
    t_span: tuple[float, float] | None = None,
    pulse_duration: float | None = None,
    n_eval: int = 1000,
    device: str = "cpu",
    converter: "QUDTConverter | None" = None,
) -> SHPBPredictionResult:
    """Predict SHPB experiment via equilibrium-based ODE.

    Uses stress equilibrium (front-face force ≈ back-face force)
    rather than impedance matching.  Valid for short specimens with
    many wave transits — the standard regime for SHPB compression
    tests.

    Two pulse-source modes (exactly one must be provided):

    - **Planning** — pass :class:`StrikerPulse` built from striker
      velocity, length, and bar wave speed.
    - **Measured** — pass :class:`MeasuredPulse` with the actual
      incident strain time series from test data.

    The ODE uses a **positive-compressive convention** internally.
    Measured pulse data is auto-normalized via ``np.abs`` so the
    sign convention used in the experimental data doesn't matter.

    Integrates::

        ε_i(t)  = incident pulse (StrikerPulse callable or interpolated)
        σ̂      = source(ε, edot, T*)
        ε_t     = σ̂ · A_s exp(ε) / (E_bar · A_bar)     (output-bar force balance)
        ε_r     = ε_t − ε_i                             (equilibrium)
        edot    = 2 c_bar / (L_s exp(−ε)) · (ε_i − ε_t) (1-wave true strain rate)
        dε/dt   = edot
        dT*/dt  = β · σ̂ · edot / (ρ · C_p · ΔT_melt)

    Loading is declared finished when ``edot ≤ 0`` after meaningful
    loading (``ε > 1e-4``) — the solver short-circuits the RHS to
    zero from that point so it strides quickly to ``t_end`` without
    chattering at the ``edot = 0`` boundary.

    Parameters
    ----------
    network : SeparableNetwork or StressSource
        Trained network in eval mode, or any other stress source.
    bar : BarConfig
        SHPB bar configuration.
    specimen : SpecimenGeometry
        Specimen height + cross-section.
    material : MaterialProperties
        Specimen thermal/physical properties.
    striker_pulse : StrikerPulse or None
        Use for planning mode.  Mutually exclusive with
        ``measured_pulse``.
    measured_pulse : MeasuredPulse or None
        Use for post-test mode.  Mutually exclusive with
        ``striker_pulse``.
    t_span : tuple[float, float] or None, default None
        Optional ``(t_start, t_end)``.  Overrides auto-computation
        from the pulse source.
    pulse_duration : float or None, default None
        Pulse duration in seconds (``2 L / c``).  When ``t_span``
        is None, integration runs ``(0, pulse_duration)``.  Defaults
        to ``StrikerPulse.duration`` for planning mode.  For measured
        mode, pass the known ``2 L / c`` from the test to avoid
        integrating through noisy unloading tails.
    n_eval : int, default 1000
        Number of dense-output evaluation points.
    device : str, default "cpu"
        Torch device identifier; read only for a bare network.
    converter : QUDTConverter or None, default None
        QUDT unit converter for the MPa→Pa factor.  When ``None``,
        :func:`_resolve_mpa_to_pa` lazy-initialises a module-cached
        QUDT-backed factor (no hardcoded conversion constants).

    Returns
    -------
    SHPBPredictionResult
        Specimen state + reconstructed bar pulses + scipy diagnostics.

    Raises
    ------
    ValueError
        If neither or both pulse sources are provided.
    """
    if striker_pulse is None and measured_pulse is None:
        raise ValueError(
            "shpb_predict requires a pulse source — pass either "
            "striker_pulse (planning mode) or measured_pulse (post-test "
            "mode).  Both were None."
        )
    if striker_pulse is not None and measured_pulse is not None:
        raise ValueError(
            "shpb_predict accepts exactly one pulse source — got both "
            "striker_pulse and measured_pulse.  Pass only one."
        )

    source = _as_stress_source(network, device)
    MPa_to_Pa = _resolve_mpa_to_pa(converter)

    # ---- Pulse source setup ----
    if striker_pulse is not None:
        _pulse_fn = striker_pulse
        T_pulse = striker_pulse.T_pulse
        eps_peak = striker_pulse.eps_max
        logger.info(
            "SHPB forward: planning pulse, v_striker=%.2f m/s, "
            "rise=%.0f µs, T_pulse=%.0f µs",
            striker_pulse.v_striker,
            striker_pulse.rise_time * 1e6,
            T_pulse * 1e6,
        )
    else:  # measured_pulse
        _pulse_fn = _build_pulse_interpolator(measured_pulse)
        T_pulse = float(measured_pulse.time[-1] - measured_pulse.time[0])
        eps_peak = float(np.max(np.abs(measured_pulse.strain)))
        logger.info(
            "SHPB forward: measured incident pulse (%d points)",
            len(measured_pulse.time),
        )

    if t_span is None:
        if pulse_duration is not None:
            t_end = pulse_duration
        elif striker_pulse is not None:
            t_end = striker_pulse.duration
        else:
            # Measured mode without explicit duration: use data span
            t_end = float(measured_pulse.time[-1])
        t_span = (0.0, t_end)
        logger.info(
            "SHPB forward: t_span = (0, %.1f) µs",
            t_span[1] * 1e6,
        )

    # ---- Bar / specimen constants ----
    c_bar = bar.wave_speed
    L_s = specimen.height
    DT_melt = material.melting_point - material.T_room
    rho_specimen = material.density
    E_mpa = material.elastic_modulus     # MPa or None

    # Bootstrap strain rate estimate (positive-compressive)
    edot_prev = [2.0 * c_bar * eps_peak / L_s]
    n_evals_counter = [0]
    peak_strain = [0.0]
    loading_done = [False]

    # State: y = [eps, T*]   (positive-compressive convention)
    y0 = [0.0, 0.0]

    def rhs(t, y):
        eps, Tstar = y[0], y[1]

        # Hard stop: once loading ends, return zeros so solver strides
        # to t_end without further NN queries.
        if loading_done[0]:
            return [0.0, 0.0]

        Tstar = max(min(Tstar, 1.0 - 1e-7), 0.0)
        eps_i = _pulse_fn(t)  # incident pulse, positive-compressive

        # Previous edot for the stress query (explicit-step semantics)
        edot_for_query = abs(edot_prev[0]) if abs(edot_prev[0]) > 1.0 else 1.0

        # Single stress query + scalar elastic cap (was: two queries on
        # the post-yield path — see elastic_cap docstring).
        sigma_model = source.at_point(max(eps, 1e-10), edot_for_query, Tstar)
        sigma_MPa = elastic_cap(sigma_model, eps, E_mpa)

        # Stress-equilibrium decomposition (shared with the
        # dense-output reconstruction below).
        _eps_t, _eps_r, edot_val = _equilibrium_decompose(
            sigma_MPa, eps, eps_i, MPa_to_Pa, bar, specimen,
        )

        # Track peak strain; once edot reverses after meaningful loading,
        # declare loading finished — eliminates chattering at the
        # edot=0 boundary that causes solver slowdown.
        peak_strain[0] = max(peak_strain[0], eps)
        if edot_val <= 0.0 and peak_strain[0] > 1e-4:
            loading_done[0] = True
            logger.debug("Loading ended at t=%.1f µs, eps=%.4f", t * 1e6, eps)
            return [0.0, 0.0]

        edot_prev[0] = edot_val

        # Temperature rise
        sigma_Pa = sigma_MPa * MPa_to_Pa
        dTstar_dt = (
            material.beta * sigma_Pa * edot_val
            / (rho_specimen * material.specific_heat * DT_melt)
        )

        n_evals_counter[0] += 1
        return [edot_val, dTstar_dt]

    dt_max = (t_span[1] - t_span[0]) / 1000.0
    sol = solve_ivp(
        rhs, t_span, y0,
        method="RK45",
        rtol=1e-6, atol=1e-8,
        dense_output=True,
        max_step=dt_max,
    )

    # ---- Dense output ----
    t_eval = np.linspace(t_span[0], t_span[1], n_eval)
    y_eval = sol.sol(t_eval)
    eps_eval = y_eval[0]
    Tstar_eval = np.clip(y_eval[1], 0.0, 1.0 - 1e-7)

    # ---- Reconstruct bar signals at each evaluation point ----
    stress_eval = np.empty(n_eval)
    edot_eval = np.empty(n_eval)
    incident_eval = np.empty(n_eval)
    reflected_eval = np.empty(n_eval)
    transmitted_eval = np.empty(n_eval)
    impedance_eval = np.empty(n_eval)

    edot_recon = 2.0 * c_bar * eps_peak / L_s  # bootstrap
    recon_done = False
    last_good = {}  # frozen values after loading ends

    for i in range(n_eval):
        t = t_eval[i]
        eps = eps_eval[i]
        Tstar = float(Tstar_eval[i])

        eps_i = _pulse_fn(t)

        if recon_done:
            # Fill with frozen final-loading values; pulse continues decaying
            stress_eval[i] = last_good['stress']
            edot_eval[i] = 0.0
            incident_eval[i] = eps_i
            reflected_eval[i] = last_good['eps_t'] - eps_i
            transmitted_eval[i] = last_good['eps_t']
            impedance_eval[i] = last_good['eps_t'] / eps_i if abs(eps_i) > 1e-15 else 0.0
            continue

        # Single stress query + scalar elastic cap (matches RHS).
        edot_query = max(abs(edot_recon), 1.0)
        sigma_model = source.at_point(max(eps, 1e-10), edot_query, Tstar)
        sigma_MPa = elastic_cap(sigma_model, eps, E_mpa)

        # Equilibrium reconstruction — shared with the ODE RHS via
        # the _equilibrium_decompose helper, so both code paths apply
        # identical math.
        eps_t, eps_r, edot_val = _equilibrium_decompose(
            sigma_MPa, eps, eps_i, MPa_to_Pa, bar, specimen,
        )

        # Detect loading end (mirrors ODE logic)
        if edot_val <= 0.0 and eps > 1e-4:
            recon_done = True
            last_good = {'stress': sigma_MPa, 'eps_t': eps_t}
            stress_eval[i] = sigma_MPa
            edot_eval[i] = 0.0
            incident_eval[i] = eps_i
            reflected_eval[i] = eps_r
            transmitted_eval[i] = eps_t
            impedance_eval[i] = eps_t / eps_i if abs(eps_i) > 1e-15 else 0.0
            continue

        edot_recon = edot_val

        stress_eval[i] = sigma_MPa
        edot_eval[i] = edot_val
        incident_eval[i] = eps_i
        reflected_eval[i] = eps_r
        transmitted_eval[i] = eps_t
        impedance_eval[i] = eps_t / eps_i if abs(eps_i) > 1e-15 else 0.0

    return SHPBPredictionResult(
        time=t_eval,
        strain=eps_eval,
        strain_rate=edot_eval,
        stress=stress_eval,
        T_star=Tstar_eval,
        incident=incident_eval,
        reflected=reflected_eval,
        transmitted=transmitted_eval,
        impedance_ratio=impedance_eval,
        t_end=t_span[1],
        pulse_duration=T_pulse,
        solve_status=sol.status,
        n_evaluations=n_evals_counter[0],
    )
