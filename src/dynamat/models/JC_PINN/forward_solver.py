"""Forward solver: predict material response at untested conditions.

Level 1 (constitutive_predict): ODE integration of the constitutive response
    at a prescribed strain-rate profile. No wave mechanics.

Level 2 (shpb_predict): Equilibrium-based ODE that simulates an SHPB
    experiment, including incident/reflected/transmitted pulses.
    Uses stress-equilibrium assumption (valid for short specimens with many
    wave transits) rather than impedance matching.

Pulse source modes:
    - Planning: :class:`StrikerPulse` (trapezoidal with cosine transitions)
      generated from striker parameters — for experiment planning.
    - Measured: :class:`MeasuredPulse` with interpolated incident strain from
      actual test data — for post-test comparison / validation.
"""

import logging
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, TYPE_CHECKING, Union

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

from .model_io import (
    BarConfig, MaterialProperties, MeasuredPulse, StrikerPulse,
    SpecimenGeometry,
)

if TYPE_CHECKING:
    from dynamat.ontology.qudt import QUDTConverter

logger = logging.getLogger(__name__)

# Fallback factor used when no QUDTConverter is provided.
_DEFAULT_MPA_TO_PA = 1e6


def _resolve_mpa_to_pa(converter: Optional["QUDTConverter"] = None) -> float:
    """Resolve MPa-to-Pa factor: QUDT lookup if converter provided, else fallback."""
    if converter is not None:
        return converter.get_conversion_factor('unit:MegaPA', 'unit:PA')
    return _DEFAULT_MPA_TO_PA


# ------------------------------------------------------------------
# Result dataclasses
# ------------------------------------------------------------------

@dataclass
class ConstitutivePredictionResult:
    """Result of a Level 1 constitutive prediction."""

    time: np.ndarray         # (M,) seconds
    strain: np.ndarray       # (M,)
    strain_rate: np.ndarray  # (M,) /s
    stress: np.ndarray       # (M,) MPa
    T_star: np.ndarray       # (M,)
    t_end: float
    solve_status: int        # scipy status (0 = success)
    n_evaluations: int


@dataclass
class SHPBPredictionResult:
    """Result of a Level 2 SHPB prediction."""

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


# ------------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------------

def _query_nn_no_grad(network, eps, edot, Tstar, device) -> float:
    """Single-point NN query without gradient tracking. Returns stress in MPa."""
    import torch
    with torch.no_grad():
        eps_t = torch.tensor([eps], dtype=torch.float32, device=device)
        edot_t = torch.tensor([edot], dtype=torch.float32, device=device)
        Ts_t = torch.tensor([Tstar], dtype=torch.float32, device=device)
        return network(eps_t, edot_t, Ts_t).item()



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
    strain_rate_profile: Union[float, Callable[[float], float]],
    material: MaterialProperties,
    t_span: Tuple[float, float],
    T0: float = 293.0,
    n_eval: int = 1000,
    device: str = "cpu",
    converter: Optional["QUDTConverter"] = None,
) -> ConstitutivePredictionResult:
    """Predict constitutive response at a prescribed strain-rate history.

    Integrates the coupled ODE:
        d(eps)/dt  = edot(t)
        dT*/dt = beta * sigma_hat * |edot| / (rho * Cp * dT_melt)

    Args:
        network: Trained SeparableNetwork (frozen, eval mode).
        strain_rate_profile: Constant float (/s) or callable t -> edot(t).
        material: MaterialProperties.
        t_span: (t_start, t_end) in seconds.
        T0: Initial temperature in K (default 293 K).
        n_eval: Number of evaluation points for dense output.
        device: Torch device string.
        converter: Optional QUDTConverter for unit lookups. Falls back to
            hardcoded 1e6 if not provided.

    Returns:
        ConstitutivePredictionResult.
    """
    import torch
    device = torch.device(device)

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

    def _elastic_cap(eps, sigma_model):
        """σ = min(E·ε, σ_model)."""
        if E_mpa is not None:
            return min(E_mpa * max(eps, 0.0), sigma_model)
        return sigma_model

    def rhs(t, y):
        eps, Tstar = y[0], y[1]
        Tstar = max(min(Tstar, 1.0 - 1e-7), 0.0)  # clamp
        edot_val = edot_fn(t)

        with torch.no_grad():
            sigma_model = _query_nn_no_grad(network, max(eps, 1e-10), abs(edot_val), Tstar, device)

        sigma_MPa = _elastic_cap(eps, sigma_model)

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

    # Reconstruct stress by querying NN at dense points
    stress_eval = np.empty(n_eval)
    with torch.no_grad():
        for i in range(n_eval):
            sigma_model = _query_nn_no_grad(
                network, max(eps_eval[i], 1e-10), abs(edot_eval[i]), Tstar_eval[i], device,
            )
            stress_eval[i] = _elastic_cap(eps_eval[i], sigma_model)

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


# ------------------------------------------------------------------
# Level 2: SHPB predict
# ------------------------------------------------------------------

def shpb_predict(
    network,
    bar: BarConfig,
    specimen: SpecimenGeometry,
    material: MaterialProperties,
    striker_pulse: Optional[StrikerPulse] = None,
    measured_pulse: Optional[MeasuredPulse] = None,
    t_span: Optional[Tuple[float, float]] = None,
    pulse_duration: Optional[float] = None,
    n_eval: int = 1000,
    device: str = "cpu",
    converter: Optional["QUDTConverter"] = None,
) -> SHPBPredictionResult:
    """Predict SHPB experiment via equilibrium-based ODE.

    Uses stress equilibrium (front-face force = back-face force) rather than
    impedance matching.  Valid for short specimens with many wave transits,
    which is the standard regime for SHPB compression tests.

    Two pulse-source modes (exactly one must be provided):

    **Planning mode**: pass a :class:`StrikerPulse` built from striker
    velocity, length, and bar wave speed.

    **Measured mode**: pass a :class:`MeasuredPulse` with the actual
    incident strain time series from test data.

    The ODE uses a **positive-compressive convention** internally.
    Measured pulse data is converted automatically (via ``abs``).

    Integrates:
        eps_i(t)  = incident pulse (StrikerPulse or measured)
        sigma     = NN(eps, edot, T*)  (constitutive model)
        eps_t     = sigma × A_s / (E_bar × A_bar)   (force balance on output bar)
        eps_r     = eps_t − eps_i                     (equilibrium: eps_i + eps_r = eps_t)
        edot      = 2 c_bar / L_s × (eps_i − eps_t)  (1-wave strain rate)
        d(eps)/dt = edot
        dT*/dt    = beta × sigma × edot / (rho × Cp × DT_melt)

    Args:
        network: Trained SeparableNetwork.
        bar: BarConfig.
        specimen: SpecimenGeometry.
        material: MaterialProperties.
        striker_pulse: StrikerPulse for planning mode.
        measured_pulse: MeasuredPulse for post-test comparison.
        t_span: Optional (t_start, t_end). Overrides auto-computation.
        pulse_duration: Pulse duration in seconds (``2L/c``). When
            ``t_span`` is None, integration runs ``(0, pulse_duration)``.
            Defaults to ``StrikerPulse.duration`` for planning mode.
            For measured mode, pass the known ``2L/c`` from the test to
            avoid integrating through noisy unloading tails.
        n_eval: Number of evaluation points.
        device: Torch device string.
        converter: Optional QUDTConverter for unit lookups.

    Returns:
        SHPBPredictionResult.

    Raises:
        ValueError: If neither or both pulse sources are provided.
    """
    import torch

    if (striker_pulse is None) == (measured_pulse is None):
        raise ValueError("Provide exactly one of striker_pulse or measured_pulse.")

    device = torch.device(device)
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
    E_bar_Pa = bar.elastic_modulus       # Pa
    A_bar = bar.area                     # m^2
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

        # Incident pulse (positive for compression)
        eps_i = _pulse_fn(t)

        # Previous edot for NN query (explicit stepping)
        edot_for_query = abs(edot_prev[0]) if abs(edot_prev[0]) > 1.0 else 1.0

        # Elastic cap: E·ε while below yield
        if E_mpa is not None and E_mpa * max(eps, 0.0) < _query_nn_no_grad(
            network, max(eps, 1e-10), edot_for_query, Tstar, device
        ):
            sigma_MPa = E_mpa * max(eps, 0.0)
        else:
            sigma_MPa = _query_nn_no_grad(
                network, max(eps, 1e-10), edot_for_query, Tstar, device,
            )

        # Equilibrium-based strain rate:
        #   eps_t = sigma * A_s / (E_bar * A_bar)   (output-bar force balance)
        #   edot  = 2c/L * (eps_i - eps_t)          (1-wave)
        sigma_Pa = sigma_MPa * MPa_to_Pa
        A_current = specimen.area / max(1.0 - eps, 1e-3)  # volume conservation
        eps_t = sigma_Pa * A_current / (E_bar_Pa * A_bar)
        edot_val = (2.0 * c_bar / L_s) * (eps_i - eps_t)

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

        # Same elastic-cap / NN logic as ODE RHS
        edot_query = max(abs(edot_recon), 1.0)
        if E_mpa is not None and E_mpa * max(eps, 0.0) < _query_nn_no_grad(
            network, max(eps, 1e-10), edot_query, Tstar, device
        ):
            sigma_MPa = E_mpa * max(eps, 0.0)
        else:
            sigma_MPa = _query_nn_no_grad(
                network, max(eps, 1e-10), edot_query, Tstar, device,
            )

        # Equilibrium reconstruction (same as ODE RHS)
        sigma_Pa = sigma_MPa * MPa_to_Pa
        A_current = specimen.area / max(1.0 - eps, 1e-3)
        eps_t = sigma_Pa * A_current / (E_bar_Pa * A_bar)
        eps_r = eps_t - eps_i
        edot_val = (2.0 * c_bar / L_s) * (eps_i - eps_t)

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
