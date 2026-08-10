"""Physics acceptance gate for a trained NN constitutive surface.

Role
----
One function, :func:`evaluate_surface_gate`, that decides whether a
run's NN surface is a *physical* calibration outcome or a degenerate
one — the seed-screening criterion behind multi-seed campaigns.  It
generalises the trainer's ``best_clean`` latch probe
(:meth:`~dynamat.models.calibration.pinn.core.training.PINNTrainer._probe_clean`,
48 points, boolean) into a dense-grid, fully quantified verdict
computed at assessment time on the checkpoint being exported:

- **rate monotonicity** over the full battery grid, with inversion
  count *and* worst depth in MPa (:func:`.run_battery.band_monotonicity`);
- **live rate response** — fractional stress spread across the rate
  sweep at the reference strain, so a rate-flat degenerate surface
  (trivially monotone; campaign runs 025/035) cannot pass;
- **strain branch carries the hardening** — ``f_eps`` monotone
  non-decreasing over the data envelope;
- **thermal branch softens** — ``f_temp`` endpoint ratio at most 1,
  rejecting the T*-leakage failure mode where the temperature branch
  carries the strain hardening;
- **coupling swing** (report-only) — the δ table's worst ``max - min``
  across rates, where run 013's inversions hid.

The boolean conjunction of the gated criteria is ``gate_passed`` —
the ensemble-merge acceptance flag: a member failing it is a failed
optimisation, not an alternative calibration, and taking a median
over it would corrupt both the consensus and the IQR.

Thresholds are imported from the trainer's ``_CLEAN_*`` constants so
the latch that *captures* a clean epoch and the gate that *certifies*
it can never disagree on what "clean" means.

The probe mesh mirrors the trainer's construction: strains linspaced
from the probe floor to the windowed maximum, rates geomspaced across
the windowed ``|rate|`` range, and T* read off the pooled
(strain, T*) trajectory — on SHPB data T* is over 99% explained by
strain alone (campaign §4.5).  The elastic cap is deliberately **not**
applied: the gate certifies the same surface the latch probed, and the
latch runs uncapped.

Ontology Terms
--------------
The result maps onto the seven ``dqv:Metric`` individuals of
``dyn:SurfacePhysicalityDimension`` (``jc_calibration_individuals.ttl``):

- ``dyn:SurfaceRateInversionMetric`` — ``rate_inversions``
- ``dyn:SurfaceInversionDepthMetric`` — ``max_inversion_depth_mpa``
- ``dyn:SurfaceRateSpreadMetric`` — ``rate_spread_frac``
- ``dyn:SurfaceFEpsMonotoneMetric`` — ``f_eps_monotone``
- ``dyn:SurfaceFTempDirectionMetric`` — ``f_temp_ratio``
- ``dyn:SurfaceDeltaSwingMetric`` — ``delta_swing_mpa``
- ``dyn:SurfaceGateMetric`` — ``gate_passed``

The URI mapping itself is owned by the DQV assembly sites
(``calibration_writer._derive_dqv_metrics`` and
``ensemble.runner._PER_SEED_DQV_METRIC_MAP``), which read these
values out of the assessment summary under ``surface_``-prefixed keys.

Related Modules
---------------
- :mod:`.run_battery` — supplies :func:`band_monotonicity`,
  :func:`rate_spread`, :func:`branch_profiles`, :func:`delta_swings`.
- :mod:`.model_assessor` — folds the gate result into the assessment
  summary, which is where every DQV emission path reads it.
- :mod:`dynamat.models.calibration.pinn.core.training` — the
  ``_CLEAN_*`` threshold constants and the 48-pt latch probe this
  module generalises.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.ensemble_merge`
  — the consumer: ``check_mergeable`` blocks members whose card
  records ``gate_passed == 0``.

Public API
----------
- :func:`evaluate_surface_gate`
- :class:`SurfaceGateResult`
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

from ..core.training import (
    _CLEAN_MIN_SPREAD,
    _CLEAN_PROBE_STRAIN_FLOOR,
    _CLEAN_SPREAD_STRAIN,
)
from .run_battery import (
    band_monotonicity,
    branch_profiles,
    delta_swings,
    rate_spread,
)

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

    from ..core.network import SeparableNetwork

logger = logging.getLogger(__name__)


#: Strain levels of the gate mesh.  Dense enough that the per-band
#: monotonicity verdict resolves the low-strain bands the campaign's
#: inversions cluster in; one no_grad forward either way.
_GATE_STRAINS = 48

#: Rate levels of the gate mesh (geomspaced across the windowed data
#: range).  12 levels resolves ordering defects the trainer's 8-level
#: probe can step over.
_GATE_RATES = 12

#: T* levels for the ``f_temp`` branch sweep.
_GATE_TSTARS = 16

#: Strain levels of the delta-swing table — coarse is fine, the
#: readout is a single worst-row swing.
_GATE_DELTA_STRAINS = 6

#: Slack on the ``f_temp`` endpoint ratio.  A flat thermal branch
#: (ratio 1.0) is acceptable — softening may live in the analytic
#: head — so the gate only rejects a branch that *rises* beyond
#: float noise.
_F_TEMP_RATIO_TOL = 1e-3


class SurfaceGateResult(TypedDict):
    """Quantified gate criteria plus the boolean verdict.

    All values are ``float`` — booleans encode ``1.0`` / ``0.0`` —
    because the DQV pipeline these feed
    (``dqv:value`` → ``_read_dqv_metrics``) is float-typed.
    """

    rate_inversions: float
    max_inversion_depth_mpa: float
    rate_spread_frac: float
    f_eps_monotone: float
    f_temp_ratio: float
    delta_swing_mpa: float
    gate_passed: float


def _pooled_window(dataset: "CalibrationDataset"):
    """Pool windowed (strain, |rate|, T*) samples across every test.

    Mirrors the trainer probe's pooling: ``w_point > 0`` selects the
    loading window; tests whose window mask is empty contribute
    nothing.  Returns three 1-D float64 arrays.
    """
    eps_l, rate_l, ts_l = [], [], []
    for test in dataset.tests:
        mask = np.asarray(test.w_point) > 0
        if not mask.any():
            continue
        eps_l.append(np.asarray(test.strain, dtype=np.float64)[mask])
        rate_l.append(np.abs(np.asarray(test.strain_rate, dtype=np.float64))[mask])
        ts_l.append(np.asarray(test.T_star, dtype=np.float64)[mask])
    if not eps_l:
        raise ValueError(
            "No windowed data in any test; the surface gate needs the "
            "loading-window envelope to build its probe mesh."
        )
    return np.concatenate(eps_l), np.concatenate(rate_l), np.concatenate(ts_l)


def evaluate_surface_gate(
    network: "SeparableNetwork",
    dataset: "CalibrationDataset",
    device: str = "cpu",
) -> SurfaceGateResult:
    """Evaluate the physics acceptance gate on a trained network.

    Parameters
    ----------
    network : SeparableNetwork
        Trained network with normalization set (eval mode is applied
        defensively).  Pass the network of the checkpoint the run
        exports — the gate certifies that surface, not the final epoch.
    dataset : CalibrationDataset
        Source dataset; supplies the loading-window envelope the mesh
        spans and the pooled (strain, T*) trajectory.
    device : str, default "cpu"
        Torch device for the single forward pass.

    Returns
    -------
    SurfaceGateResult
        Quantified criteria plus ``gate_passed`` (1.0 / 0.0).

    Raises
    ------
    ValueError
        When no test contributes windowed data (degenerate dataset).
    """
    network.eval()
    eps_all, rate_all, ts_all = _pooled_window(dataset)

    order = np.argsort(eps_all)
    strains = np.linspace(
        max(float(eps_all.min()), _CLEAN_PROBE_STRAIN_FLOOR),
        float(eps_all.max()), _GATE_STRAINS,
    )
    tstars = np.interp(strains, eps_all[order], ts_all[order])
    rates = np.geomspace(
        max(float(rate_all.min()), 1.0), float(rate_all.max()), _GATE_RATES,
    )

    dev = torch.device(device)

    # Branch sweep FIRST: it reaches into the SeparableNetwork's
    # branch sub-modules, so an undecomposable surrogate (test stubs,
    # notebook mocks) fails fast here — before the mesh forward would
    # query it, which keeps ModelAssessor's "the network is never
    # evaluated outside the window" contract intact on such flows.
    profiles = branch_profiles(
        network, strains, rates,
        np.linspace(0.0, max(float(ts_all.max()), 1e-6), _GATE_TSTARS),
    )
    f_eps_monotone = bool(profiles["eps"]["monotone"])
    temp_values = profiles["temp"]["values"]
    first = float(temp_values[0])
    f_temp_ratio = float(temp_values[-1]) / first if first > 0.0 else float("inf")

    def _t(values: np.ndarray) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32, device=dev)

    with torch.no_grad():
        sigma = network(
            _t(strains).repeat_interleave(_GATE_RATES),
            _t(rates).repeat(_GATE_STRAINS),
            _t(tstars).repeat_interleave(_GATE_RATES),
        )
    grid = sigma.view(_GATE_STRAINS, _GATE_RATES).cpu().numpy().astype(np.float64)

    # rate -> (strain, stress) curve family on the shared strain grid.
    curves = {
        float(rates[j]): (strains, grid[:, j]) for j in range(_GATE_RATES)
    }

    bands = band_monotonicity(curves)
    inversions = sum(band["inverted"] for band in bands)
    max_depth = max(band["max_depth_mpa"] for band in bands)

    # Read the spread at the grid strain nearest the reference strain,
    # exactly as the trainer probe picks its spread row.
    spread_strain = float(strains[np.argmin(np.abs(strains - _CLEAN_SPREAD_STRAIN))])
    spread = rate_spread(curves, spread_strain)
    spread_frac = (
        spread["pct_change"] / 100.0
        if np.isfinite(spread["pct_change"]) else 0.0
    )

    delta_levels = np.linspace(strains[0], strains[-1], _GATE_DELTA_STRAINS)
    swings = delta_swings(
        network, delta_levels, rates,
        lambda strain, _rate: float(
            np.interp(strain, eps_all[order], ts_all[order])
        ),
    )

    passed = (
        inversions == 0
        and spread_frac >= _CLEAN_MIN_SPREAD
        and f_eps_monotone
        and f_temp_ratio <= 1.0 + _F_TEMP_RATIO_TOL
    )
    return {
        "rate_inversions": float(inversions),
        "max_inversion_depth_mpa": float(max_depth),
        "rate_spread_frac": float(spread_frac),
        "f_eps_monotone": 1.0 if f_eps_monotone else 0.0,
        "f_temp_ratio": float(f_temp_ratio),
        "delta_swing_mpa": float(swings["max_swing_mpa"]),
        "gate_passed": 1.0 if passed else 0.0,
    }
