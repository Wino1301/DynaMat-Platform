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
- **δ stays a correction** — ``max|δ| / median(backbone)`` at most 1.
  The separable architecture is *premised* on the coupling term being
  a small non-separable residual; once δ out-carries the backbone,
  the branch ratios describe a term that no longer produces the
  stress.  Added 2026-08-11: SS316 run 005 passed every other
  criterion with a backbone carrying ~20% of σ and ``f_eps``
  collapsed to a fifth of its siblings' range;
- **δ stays smooth** — worst deviation from a straight line, over
  both the ``ln(ε̇)`` and the strain axis, as a fraction of median
  stress, at most 0.03.  JC's rate term is linear in ``ln(ε̇)``, so
  curvature against either sweep is structure the constitutive form
  cannot carry;
- **δ corrects more at higher rate** — the worst fall in ``|δ|``
  across the rate sweep, as a fraction of ``max|δ|``, at most 0.015.
  When this breaks the per-rate δ curves cross one another, which is
  the operator-visible symptom; σ stays monotone because the backbone
  carries the rate response, so no other criterion sees it.  Judged on
  ``|δ|`` because the coupling's sign is a per-run convention, and
  normalised by δ's *own* peak because the question is about δ's
  shape, not its size.  Added 2026-08-11 from SS316 runs 007/008;
- **the backbone carries the rate response** — at least half of σ's
  rise across the rate sweep must come from the separable backbone
  rather than from δ.  Nothing above asks this: the rate-spread
  criterion is measured on σ, which already contains δ, so a run whose
  ``f_rate`` has gone flat can still show a healthy spread;
- **the backbone carries the hardening** — the strain-axis companion,
  and what ``f_eps`` monotonicity cannot say.  A monotone ``f_eps``
  asserts the branch rises, not that it rises *enough* to be the
  hardening;
- **coupling swing** (report-only) — the δ table's worst ``max - min``
  across rates, where run 013's inversions hid.  Magnitude only; the
  gates above judge δ's *role*, *shape* and *ordering*, and the two
  attribution criteria judge what is left for the backbone.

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
The result maps onto the twelve ``dqv:Metric`` individuals of
``dyn:SurfacePhysicalityDimension`` (``jc_calibration_individuals.ttl``):

- ``dyn:SurfaceRateInversionMetric`` — ``rate_inversions``
- ``dyn:SurfaceInversionDepthMetric`` — ``max_inversion_depth_mpa``
- ``dyn:SurfaceRateSpreadMetric`` — ``rate_spread_frac``
- ``dyn:SurfaceFEpsMonotoneMetric`` — ``f_eps_monotone``
- ``dyn:SurfaceFTempDirectionMetric`` — ``f_temp_ratio``
- ``dyn:SurfaceDeltaSwingMetric`` — ``delta_swing_mpa``
- ``dyn:SurfaceDeltaDominanceMetric`` — ``delta_dominance``
- ``dyn:SurfaceDeltaNonlinearityMetric`` — ``delta_nonlinearity``
- ``dyn:SurfaceDeltaRateOrderMetric`` — ``delta_rate_order``
- ``dyn:SurfaceBackboneRateShareMetric`` — ``backbone_rate_share``
- ``dyn:SurfaceBackboneStrainShareMetric`` — ``backbone_strain_share``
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

Notes
-----
Thresholds were calibrated on the SS316 clean-restart runs 001-008
(2026-08-11) and are module constants so a future material can retune
them in one place.  The δ gates were added after that measurement
pass showed the original four criteria admitting run 005, whose
coupling term carried ~80% of the stress.

Run 007 is why the rate-ordering criterion exists.  It measures
cleaner than the accepted run 006 on dominance (0.037 vs 0.246),
nonlinearity (0.013 vs 0.019) and swing (20 vs 168 MPa), so no
amount of tightening those would have caught it without rejecting
006 and 002 too.  What it actually violates is the ordering
invariant — its |δ| falls 4.6 MPa as the rate rises, which is 12% of
its own coupling peak against at most 0.4% on any accepted run.

Run 006 is why the attribution criteria exist.  It cleared all six of
the earlier criteria while its ``f_rate`` branch spanned 0.079 against
a surface spreading 21% across the same sweep — δ supplying 61% of
the rate response, worse attribution than any run the operator had
rejected.  The lesson generalises: every criterion that reads σ reads
``backbone + δ`` together, so none of them can tell which term is
doing the work.  Attribution has to be measured on the decomposition.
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
    evaluate_components,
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

#: Ceiling on ``max|delta| / median(backbone)``.  The separable
#: architecture is premised on the coupling term being a *correction*;
#: at a ratio above 1 it out-carries the backbone it was meant to
#: correct, and every branch ratio the run reports then describes a
#: term that no longer produces the stress.  The line is principled
#: rather than tuned — "delta must not exceed the backbone" — and on
#: the SS316 001-006 calibration set it clears the legitimate passers
#: with margin (worst 0.553 on run 002) while rejecting run 005 at
#: 4.84, whose backbone carried ~20% of sigma.
_DELTA_DOMINANCE_MAX = 1.0

#: Ceiling on the worst drop in correction MAGNITUDE ``|delta|`` across
#: the rate sweep at fixed strain, as a fraction of ``max|delta|``.
#: The invariant, stated by the operator 2026-08-11: *a higher strain
#: rate should correct more*.  Judged on ``|delta|`` rather than on
#: signed delta because the coupling's sign is a per-run convention —
#: SS316 runs carry all-positive or mixed-sign delta, and a negative
#: delta growing more negative with rate is correcting harder, not
#: misbehaving.  The violation is the operator-visible one: the
#: per-rate delta curves cross each other.
#:
#: Normalised by delta's OWN peak, not by stress: the criterion asks
#: whether delta's *shape* is ordered, and dividing by stress made the
#: answer depend on delta's *size* — a small thoroughly-broken coupling
#: then scored better than a large well-ordered one, which is backwards.
#: Calibrated on SS316 001-008: accepted runs reach 0.0036, rejected
#: ones run 0.067 (004) / 0.069 (008) / 0.088 (003) / 0.124 (007), an
#: 18x gap where the stress-normalised form gave 3.3x.  The ceiling
#: sits with ~4.2x margin on each side.
_DELTA_RATE_ORDER_MAX = 0.015

#: Floor on the ``max|delta|`` denominator of the rate-ordering ratio,
#: as a fraction of median stress.  A near-separable network's delta is
#: numerically negligible and its ordering is meaningless; without a
#: floor the ratio would divide a rounding-scale fall by a
#: rounding-scale peak and manufacture a violation.  1% of stress is
#: ~10 MPa on SS316, two orders below every run's actual coupling peak,
#: so on real runs the floor never binds.
_DELTA_NEGLIGIBLE_FRAC = 0.01

#: Floor on the fraction of sigma's rise — across the rate sweep and
#: along the strain axis — carried by the separable BACKBONE rather
#: than by the coupling term.  Every other criterion reads sigma, which
#: is ``backbone + delta`` together, so none of them can say which term
#: produces the physics; attribution has to be measured on the
#: decomposition.  A run whose ``f_rate`` has gone flat while delta
#: supplies the spread is separable in name only, and the analytic head
#: fit against it is fit against structure the branches do not express.
#:
#: One-sided: shares above 1 are legitimate (a delta opposing a
#: backbone that over-carries — SS316 runs 002 and 007 both read ~1.05
#: on the rate axis).  Calibrated on SS316 001-008, where it rejects
#: exactly run 006 (0.371 on rate, an 8% ``f_rate`` span against a 21%
#: surface spread) and run 005 (0.367 on strain); the tightest accepted
#: margin is run 002's 0.582.
_BACKBONE_SHARE_MIN = 0.5

#: Stress rise (MPa) below which a mesh row/column is treated as flat
#: and dropped from the attribution medians — there is nothing to
#: attribute.  Well under any real material's numerical noise floor.
_RISE_EPS = 1e-6

#: Ceiling on delta's deviation from a straight line, taken over BOTH
#: the ``ln(edot)`` and the strain sweep.  Johnson-Cook's rate term is
#: linear in ``ln(edot)``, so curvature in delta against either axis
#: is structure the constitutive form cannot represent.  Normalised by
#: stress so one threshold serves every material (a 25 MPa wiggle is
#: 8% of an A356 flow stress and 2.5% of SS316's).  Calibrated on
#: SS316 001-008: accepted runs reach 0.021 (run 006), rejected ones
#: start at 0.044 (003) / 0.051 (004) / 0.068 (008), so the ceiling
#: sits with ~1.45x margin on each side.  Known miss: run 007 reads
#: 0.014 -- more linear than run 006 by every deviation measure --
#: so whatever makes it unacceptable is NOT delta curvature.
_DELTA_NONLINEARITY_MAX = 0.03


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
    delta_dominance: float
    delta_nonlinearity: float
    delta_rate_order: float
    backbone_rate_share: float
    backbone_strain_share: float
    gate_passed: float


def _backbone_shares(
    backbone: np.ndarray, sigma: np.ndarray,
) -> tuple[float, float]:
    """Fraction of sigma's rise the separable backbone carries.

    Parameters
    ----------
    backbone, sigma : np.ndarray
        Component fields on the mesh, shape ``(n_strain, n_rate)``.

    Returns
    -------
    (float, float)
        ``(rate_share, strain_share)``.  The rate share is the median
        over strain rows of ``Δbackbone / Δsigma`` across the rate
        sweep; the strain share is the median over rate columns of the
        same ratio along the strain axis.  A *median* rather than a
        single reference row so one anomalous slice cannot decide the
        verdict.

        Rows whose ``|Δsigma|`` is below :data:`_RISE_EPS` are dropped
        — there is no rise to attribute.  When *every* row is flat the
        share is ``0.0``, which fails the gate: a surface with no rate
        response is exactly what the spread criterion rejects, and
        claiming the backbone carried something that did not happen
        would be worse than refusing.
    """
    def _share(delta_b: np.ndarray, delta_s: np.ndarray) -> float:
        usable = np.abs(delta_s) > _RISE_EPS
        if not usable.any():
            return 0.0
        return float(np.median(delta_b[usable] / delta_s[usable]))

    rate_share = _share(
        backbone[:, -1] - backbone[:, 0], sigma[:, -1] - sigma[:, 0],
    )
    strain_share = _share(
        backbone[-1, :] - backbone[0, :], sigma[-1, :] - sigma[0, :],
    )
    return rate_share, strain_share


def _delta_shape(
    delta: np.ndarray,
    backbone: np.ndarray,
    sigma: np.ndarray,
    log_rates: np.ndarray,
    strains: np.ndarray,
) -> tuple[float, float, float]:
    """Coupling-term role, smoothness + rate ordering over the mesh.

    Parameters
    ----------
    delta, backbone, sigma : np.ndarray
        Component fields on the mesh, shape ``(n_strain, n_rate)``.
    log_rates : np.ndarray
        ``ln`` of the rate axis, shape ``(n_rate,)``.

    strains : np.ndarray
        The strain axis, shape ``(n_strain,)``.

    Returns
    -------
    (float, float, float)
        ``(dominance, nonlinearity, rate_order)``:

        - **dominance** — ``max|delta| / median(backbone)``.
        - **nonlinearity** — worst straight-line deviation over
          **both** sweep axes (delta vs ``ln(edot)`` along each strain
          row, and delta vs strain along each rate column) as a
          fraction of median stress.  Both axes are measured because
          delta is a function of both and curvature in either is
          structure the separable form cannot carry; on SS316
          001-008 the strain axis is the more discriminating (run 008
          reads 0.030 against rate but 0.068 against strain — the
          difference between a coin-flip verdict and a clear one).
        - **rate_order** — worst drop in the correction *magnitude*
          ``|delta|`` across the rate sweep at fixed strain, as a
          fraction of ``max|delta|`` (floored at
          :data:`_DELTA_NEGLIGIBLE_FRAC` of median stress).  Encodes
          "a higher rate should correct more"; ``|delta|`` rather than
          signed delta because the coupling's sign is a per-run
          convention, and delta's own peak rather than stress because
          the question is about delta's shape, not its size.

        A pure-separable network (delta identically zero) returns
        zeros throughout: no coupling means the backbone carries
        everything, which is what the guards want.  A non-positive
        median backbone or stress yields ``inf`` for the affected
        ratio so the gate refuses rather than divides by ~0.
    """
    backbone_med = float(np.median(backbone))
    dominance = (
        float(np.max(np.abs(delta))) / backbone_med
        if backbone_med > 0.0 else float("inf")
    )

    sigma_med = float(np.median(sigma))
    if sigma_med <= 0.0:
        return dominance, float("inf"), float("inf")

    def _worst_residual(axis_values: np.ndarray, values: np.ndarray) -> float:
        """Largest |residual| of a per-column straight-line fit."""
        design = np.vstack([axis_values, np.ones_like(axis_values)]).T
        coeffs, *_ = np.linalg.lstsq(design, values, rcond=None)
        return float(np.max(np.abs(values - design @ coeffs)))

    # Rate axis: one line per strain row (delta.T puts rates down the
    # rows so every strain is a column of the least-squares solve).
    worst = _worst_residual(log_rates, delta.T)
    # Strain axis: one line per rate column.
    worst = max(worst, _worst_residual(strains, delta))

    # Rate ordering on the correction magnitude: the deepest step in
    # which |delta| FALLS as the rate rises.  Zero when the correction
    # grows monotonically with rate (including the all-zero
    # pure-separable case).
    magnitude_steps = np.diff(np.abs(delta), axis=1)
    worst_fall = float(max(0.0, -float(magnitude_steps.min())))

    # Scale against delta's own peak so the ratio measures SHAPE, with
    # a stress-relative floor for near-separable networks whose peak is
    # numerically negligible (there the ordering carries no meaning and
    # an unfloored ratio would manufacture a violation out of noise).
    delta_scale = max(
        float(np.max(np.abs(delta))), _DELTA_NEGLIGIBLE_FRAC * sigma_med,
    )
    rate_order = worst_fall / delta_scale if delta_scale > 0.0 else 0.0

    return dominance, worst / sigma_med, rate_order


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

    # Coupling-term role + smoothness over the full gate mesh.  Kept
    # separate from ``delta_swings`` above so the long-standing
    # swing metric keeps its 6-strain definition and does not drift
    # on rebuilt runs; the extra cost is one component evaluation.
    delta_grid = np.empty((_GATE_STRAINS, _GATE_RATES), dtype=np.float64)
    backbone_grid = np.empty_like(delta_grid)
    sigma_grid = np.empty_like(delta_grid)
    for i, (strain, tstar) in enumerate(zip(strains, tstars)):
        fields = evaluate_components(
            network,
            np.full(_GATE_RATES, strain), rates, np.full(_GATE_RATES, tstar),
        )
        delta_grid[i] = fields["delta"]
        backbone_grid[i] = fields["backbone"]
        sigma_grid[i] = fields["sigma"]
    dominance, nonlinearity, rate_order = _delta_shape(
        delta_grid, backbone_grid, sigma_grid, np.log(rates), strains,
    )
    rate_share, strain_share = _backbone_shares(backbone_grid, sigma_grid)

    passed = (
        inversions == 0
        and spread_frac >= _CLEAN_MIN_SPREAD
        and f_eps_monotone
        and f_temp_ratio <= 1.0 + _F_TEMP_RATIO_TOL
        and dominance <= _DELTA_DOMINANCE_MAX
        and nonlinearity <= _DELTA_NONLINEARITY_MAX
        and rate_order <= _DELTA_RATE_ORDER_MAX
        and rate_share >= _BACKBONE_SHARE_MIN
        and strain_share >= _BACKBONE_SHARE_MIN
    )
    return {
        "rate_inversions": float(inversions),
        "max_inversion_depth_mpa": float(max_depth),
        "rate_spread_frac": float(spread_frac),
        "f_eps_monotone": 1.0 if f_eps_monotone else 0.0,
        "f_temp_ratio": float(f_temp_ratio),
        "delta_swing_mpa": float(swings["max_swing_mpa"]),
        "delta_dominance": float(dominance),
        "delta_nonlinearity": float(nonlinearity),
        "delta_rate_order": float(rate_order),
        "backbone_rate_share": float(rate_share),
        "backbone_strain_share": float(strain_share),
        "gate_passed": 1.0 if passed else 0.0,
    }
